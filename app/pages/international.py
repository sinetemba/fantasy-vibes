"""International page — friendlies and qualifiers across confederations."""

import logging
from datetime import date, datetime, timedelta
from itertools import groupby
from typing import Any, Dict, List

import streamlit as st

from app.pages.fixtures import _render_prediction_summary
from app.ui import (
    apply_theme,
    display_disclaimer,
    display_header,
    fixture_id,
    get_league_service,
    prewarm_league_services,
    safe_html,
    show_error_message,
    show_warning_message,
)
from src.data import LeagueService, prediction_log
from src.data.league_service import match_importance
from src.data.utils import sast_now

GROUP = "international"
MAX_RENDERED = 150

logger = logging.getLogger(__name__)


def _parse_date(m: Dict[str, Any]) -> date:
    try:
        return datetime.fromisoformat(m["date"]).date()
    except Exception:
        return datetime.min.date()


def _date_label(m: Dict[str, Any]) -> str:
    try:
        return datetime.fromisoformat(m["date"]).strftime("%a, %d %b %Y")
    except Exception:
        return "TBD"


def _service_for(code: str) -> LeagueService:
    """Per-competition service for predictions, shared via the app cache."""
    return get_league_service(code)


def _predictable(m: Dict[str, Any]) -> bool:
    """Only scheduled fixtures with a resolvable competition get predicted —
    postponed/cancelled/live/finished games are excluded."""
    return m.get("status") == "scheduled" and bool(m.get("competition"))


def render(service: LeagueService):
    apply_theme()
    display_header("International", "Friendlies & qualifiers across confederations")

    st.markdown("## 🌍 International Fixtures")

    # Filters render immediately — the competition list comes from the
    # league registry, not the fetched data.
    comp_names = sorted(name for _, name in service.get_group_leagues(GROUP))
    _render_filter_widgets(comp_names)

    progress = st.progress(0, text="Loading competitions…")
    total = max(len(comp_names), 1)
    done = {"n": 0}

    def _on_progress(_code, name):
        done["n"] += 1
        progress.progress(done["n"] / total, text=f"Loaded {name}")

    matches = service.get_group_matches(GROUP, on_progress=_on_progress)
    progress.empty()

    if not matches:
        show_warning_message("No international fixtures available.")
        return

    if "intl_predictions" not in st.session_state:
        st.session_state["intl_predictions"] = {}

    filtered = _apply_filters(matches)

    # Warm prediction services for the competitions in view so the first
    # Predict click doesn't block on data fetch + model training.
    warmed = st.session_state.setdefault("intl_prewarmed", set())
    codes = []
    for m in filtered[:40]:
        code = m.get("competition")
        if code and code not in warmed and code not in codes:
            codes.append(code)
    warmed.update(codes)
    prewarm_league_services(codes)

    if not filtered:
        st.info("No matches fit the selected filters.")
        return

    c_head, c_btn = st.columns([4, 1])
    with c_head:
        pending = sum(
            1
            for m in filtered
            if _predictable(m)
            and m.get("match_id") not in st.session_state["intl_predictions"]
        )
        st.caption(f"{len(filtered)} matches · {pending} awaiting prediction")
    with c_btn:
        if st.button("🔮 Predict All", use_container_width=True, key="intl_predict_all"):
            _predict_all(filtered)
            st.rerun()

    for date_label, day_matches in groupby(filtered[:MAX_RENDERED], key=_date_label):
        st.markdown(f"### 📆 {date_label}")
        for m in day_matches:
            _render_match(m)
        st.markdown("---")

    if len(filtered) > MAX_RENDERED:
        st.caption(f"Showing the first {MAX_RENDERED} of {len(filtered)} matches — refine the filters to see more.")

    display_disclaimer()


def _render_filter_widgets(competitions: List[str]) -> None:
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        st.selectbox("🏆 Competition", ["All competitions"] + competitions, key="intl_competition")
    with c2:
        st.selectbox("📋 Show", ["Upcoming", "Live", "Results", "All"], key="intl_status")
    with c3:
        st.text_input("🔍 Team", placeholder="e.g. South Africa", key="intl_team")

    c4, c5 = st.columns([1, 1])
    with c4:
        st.checkbox("🗓️ This week only", value=False, key="intl_this_week")
    with c5:
        st.checkbox("📅 Filter by date", value=False, key="intl_use_date")
        if st.session_state.get("intl_use_date"):
            st.date_input(
                "Date",
                value=sast_now().date(),
                key="intl_date",
                label_visibility="collapsed",
            )


def _apply_filters(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    competition = st.session_state.get("intl_competition", "All competitions")
    status = st.session_state.get("intl_status", "Upcoming")
    team_query = (st.session_state.get("intl_team") or "").strip().lower()
    this_week = st.session_state.get("intl_this_week", False)
    use_date = st.session_state.get("intl_use_date", False)
    date_filter = st.session_state.get("intl_date")

    filtered = matches
    if competition != "All competitions":
        filtered = [m for m in filtered if m.get("competition_name") == competition]
    if team_query:
        filtered = [
            m
            for m in filtered
            if team_query in m.get("home_team", "").lower()
            or team_query in m.get("away_team", "").lower()
        ]

    if this_week:
        start = sast_now().date()
        end = start + timedelta(days=6)
        filtered = [
            m
            for m in filtered
            if m.get("date") and start <= _parse_date(m) <= end
        ]
        filtered.sort(key=lambda m: m.get("date") or "")
        return filtered

    if use_date and date_filter:
        try:
            d = date_filter if isinstance(date_filter, date) else date_filter.date()
            filtered = [m for m in filtered if _parse_date(m) == d]
        except Exception:
            pass

    # "Scheduled" matches dated in the past are stale feed entries with no
    # recorded score — don't present them as upcoming.
    today = sast_now().date()
    upcoming = [
        m
        for m in filtered
        if m.get("status") == "scheduled" and _parse_date(m) >= today
    ]
    live = [m for m in filtered if m.get("status") in ("live", "half_time")]
    completed = [m for m in filtered if m.get("status") == "full_time"]
    other = [m for m in filtered if m.get("status") not in ("scheduled", "full_time", "live", "half_time")]

    upcoming.sort(key=lambda m: m.get("date") or "")
    completed.sort(key=lambda m: m.get("date") or "", reverse=True)

    if status == "Live":
        # Rank live games by importance (national-team ratings + competition
        # bonus) — same scoring as the "Top Games" section.
        return sorted(live, key=match_importance, reverse=True)
    if status == "Upcoming":
        return live + upcoming + other
    if status == "Results":
        return completed
    return live + upcoming + completed + other


def _predict_all(matches: List[Dict[str, Any]]) -> None:
    """Predict every displayed match that hasn't finished yet, using each
    match's own competition model."""
    predictions = st.session_state["intl_predictions"]
    pending = [
        m
        for m in matches
        if _predictable(m) and fixture_id(m) not in predictions
    ]
    if not pending:
        return

    progress = st.progress(0, text="Predicting…")
    total = len(pending)
    by_comp: Dict[str, List] = {}
    failed = []
    for i, m in enumerate(pending):
        try:
            pred = _service_for(m["competition"]).predict_fixture(m, log=False)
            pred["predicted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            predictions[fixture_id(m)] = pred
            by_comp.setdefault(m["competition"], []).append((m, pred))
        except Exception as exc:
            logger.warning(f"Prediction failed for {m.get('match_id')}: {exc}")
            failed.append(f"{m.get('home_team', '?')} v {m.get('away_team', '?')}")
        progress.progress(
            (i + 1) / total,
            text=f"Predicted {m.get('home_team', '?')} v {m.get('away_team', '?')}",
        )
    progress.empty()
    # One log write per competition instead of one per fixture.
    for comp, pairs in by_comp.items():
        try:
            prediction_log.record(comp, pairs)
        except Exception as exc:
            logger.warning(f"Could not log predictions for {comp}: {exc}")
    if failed:
        st.warning(
            f"{len(failed)} predictions failed: {', '.join(failed[:5])}"
            + ("…" if len(failed) > 5 else "")
        )


def _render_match(m: Dict[str, Any]):
    home = m.get("home_team", "?")
    away = m.get("away_team", "?")
    fid = fixture_id(m)
    predictions = st.session_state["intl_predictions"]

    c_info, c_match, c_action = st.columns([1.4, 2.6, 1.2])

    with c_info:
        try:
            dt = datetime.fromisoformat(m["date"]) if m.get("date") else None
            time = dt.strftime("%H:%M") + " SAST" if dt else "—"
        except Exception:
            time = "—"
        if m.get("time_confirmed") is False:
            time = "TBC"
        st.markdown(
            f"""**{time}**  
<span style='color:#a0a0a0; font-size:0.8rem;'>{safe_html(m.get('competition_name', ''))}</span>""",
            unsafe_allow_html=True,
        )

    with c_match:
        if (
            m.get("status") == "full_time"
            and m.get("home_score") is not None
            and m.get("away_score") is not None
        ):
            st.markdown(f"{home} {m['home_score']}-{m['away_score']} {away}")
        else:
            st.markdown(f"{home} vs {away}")
        st.caption(f"Source: {m.get('source', 'unknown')}")

    with c_action:
        if m.get("status") == "full_time":
            st.caption("Completed")
        elif _predictable(m) and st.button(
            "🔮 Predict", key=f"intl_predict_{fid}", use_container_width=True
        ):
            try:
                with st.spinner("Loading prediction model..."):
                    comp_service = _service_for(m.get("competition"))
                    pred = comp_service.predict_fixture(m)
            except Exception as exc:
                logger.warning(f"Prediction failed for {m.get('match_id')}: {exc}")
                show_error_message("Could not predict this fixture right now.")
            else:
                pred["predicted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                predictions[fid] = pred
                st.rerun()

    if fid in predictions:
        try:
            comp_service = _service_for(m.get("competition")) if m.get("competition") else None
        except Exception:
            comp_service = None
        _render_prediction_summary(
            predictions[fid], home, away, service=comp_service
        )
