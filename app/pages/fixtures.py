"""Fixtures page with filters and per-match predictions."""

import logging
from datetime import date, datetime, timedelta
from itertools import groupby
from typing import Any, Dict, List

MAX_BATCH_PREDICTIONS = 20
FIXTURES_PAGE_SIZE = 30
VIEWS = ["Upcoming", "This week", "Results", "All"]

import streamlit as st

from app.ui import (
    apply_theme,
    display_disclaimer,
    display_header,
    fixture_id,
    form_badges_html,
    prediction_drivers,
    prediction_summary_html,
    safe_html,
    show_warning_message,
)
from src.data import LeagueService, prediction_log
from src.data.utils import is_upcoming, sast_now

logger = logging.getLogger(__name__)


def _parse_date(m: Dict[str, Any]) -> date:
    try:
        return datetime.fromisoformat(m["date"]).date()
    except Exception:
        return datetime.min.date()


def render(service: LeagueService):
    apply_theme()
    display_header(service.get_current_name(), "Full fixture list")

    st.markdown("## 📅 Fixtures")
    matches = service.get_matches()
    if not matches:
        show_warning_message("No fixtures available for this league.")
        return

    if "fixture_predictions" not in st.session_state:
        st.session_state["fixture_predictions"] = {}

    filtered = _render_filters(matches, service)

    if not filtered:
        st.info("No fixtures match the selected filters.")
        return

    # Page the list — each fixture is several widgets, so rendering a full
    # season at once makes every rerun slow. Any filter change starts over.
    signature = (
        service.get_current_code(),
        st.session_state.get("fixtures_round"),
        st.session_state.get("fixtures_use_date"),
        str(st.session_state.get("fixtures_date")),
        st.session_state.get("fixtures_view"),
    )
    if st.session_state.get("fixtures_page_sig") != signature:
        st.session_state["fixtures_page_sig"] = signature
        st.session_state["fixtures_limit"] = FIXTURES_PAGE_SIZE
    limit = st.session_state["fixtures_limit"]

    for date_label, day_matches in groupby(filtered[:limit], key=lambda m: _date_label(m)):
        st.markdown(f"### 📆 {date_label}")
        for m in day_matches:
            _render_fixture(service, m)
        st.markdown("---")

    if len(filtered) > limit:
        st.caption(f"Showing {limit} of {len(filtered)} fixtures")
        if st.button("⬇️ Show more", use_container_width=True, key="fixtures_show_more"):
            st.session_state["fixtures_limit"] = limit + FIXTURES_PAGE_SIZE
            st.rerun()

    display_disclaimer()


def _date_label(m: Dict[str, Any]) -> str:
    try:
        return datetime.fromisoformat(m["date"]).strftime("%a, %d %b %Y")
    except Exception:
        return "TBD"


def _render_filters(matches: List[Dict[str, Any]], service: LeagueService):
    current_code = service.get_current_code()
    if st.session_state.get("fixtures_league") != current_code:
        st.session_state["fixtures_league"] = current_code
        st.session_state.pop("fixtures_date", None)
        st.session_state.pop("fixtures_round", None)

    rounds = sorted({m.get("round", "") for m in matches if m.get("round")})
    dates = sorted({_parse_date(m) for m in matches if m.get("date")})

    # One "Show" choice instead of overlapping checkboxes; round and date
    # narrow whichever view is picked.
    st.segmented_control(
        "Show", VIEWS, default=VIEWS[0], key="fixtures_view"
    )

    c1, c2 = st.columns(2)
    with c1:
        options = ["All rounds"] + rounds
        if "fixtures_round" in st.session_state and st.session_state["fixtures_round"] not in options:
            st.session_state["fixtures_round"] = "All rounds"
        st.selectbox("🏟️ Round", options, key="fixtures_round")
    with c2:
        st.checkbox("📅 Filter by date", value=False, key="fixtures_use_date")
        if dates and st.session_state.get("fixtures_use_date"):
            today = sast_now().date()
            default_date = today
            min_value = min(today, dates[0])
            max_value = max(today, dates[-1])
            if "fixtures_date" in st.session_state:
                stored = st.session_state["fixtures_date"]
                try:
                    stored_date = stored if isinstance(stored, date) else stored.date()
                    if not (min_value <= stored_date <= max_value):
                        st.session_state["fixtures_date"] = default_date
                except Exception:
                    st.session_state["fixtures_date"] = default_date
            st.date_input(
                "Date",
                value=default_date,
                min_value=min_value,
                max_value=max_value,
                key="fixtures_date",
                label_visibility="collapsed",
            )

    filtered = _apply_filters(matches)

    if any(m.get("status") == "scheduled" for m in filtered):
        if st.button(f"🔮 Predict first {MAX_BATCH_PREDICTIONS} scheduled", type="primary", use_container_width=True):
            predictions = st.session_state["fixture_predictions"]
            all_scheduled = [m for m in filtered if m.get("status") == "scheduled"]
            to_predict = all_scheduled[:MAX_BATCH_PREDICTIONS]
            progress = st.progress(0, text=f"Predicting {len(to_predict)} fixtures…")
            failed = []
            pairs = []
            for i, m in enumerate(to_predict):
                try:
                    pred = service.predict_fixture(m, log=False)
                except Exception as exc:
                    logger.warning(f"Prediction failed for {m.get('match_id')}: {exc}")
                    failed.append(
                        f"{m.get('home_team', '?')} v {m.get('away_team', '?')}"
                    )
                else:
                    pred["predicted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    predictions[fixture_id(m)] = pred
                    pairs.append((m, pred))
                progress.progress(
                    (i + 1) / len(to_predict),
                    text=f"Predicted {m.get('home_team', '?')} v {m.get('away_team', '?')}",
                )
            progress.empty()
            if pairs:
                prediction_log.record(service.get_current_code(), pairs)
            msg = f"Predicted {len(to_predict) - len(failed)} of {len(to_predict)} displayed matches"
            if len(all_scheduled) > MAX_BATCH_PREDICTIONS:
                msg += f" (capped at {MAX_BATCH_PREDICTIONS})"
            st.success(msg)
            if failed:
                st.warning(
                    f"{len(failed)} failed: {', '.join(failed[:5])}"
                    + ("…" if len(failed) > 5 else "")
                )

    if st.session_state["fixture_predictions"]:
        if st.button("🗑️ Clear predictions", use_container_width=True):
            st.session_state["fixture_predictions"] = {}
            st.rerun()

    return filtered


def _apply_filters(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Deselecting the segmented control yields None — treat as the default.
    view = st.session_state.get("fixtures_view") or VIEWS[0]
    round_filter = st.session_state.get("fixtures_round", "All rounds")
    use_date = st.session_state.get("fixtures_use_date", False)
    date_filter = st.session_state.get("fixtures_date") if use_date else None

    filtered = matches
    if round_filter != "All rounds":
        filtered = [m for m in filtered if m.get("round") == round_filter]
    if date_filter:
        try:
            d = date_filter if isinstance(date_filter, date) else date_filter.date()
            filtered = [m for m in filtered if _parse_date(m) == d]
        except Exception:
            pass

    by_date = lambda m: m.get("date") or ""
    if view == "This week":
        # Everything in the 7-day window starting today, any status.
        start = sast_now().date()
        end = start + timedelta(days=6)
        return sorted(
            (m for m in filtered if m.get("date") and start <= _parse_date(m) <= end),
            key=by_date,
        )
    if view == "Results":
        return sorted(
            (m for m in filtered if m.get("status") == "full_time"), key=by_date, reverse=True
        )
    if view == "All":
        return sorted(filtered, key=by_date)

    # Upcoming: in-play first, then future fixtures, then postponed etc.
    # Past-dated "scheduled" rows are stale feed entries, not upcoming.
    live = [m for m in filtered if m.get("status") in ("live", "half_time")]
    upcoming = [m for m in filtered if is_upcoming(m)]
    other = [
        m for m in filtered
        if m.get("status") not in ("scheduled", "full_time", "live", "half_time")
    ]
    return sorted(live, key=by_date) + sorted(upcoming, key=by_date) + sorted(other, key=by_date)


def _render_fixture(service: LeagueService, m: Dict[str, Any]):
    fid = fixture_id(m)
    predictions = st.session_state["fixture_predictions"]
    home = m.get("home_team", "?")
    away = m.get("away_team", "?")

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
<span style='color:#a0a0a0; font-size:0.8rem;'>{safe_html(m.get('round', ''))}</span>""",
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
        if m.get("postponed_reason"):
            st.caption(f"⚠️ {m['postponed_reason']}")

    with c_action:
        if m.get("status") == "full_time":
            st.caption("Completed")
        elif m.get("status") in ("postponed", "cancelled"):
            st.caption(m["status"].capitalize())
        elif st.button("🔮 Predict", key=f"predict_{fid}", use_container_width=True):
            try:
                pred = service.predict_fixture(m)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
            else:
                pred["predicted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                predictions[fid] = pred
                st.rerun()

    if fid in predictions:
        _render_prediction_summary(predictions[fid], home, away, service=service)


def _render_prediction_summary(
    pred: Dict[str, Any], home: str, away: str, service: LeagueService = None
):
    st.markdown(prediction_summary_html(pred, home, away), unsafe_allow_html=True)
    if service is not None:
        st.markdown(
            f"<div style='font-size:0.8rem;color:var(--fv-muted);margin-top:0.3rem;'>"
            f"🏠 Form: {form_badges_html(service.get_team_form(home))}"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;"
            f"✈️ Form: {form_badges_html(service.get_team_form(away))}"
            f"&nbsp;<span style='font-size:0.7rem;'>(W win · D draw · L loss — latest →)</span></div>",
            unsafe_allow_html=True,
        )
    drivers = prediction_drivers(pred, home, away)
    if drivers:
        with st.expander("🧩 How this prediction was made"):
            for line in drivers:
                st.markdown(f"- {line}")
    if pred.get("predicted_at"):
        st.caption(f"Predicted on {pred['predicted_at']}")
