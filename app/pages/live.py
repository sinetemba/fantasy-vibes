"""Live matches page showing live, recent and upcoming fixtures."""

import time
from datetime import datetime, timedelta

import streamlit as st

from app.ui import (
    apply_theme,
    display_disclaimer,
    display_header,
    display_metric_card,
    match_card_html,
    show_info_message,
    show_warning_message,
)
from src.data import LeagueService
from src.data.utils import bust_live_cache, is_upcoming, sast_now, to_sast


def _refresh(service: LeagueService):
    """Public refresh helper for the current league — opens a live-refresh
    window so the fetch bypasses HTTP TTLs and returns live scores. Uses
    the lightweight match-list refresh; standings/model only refit when
    new results actually landed."""
    bust_live_cache(30)
    service.refresh_live_matches()


def render(service: LeagueService):
    apply_theme()
    display_header(service.get_current_name(), "Live, recent and upcoming matches")

    st.markdown("## ⚽ Live & Upcoming")

    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        st.markdown("Real-time and recent match data pulled from the active data source.")
    with c2:
        if st.button("🔄 Refresh Now", use_container_width=True):
            _refresh(service)
            st.rerun()
    with c3:
        auto_refresh = st.checkbox("Auto-refresh", value=False, key="live_auto_refresh")

    interval = None
    if auto_refresh:
        interval = st.slider("Refresh interval (s)", 30, 300, 60, key="live_refresh_interval")

    # Auto-refresh reruns just this fragment rather than reloading the whole
    # page — same freshness, much lighter.
    if hasattr(st, "fragment"):
        run_every = timedelta(seconds=interval) if interval else None

        @st.fragment(run_every=run_every)
        def _live_body():
            if interval:
                # Live data only: bypass HTTP TTLs for this fragment's fetch
                # and re-pull just the match list — standings/model untouched.
                # Gate on last_refreshed so N concurrent viewers share one
                # refresh instead of each firing their own fetch storm.
                last = service.last_refreshed or 0
                if time.time() - last >= interval:
                    bust_live_cache(60)
                    service.refresh_live_matches()
            _render_match_lists(service)

        _live_body()
    else:
        _render_match_lists(service)

    display_disclaimer()


def _within_live_window(m) -> bool:
    """Keep the live page to the last day onward — older results and
    past-dated 'scheduled' feed leftovers don't belong here."""
    raw = m.get("date") or ""
    try:
        kickoff = datetime.fromisoformat(raw)
        # Naive values are already SAST by source contract.
        if kickoff.tzinfo is not None:
            kickoff = to_sast(kickoff)
    except Exception:
        return False
    cutoff = sast_now() - timedelta(days=1)
    # Date-only rows have no kickoff time — compare by day so a result
    # played yesterday evening isn't dropped the moment today starts.
    if "T" not in raw:
        return kickoff.date() >= cutoff.date()
    return kickoff >= cutoff


def _render_match_lists(service: LeagueService):
    all_matches = service.get_matches()
    if not all_matches:
        show_warning_message("No match data available for this league.")
        return
    matches = [m for m in all_matches if _within_live_window(m)]

    live = [m for m in service.get_live_matches() if _within_live_window(m)]
    full_time = [m for m in matches if m.get("status") == "full_time"]
    scheduled = [m for m in matches if is_upcoming(m)]

    if live:
        st.markdown("### 🔴 Live Now")
        for m in live:
            _render_match(m)

    if full_time:
        st.markdown("### ✅ Recent Results")
        for m in list(reversed(full_time))[:10]:
            _render_match(m)

    if scheduled:
        st.markdown(f"### 📅 Upcoming ({len(scheduled)})")
        for m in scheduled[:10]:
            _render_match(m)

    st.markdown("---")
    st.markdown("### 📈 Match Stats")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        display_metric_card("Live", str(len(live)), "")
    with c2:
        display_metric_card("Completed", str(len(full_time)), "")
    with c3:
        display_metric_card("Upcoming", str(len(scheduled)), "")
    with c4:
        total = sum(
            (m.get("home_score") or 0) + (m.get("away_score") or 0)
            for m in matches
            if m.get("status") == "full_time"
        )
        display_metric_card("Goals", str(total), "")

    if not live and not full_time and not scheduled:
        show_info_message("No matches in the last day.")

    st.markdown("---")


def _render_match(m):
    time = ""
    if m.get("date"):
        try:
            dt = datetime.fromisoformat(m["date"])
            # Tz-aware feed timestamps convert to SAST before display —
            # naive values are already SAST by source contract.
            if dt.tzinfo is not None:
                dt = to_sast(dt)
            if m.get("status") == "scheduled":
                time = dt.strftime("%a, %d %b · %H:%M")
            elif m.get("status") == "full_time":
                time = dt.strftime("%a, %d %b")
            else:
                time = dt.strftime("%H:%M")
        except Exception:
            pass
    if m.get("time_confirmed") is False:
        time = "TBC"
    st.markdown(
        match_card_html(
            m["home_team"],
            m["away_team"],
            m.get("home_score"),
            m.get("away_score"),
            m.get("status", "scheduled"),
            m.get("minutes_elapsed") or "",
            round_label=m.get("round", ""),
            time=time,
        ),
        unsafe_allow_html=True,
    )
