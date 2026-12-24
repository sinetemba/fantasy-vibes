"""Home page overview with quick stats and a prediction teaser."""

from datetime import datetime

import streamlit as st

from app.ui import (
    apply_theme,
    display_disclaimer,
    display_header,
    display_metric_card,
    match_card_html,
    prediction_summary_html,
    show_info_message,
)
from src.data import LeagueService
from src.data.utils import is_upcoming, to_sast


def _render_favourite_team(service: LeagueService, team: str):
    st.markdown("### ⭐ Your Favourite Team")
    stats = service.get_team_stats(team)
    if stats:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Position", stats.get("position", "—"))
        with c2:
            st.metric("Points", stats.get("points", "—"))
        with c3:
            st.metric("Form", stats.get("form", "—"))
    else:
        st.caption("Team data not available.")

    with st.expander("Recent form"):
        form = service.get_team_form(team, n=5)
        if form:
            for m in form:
                date = (m.get("date") or "")[:10]
                st.caption(f"{date} {m.get('venue', '')} vs {m.get('opponent', '')} {m.get('score', '')} ({m.get('result', '')})")
        else:
            st.caption("No recent form data.")

    upcoming = [
        m
        for m in service.get_matches()
        if is_upcoming(m) and (m.get("home_team") == team or m.get("away_team") == team)
    ]
    if upcoming:
        upcoming.sort(key=lambda m: m.get("date") or "z")
        next_match = upcoming[0]
        st.markdown("**Next match**")
        try:
            dt = datetime.fromisoformat(next_match.get("date")) if next_match.get("date") else None
            # Tz-aware feed timestamps convert to SAST — naive values are
            # already SAST by source contract.
            if dt is not None and dt.tzinfo is not None:
                dt = to_sast(dt)
            kickoff = dt.strftime("%a, %d %b %Y %H:%M") if dt else ""
        except Exception:
            kickoff = ""
        st.markdown(
            match_card_html(
                next_match.get("home_team", ""),
                next_match.get("away_team", ""),
                next_match.get("home_score"),
                next_match.get("away_score"),
                next_match.get("status", "scheduled"),
                next_match.get("minutes_elapsed") or "",
                round_label=next_match.get("round", ""),
                time=kickoff,
            ),
            unsafe_allow_html=True,
        )
        if st.button("🔮 Predict this match", use_container_width=True, key="fav_predict"):
            st.session_state["pred_home"] = next_match.get("home_team")
            st.session_state["pred_away"] = next_match.get("away_team")
            st.session_state.current_page = "Predictions"
            st.rerun()
    else:
        st.info("No upcoming fixtures for this team.")


def render(service: LeagueService):
    apply_theme()
    display_header(service.get_current_name(), "Live data, standings & match predictions")

    st.markdown("---")

    standings = service.get_standings()
    matches = service.get_matches()

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(
            f"""
            ### 🏆 Welcome to the {service.get_current_name()} Hub

            Explore fixtures, live scores, the league table, detailed stats and
            data-driven match predictions. The app pulls from multiple free data
            sources and is designed so new leagues can be added easily.
            """
        )
        sources = service.get_data_sources()
        if sources.get("standings"):
            show_info_message(f"Standings loaded from **{sources['standings']}**")
        else:
            st.warning("No live data source currently available. Check your API keys or .env file.")

    with col2:
        if standings:
            leader = standings[0]
            display_metric_card("League Leader", leader.get("team", "—"), f"{leader.get('points', 0)} pts")
        else:
            display_metric_card("League Leader", "—", "")
        display_metric_card("Matches Loaded", f"{len(matches)}", "")

    st.markdown("---")

    # Favourite team watchlist
    favourite = st.session_state.get("favourite_teams", {}).get(service.get_current_code())
    if favourite and favourite in service.get_teams():
        _render_favourite_team(service, favourite)
        st.markdown("---")
    else:
        st.caption(
            "⭐ Tip: pick a favourite team in the sidebar to see its form "
            "and next match here."
        )

    # Top teams mini-table
    if standings:
        st.markdown("### 🥇 Top Teams")
        cols = st.columns(3)
        for i, row in enumerate(standings[:3]):
            with cols[i]:
                icon = ["🥇", "🥈", "🥉"][i]
                display_metric_card(
                    f"{icon} {row.get('team', '')}",
                    f"{row.get('points', 0)} pts",
                    f"W {row.get('won', 0)} · D {row.get('drawn', 0)} · L {row.get('lost', 0)}",
                )

    # Quick prediction
    st.markdown("---")
    st.markdown("### 🔮 Quick Prediction")
    teams = service.get_teams()
    if len(teams) >= 2:
        col_h, col_a = st.columns(2)
        with col_h:
            home = st.selectbox("Home Team", teams, index=0, key="home_quick")
        with col_a:
            away = st.selectbox("Away Team", [t for t in teams if t != home], index=0, key="away_quick")

        if st.button("🔮 Predict", type="primary", use_container_width=True):
            pred = service.predict(home, away)
            # Own key — the Predictions page renders "last_prediction".
            st.session_state["quick_prediction"] = pred

        if "quick_prediction" in st.session_state:
            # Labelled with the predicted teams (from the prediction itself),
            # not the current selectbox values — they can drift after a
            # selection change.
            st.markdown(
                prediction_summary_html(st.session_state["quick_prediction"]),
                unsafe_allow_html=True,
            )

    # Featured next fixture
    st.markdown("---")
    upcoming = [m for m in matches if is_upcoming(m)]
    if upcoming:
        st.markdown("### 📅 Next Fixture")
        next_match = min(upcoming, key=lambda m: m.get("date") or "")
        try:
            dt = datetime.fromisoformat(next_match.get("date")) if next_match.get("date") else None
            fixture_time = dt.strftime("%a, %d %b %Y %H:%M") if dt else ""
        except Exception:
            fixture_time = ""
        st.markdown(
            match_card_html(
                next_match.get("home_team", ""),
                next_match.get("away_team", ""),
                next_match.get("home_score"),
                next_match.get("away_score"),
                next_match.get("status", "scheduled"),
                next_match.get("minutes_elapsed") or "",
                round_label=next_match.get("round", ""),
                time=fixture_time,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("---")
    display_disclaimer()
    st.caption(f"{service.get_current_name()} · {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
