"""Statistics page: team form, head-to-head and league trends."""

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui import (
    COLORS,
    _light_mode,
    apply_theme,
    display_disclaimer,
    display_header,
    safe_html,
    show_info_message,
)
from src.data import LeagueService


def render(service: LeagueService):
    apply_theme()
    display_header(service.get_current_name(), "Team form & league stats")

    tab1, tab2, tab3 = st.tabs(["📈 Team Form", "🤝 Head-to-Head", "⚽ League Trends"])

    with tab1:
        _render_form(service)
    with tab2:
        _render_h2h(service)
    with tab3:
        _render_trends(service)

    st.markdown("---")
    display_disclaimer()


def _render_form(service: LeagueService):
    st.markdown("### 📈 Recent Form")
    teams = service.get_teams()
    if not teams:
        show_info_message("No team data available.")
        return

    team = st.selectbox("Select a team", teams, key="form_team")
    n = st.slider("Number of matches", 3, 10, 5, key="form_n")
    form = service.get_team_form(team, n=n)
    if not form:
        st.info("No completed matches for this team yet.")
        return

    for f in form:
        color = {"W": "var(--fv-accent)", "D": "#f1c40f", "L": "#e74c3c"}.get(
            f.get("result"), "var(--fv-muted)"
        )
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; padding:0.5rem; background:var(--fv-card); border-radius:8px; margin:0.3rem 0;">
                <span style="font-weight:700; color:{color};">{safe_html(f.get('result', ''))}</span>
                <span style="color:var(--fv-text);">{safe_html(f.get('venue', ''))} · {safe_html(f.get('opponent', ''))}</span>
                <span style="color:var(--fv-muted);">{safe_html(f.get('score', ''))}</span>
                <span style="color:var(--fv-muted); font-size:0.75rem;">{safe_html((f.get('date') or '')[:10])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_h2h(service: LeagueService):
    st.markdown("### 🤝 Head-to-Head")
    teams = service.get_teams()
    if len(teams) < 2:
        show_info_message("Need at least two teams.")
        return

    c1, c2 = st.columns(2)
    with c1:
        a = st.selectbox("Team A", teams, key="h2h_a")
    with c2:
        b = st.selectbox("Team B", [t for t in teams if t != a], key="h2h_b")

    record, matches = service.get_h2h(a, b)
    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-around; padding:1rem; background:var(--fv-card); border-radius:12px; margin:1rem 0;">
            <div style="text-align:center;"><div style="font-size:1.5rem; font-weight:800; color:var(--fv-accent);">{record.get('a_wins', 0)}</div><div>{safe_html(a)} wins</div></div>
            <div style="text-align:center;"><div style="font-size:1.5rem; font-weight:800; color:#f1c40f;">{record.get('draws', 0)}</div><div>Draws</div></div>
            <div style="text-align:center;"><div style="font-size:1.5rem; font-weight:800; color:#e74c3c;">{record.get('b_wins', 0)}</div><div>{safe_html(b)} wins</div></div>
            <div style="text-align:center;"><div style="font-size:1.5rem; font-weight:800;">{record.get('a_gf', 0)}:{record.get('a_ga', 0)}</div><div>Goals ({safe_html(a)}:{safe_html(b)})</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if matches:
        st.markdown("#### Recent meetings")
        for m in list(reversed(matches))[:5]:
            st.markdown(
                safe_html(
                    f"{m.get('home_team', '?')} {m.get('home_score', '?')}-{m.get('away_score', '?')} "
                    f"{m.get('away_team', '?')} · {(m.get('date') or '')[:10]}"
                )
            )


def _render_trends(service: LeagueService):
    st.markdown("### ⚽ League Trends")
    standings = service.get_standings()
    if not standings:
        show_info_message("No standings to plot.")
        return

    df = pd.DataFrame(standings)
    if not {"goals_for", "points", "team"} <= set(df.columns):
        show_info_message("Standings data is missing goal/point columns for this league.")
        return
    fig = px.scatter(
        df,
        x="goals_for",
        y="points",
        text="team",
        title="Goals For vs Points",
        labels={"goals_for": "Goals For", "points": "Points"},
        color_discrete_sequence=["#00ff85"],
    )
    fig.update_traces(textposition="top center", marker=dict(size=10))
    # Theme-aware like create_scoreline_chart — dark text/grid in Light mode.
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["card"] if _light_mode() else COLORS["text"]),
        xaxis=dict(gridcolor=COLORS["muted"] if _light_mode() else "#2c3e50"),
        yaxis=dict(gridcolor=COLORS["muted"] if _light_mode() else "#2c3e50"),
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)
