"""TheSportsDB source (free demo key, or personal API key)."""

import logging
import os
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from ..utils import TTL_CURRENT, TTL_HISTORICAL, TTL_LIVE, cached_get, sast_now, to_sast
from .base import DataSource

logger = logging.getLogger(__name__)

API_BASE = "https://www.thesportsdb.com/api/v1/json"

STATUS_MAP = {
    "FT": "full_time",
    "AET": "full_time",
    "PEN": "full_time",
    "Match Finished": "full_time",
    "AWARDED": "full_time",
    "WO": "full_time",
    "NS": "scheduled",
    "LIVE": "live",
    "HT": "half_time",
    "1H": "live",
    "2H": "live",
    "ET": "live",
    "P": "live",
    "SUSP": "live",
    "INT": "live",
    "POSTP": "postponed",
    "CANC": "cancelled",
    "ABD": "cancelled",
}


def _api_key() -> str:
    return os.getenv("THESPORTSDB_API_KEY") or "123"


def _normalize_team(name: str) -> str:
    """Return a short display name from the TheSportsDB team string."""
    if not name:
        return ""
    return name.strip()


def _int(value: Any) -> int:
    """TheSportsDB sometimes returns "" or null in numeric fields — one dirty
    row shouldn't kill the whole standings table."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class TheSportsDBSource(DataSource):
    """Provider that reads from thesportsdb.com."""

    name = "thesportsdb"

    def is_available(self, league_config: Dict[str, Any]) -> bool:
        return "thesportsdb" in league_config

    def _base_url(self) -> str:
        return f"{API_BASE}/{_api_key()}"

    def get_matches(
        self, league_config: Dict[str, Any], season: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        cfg = league_config.get("thesportsdb", {})
        league_id = cfg.get("league_id")
        if not league_id:
            return []
        season_param = season or cfg.get("season", "")
        season_url = f"{self._base_url()}/eventsseason.php?id={league_id}&s={season_param}"
        # An explicit `season` arg means a historical pull — immutable data.
        data = cached_get(
            season_url, ttl_seconds=TTL_HISTORICAL if season else TTL_CURRENT
        )

        events = []
        if data:
            events = data.get("events") or []

        # For the current season, also fetch upcoming fixtures which are sometimes
        # not included in the full-season response (e.g. UEFA competitions).
        if season_param and season_param == cfg.get("season"):
            next_url = f"{self._base_url()}/eventsnextleague.php?id={league_id}"
            next_data = cached_get(next_url, ttl_seconds=900)
            if next_data:
                seen = {e.get("idEvent") for e in events}
                for e in next_data.get("events") or []:
                    if e.get("idEvent") and e.get("idEvent") not in seen:
                        events.append(e)

        matches = []
        for e in events:
            status = STATUS_MAP.get(e.get("strStatus"), "scheduled")
            home = _normalize_team(e.get("strHomeTeam", ""))
            away = _normalize_team(e.get("strAwayTeam", ""))
            home_score = e.get("intHomeScore")
            away_score = e.get("intAwayScore")

            if status == "full_time":
                try:
                    home_score = int(home_score)
                    away_score = int(away_score)
                except (ValueError, TypeError):
                    # FT with a missing/unparseable score is a data gap,
                    # not a 0-0 — skip rather than fabricate a result.
                    continue
            else:
                home_score = None
                away_score = None

            ts = e.get("strTimestamp")
            dt = None
            if ts:
                try:
                    dt = to_sast(datetime.fromisoformat(ts.replace("Z", "+00:00")), "UTC")
                except ValueError:
                    pass

            if status == "full_time":
                minutes = "FT"
            elif status == "scheduled" and dt is not None:
                minutes = dt.strftime("%H:%M") + " SAST"
            else:
                minutes = status.replace("_", " ").title()
            matches.append(
                {
                    "match_id": str(e.get("idEvent", f"{home}_{away}")),
                    "home_team": home,
                    "away_team": away,
                    "home_score": home_score,
                    "away_score": away_score,
                    "date": dt.isoformat() if dt else None,
                    "round": f"Matchday {e.get('intRound', '')}",
                    "status": status,
                    "minutes_elapsed": minutes,
                    "venue": e.get("strVenue") or None,
                    "source": self.name,
                }
            )
        matches.sort(key=lambda x: x["date"] or "")
        return matches

    def get_matches_by_date(
        self, target_date: Optional[date] = None
    ) -> List[Dict[str, Any]]:
        """Return all soccer matches for a specific date via TheSportsDB eventsday."""
        today = sast_now().date()
        target = target_date or today
        date_str = target.strftime("%Y-%m-%d")
        url = f"{self._base_url()}/eventsday.php?d={date_str}&s=Soccer"
        data = cached_get(
            url,
            ttl_seconds=TTL_LIVE if target == today else TTL_HISTORICAL,
        )
        if not data:
            return []

        events = data.get("events") or []
        matches = []
        for e in events:
            status = STATUS_MAP.get(e.get("strStatus"), "scheduled")
            home = _normalize_team(e.get("strHomeTeam", ""))
            away = _normalize_team(e.get("strAwayTeam", ""))
            if not home or not away:
                continue

            home_score = e.get("intHomeScore")
            away_score = e.get("intAwayScore")
            if status == "full_time":
                try:
                    home_score = int(home_score)
                    away_score = int(away_score)
                except (ValueError, TypeError):
                    # FT with a missing/unparseable score is a data gap,
                    # not a 0-0 — skip rather than fabricate a result.
                    continue
            else:
                home_score = None
                away_score = None

            ts = e.get("strTimestamp")
            dt = None
            if ts:
                try:
                    dt = to_sast(datetime.fromisoformat(ts.replace("Z", "+00:00")), "UTC")
                except ValueError:
                    pass

            if status == "full_time":
                minutes = "FT"
            elif status == "scheduled" and dt is not None:
                minutes = dt.strftime("%H:%M") + " SAST"
            else:
                minutes = status.replace("_", " ").title()

            league_name = e.get("strLeague", "")
            league_id = e.get("idLeague") or ""
            league_code = (
                str(league_id)
                if league_id
                else league_name.lower().replace(" ", "_").replace("-", "_")[:20]
            )

            matches.append(
                {
                    "match_id": str(e.get("idEvent", f"{home}_{away}")),
                    "home_team": home,
                    "away_team": away,
                    "home_score": home_score,
                    "away_score": away_score,
                    "date": dt.isoformat() if dt else None,
                    "round": f"Matchday {e.get('intRound', '')}" if e.get("intRound") else "",
                    "status": status,
                    "minutes_elapsed": minutes,
                    "venue": e.get("strVenue") or None,
                    "source": self.name,
                    "league_name": league_name,
                    "league_code": league_code,
                }
            )

        matches.sort(key=lambda x: (x.get("league_name", ""), x["date"] or ""))
        return matches

    def get_standings(
        self, league_config: Dict[str, Any], season: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        cfg = league_config.get("thesportsdb", {})
        league_id = cfg.get("league_id")
        if not league_id:
            return []
        season_param = season or cfg.get("season", "")
        url = f"{self._base_url()}/lookuptable.php?l={league_id}&s={season_param}"
        data = cached_get(
            url, ttl_seconds=TTL_HISTORICAL if season else TTL_CURRENT
        )
        if not data:
            return []

        table = data.get("table") or []
        rows = []
        for row in table:
            team = _normalize_team(row.get("strTeam", ""))
            rows.append(
                {
                    "position": _int(row.get("intRank")) or None,
                    "team": team,
                    "played": _int(row.get("intPlayed")),
                    "won": _int(row.get("intWin")),
                    "drawn": _int(row.get("intDraw")),
                    "lost": _int(row.get("intLoss")),
                    "goals_for": _int(row.get("intGoalsFor")),
                    "goals_against": _int(row.get("intGoalsAgainst")),
                    "goal_difference": _int(row.get("intGoalDifference")),
                    "points": _int(row.get("intPoints")),
                    "form": row.get("strForm", ""),
                }
            )
        return rows
