"""Regression tests for bugs fixed after code review — one class per area."""

import json
import sys
import time
from datetime import timedelta, timezone
from types import SimpleNamespace
from unittest import mock

import pytest

from app.pages import fixtures, home, international, live, stats, todays_fixtures, track_record
from app.ui import fixture_id
from scripts import retrain
from src.data import league_service, odds, prediction_log, utils
from src.data.league_service import LeagueService, _append_form, _newly_finished
from src.data.prediction_engine import _score_matrix
from src.data.sources.composite import CompositeDataSource
from src.data.utils import sast_now


def _pred(h=0.5, d=0.3, a=0.2):
    return {"model": "x", "outcome_probabilities": {"home_win": h, "draw": d, "away_win": a}}


def _fixture(home_team="Arsenal", away_team="Chelsea", days=2, mid=None, **extra):
    when = (sast_now() + timedelta(days=days)).replace(microsecond=0)
    return {"match_id": mid, "home_team": home_team, "away_team": away_team,
            "date": when.isoformat(), "status": "scheduled", **extra}


def _bare_service(code="PL", **attrs):
    """A LeagueService without the network-bound constructor."""
    svc = LeagueService.__new__(LeagueService)
    svc._current_code = code
    svc._current_league = {"name": code}
    for k, v in attrs.items():
        setattr(svc, k, v)
    return svc


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(prediction_log, "LOG_PATH", tmp_path / "log.json")
    monkeypatch.setattr(prediction_log, "_entries", None)
    monkeypatch.setattr(prediction_log, "_entries_mtime", None)
    return prediction_log


@pytest.fixture
def http(tmp_path, monkeypatch):
    """cached_get against a temp cache dir, with a mock session and no sleeps."""
    session = mock.Mock()
    sleeps = []
    monkeypatch.setattr(utils, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(utils, "_session", lambda: session)
    monkeypatch.setattr(utils, "_STALE_SERVED", {})
    monkeypatch.setattr(utils.time, "sleep", sleeps.append)
    return SimpleNamespace(session=session, sleeps=sleeps, dir=tmp_path)


class TestIdlessFixtures:
    def test_logged_and_settled(self, log):
        m = _fixture(days=1)
        log.record("PL", [(m, _pred())])
        assert list(log._load()) == [f"PL|Arsenal|Chelsea|{m['date'][:10]}"]
        log.settle("PL", [dict(m, status="full_time", home_score=2, away_score=0)])
        assert next(iter(log._load().values()))["result"] == "home_win"

    def test_same_fixture_with_an_id_reuses_the_entry(self, log):
        m = _fixture()
        log.record("PL", [(m, _pred())])
        log.record("PL", [(dict(m, match_id="fd-1"), _pred(0.6, 0.2, 0.2))])
        (entry,) = log._load().values()
        assert (entry["match_id"], entry["p_home"]) == ("fd-1", 0.6)

    def test_unidentifiable_row_is_skipped(self, log):
        log.record("PL", [(_fixture(home_team=None), _pred())])
        assert log._load() == {}

    def test_track_predictions_includes_them(self, log):
        svc = _bare_service(matches=[_fixture()])
        svc.predict = lambda h, a: _pred()
        svc.track_predictions()
        assert len(log._load()) == 1

    @pytest.mark.parametrize("mid,expected", [
        ("m1", "m1"),
        (None, "A_B_2026-12-24"),
        ("", "A_B_2026-12-24"),
    ])
    def test_fixture_id(self, mid, expected):
        m = {"match_id": mid, "home_team": "A", "away_team": "B", "date": "2026-12-24T15:00:00"}
        assert fixture_id(m) == expected

    def test_todays_page_keeps_predictions_apart(self, log):
        # Keyed on a missing match_id, the second would overwrite the first.
        fixtures = [_fixture(league_code="PL"), _fixture("Leeds", "Spurs", league_code="PL")]
        svc = mock.Mock()
        svc.predict_fixture.side_effect = [_pred(0.5), _pred(0.6)]
        with mock.patch.object(todays_fixtures, "get_league_service", return_value=svc):
            predictions = todays_fixtures._predict_all_matches(fixtures)
        with mock.patch.object(todays_fixtures, "st"), \
             mock.patch.object(todays_fixtures, "match_card_html") as card:
            for m in fixtures:
                todays_fixtures._render_match(m, predictions)
        shown = [c.kwargs["prediction"] for c in card.call_args_list]
        assert shown == [_pred(0.5), _pred(0.6)]


class TestLogWrites:
    def test_identical_prediction_is_not_rewritten(self, log):
        m = _fixture(mid="1")
        log.record("PL", [(m, _pred())])
        with mock.patch.object(log, "_save") as save:
            log.record("PL", [(m, _pred())])
            save.assert_not_called()
            log.record("PL", [(m, _pred(0.6, 0.2, 0.2))])
            save.assert_called_once()

    def test_save_merges_entries_from_another_writer(self, log):
        log.record("PL", [(_fixture(mid="1"), _pred())])
        ours = dict(log._load())
        data = json.loads(log.LOG_PATH.read_text(encoding="utf-8"))
        data["entries"]["PL|other"] = dict(data["entries"]["PL|1"], match_id="other")
        data["entries"]["PL|1"]["p_home"] = 0.01
        log.LOG_PATH.write_text(json.dumps(data), encoding="utf-8")
        log._entries_mtime = -1.0  # the file changed after our load
        log._save(ours)
        saved = json.loads(log.LOG_PATH.read_text(encoding="utf-8"))["entries"]
        assert set(saved) == {"PL|1", "PL|other"}
        assert saved["PL|1"]["p_home"] == 0.5  # ours wins on a shared key


class TestMalformedEntries:
    @pytest.mark.parametrize("bad", [{}, {"p_home": None, "p_draw": 0.3, "p_away": 0.2},
                                     {"p_home": "?", "p_draw": 0.3, "p_away": 0.2}])
    def test_reports_skip_entries_without_probs(self, log, monkeypatch, bad):
        day = sast_now() - timedelta(days=1)
        base = {"league": "PL", "home_team": "Arsenal", "away_team": "Chelsea",
                "date": day.isoformat(), "result": "home_win"}
        log._load().update({
            "PL|bad": {**base, **bad},
            "PL|ok": {**base, "p_home": 0.5, "p_draw": 0.3, "p_away": 0.2},
        })
        rows = [{"date": day.date(), "home": "Arsenal", "away": "Chelsea", "probs": (0.5, 0.3, 0.2)}]
        monkeypatch.setattr(odds, "_rows", lambda *a: rows)
        assert odds.benchmark()["n"] == 1
        assert log.summary()["n"] == 1
        assert sorted(str(e["correct"]) for e in log.history()) == ["None", "True"]


class TestLiveWindow:
    @pytest.mark.parametrize("hours_ago,tz_hours,shown", [
        (20, -5, True),   # local wall clock reads 27h ago
        (25, 9, False),   # local wall clock reads 18h ago
        (20, None, True),
        (25, None, False),
    ])
    def test_kickoff_is_converted_to_sast(self, hours_ago, tz_hours, shown):
        kickoff = sast_now() - timedelta(hours=hours_ago)
        if tz_hours is not None:
            sast = timezone(timedelta(hours=2))
            kickoff = kickoff.replace(tzinfo=sast).astimezone(timezone(timedelta(hours=tz_hours)))
        assert live._within_live_window({"date": kickoff.isoformat()}) is shown


class TestAwareKickoffs:
    # 20:00 UTC-5 on the 24th is 03:00 SAST on the 25th.
    AWARE = "2026-12-24T20:00:00-05:00"

    @pytest.mark.parametrize("label", [
        lambda m: str(todays_fixtures._match_date(m)),
        lambda m: str(fixtures.kickoff_sast(m["date"]).date()),
        lambda m: fixtures._date_label(m),
        lambda m: international._date_label(m),
        lambda m: track_record._kickoff_text(m["date"]),
    ])
    def test_day_is_the_sast_day(self, label):
        assert "25" in label({"date": self.AWARE})

    @pytest.mark.parametrize("raw,expected", [
        (AWARE, "2026-12-25 03:00"), ("2026-12-24T15:00:00", "2026-12-24 15:00"),
        ("2026-12-24", "2026-12-24"), (None, ""),
    ])
    def test_track_record_text(self, raw, expected):
        assert track_record._kickoff_text(raw) == expected

    def test_todays_page_time(self):
        m = _fixture(date=self.AWARE)
        with mock.patch.object(todays_fixtures, "st"), \
             mock.patch.object(todays_fixtures, "match_card_html") as card:
            todays_fixtures._render_match(m)
        assert card.call_args.kwargs["time"] == "03:00"

    @pytest.mark.parametrize("raw,upcoming", [
        (AWARE, True), ("2026-12-24T20:00:00", False), ("2026-12-25", True), (None, False),
    ])
    def test_is_upcoming(self, monkeypatch, raw, upcoming):
        monkeypatch.setattr(utils, "sast_now", lambda: utils.datetime(2026, 12, 25, 1))
        assert utils.is_upcoming({"status": "scheduled", "date": raw}) is upcoming


class TestCacheLocation:
    def test_http_cache_is_inside_the_repo(self):
        assert utils.CACHE_DIR == league_service.MODEL_CACHE_DIR


class TestLiveResults:
    @staticmethod
    def _ft(home_team, away_team, mid=None, date="2026-12-20T15:00:00"):
        return {"match_id": mid, "home_team": home_team, "away_team": away_team, "date": date,
                "status": "full_time", "home_score": 2, "away_score": 0}

    def test_idless_result_is_new_once(self):
        done = self._ft("Arsenal", "Chelsea")
        before = [dict(done, status="live")]
        assert _newly_finished(before, [done]) == [done]
        assert _newly_finished([done], [done]) == []

    def test_switching_feeds_does_not_repeat_results(self):
        old = [self._ft("Manchester City", "Arsenal FC", "fd-1")]
        new = [self._ft("Man City", "Arsenal", "tsdb-9"), self._ft("Leeds", "Spurs", "tsdb-10")]
        assert _newly_finished(old, new) == new[1:]

    def test_reverse_fixture_is_a_different_result(self):
        new = self._ft("Chelsea", "Arsenal")
        assert _newly_finished([self._ft("Arsenal", "Chelsea")], [new]) == [new]

    def test_no_baseline_patches_nothing(self):
        assert _newly_finished([], [self._ft("Arsenal", "Chelsea", "1")]) == []

    def test_live_refresh_updates_the_table_once(self):
        done = self._ft("Arsenal", "Chelsea")
        svc = _bare_service(
            matches=[dict(done, status="live", home_score=1)], _historical_matches=[], _related={},
            standings=[{"team": "Chelsea", "points": 1, "played": 1},
                       {"team": "Arsenal", "points": 0, "played": 1}],
            _engine=mock.Mock(), _engine_signature="old", _team_contexts={}, _group_match_cache={},
            _lock=league_service.threading.RLock(), _source=mock.Mock(),
            _train_engine=mock.Mock(), _build_team_contexts=mock.Mock(return_value={}),
        )
        svc._source.get_matches_with_source.side_effect = lambda cfg: ([dict(done)], "feed")
        with mock.patch.object(league_service, "_memo_put"):
            svc.refresh_live_matches()
            svc.refresh_live_matches()
        assert [(r["team"], r["points"], r["played"]) for r in svc.standings] == [
            ("Arsenal", 3, 2), ("Chelsea", 1, 2)]
        assert svc._train_engine.call_count == 1


class TestLeagueRegistry:
    @pytest.mark.parametrize("registry,default", [
        ({"BL1": {}, "SA": {"default": True}}, "SA"),
        ({"BL1": {}, "SA": {}}, "BL1"),
    ])
    def test_works_without_pl(self, monkeypatch, registry, default):
        monkeypatch.setattr(league_service, "_leagues_registry_cache", registry)
        monkeypatch.setattr(LeagueService, "_load_leagues", lambda self: registry)
        monkeypatch.setattr(LeagueService, "_refresh", lambda self, refit=False: None)
        assert league_service.league_codes() == list(registry)
        assert LeagueService().get_current_code() == default

    def test_empty_registry_is_an_error(self, monkeypatch):
        monkeypatch.setattr(league_service, "_leagues_registry_cache", {})
        with pytest.raises(ValueError):
            league_service.league_codes()


class TestAtomicWrites:
    def test_failed_write_keeps_the_old_file(self, tmp_path):
        path = tmp_path / "report.json"
        utils.atomic_write_json(path, {"ok": 1})
        with pytest.raises(TypeError):
            utils.atomic_write_json(path, {"fine": 1, "bad": object()})
        assert json.loads(path.read_text(encoding="utf-8")) == {"ok": 1}
        assert list(tmp_path.iterdir()) == [path]

    def test_retrain_writes_its_report(self, tmp_path, monkeypatch):
        svc = mock.Mock(matches=[])
        svc.train.return_value = {"fitted": True, "teams_in_model": 0, "matches_used": 0}
        svc.get_current_name.return_value = "Bundesliga"
        monkeypatch.setattr(retrain, "MODEL_CACHE_DIR", tmp_path)
        monkeypatch.setattr(retrain, "LeagueService", lambda code: svc)
        monkeypatch.setattr(retrain, "bust_live_cache", lambda s: None)
        monkeypatch.setattr(sys, "argv", ["retrain.py", "--leagues", "BL1"])
        retrain.main()
        report = json.loads((tmp_path / "last_retrain_report.json").read_text(encoding="utf-8"))
        assert [e["league"] for e in report["leagues"]] == ["BL1"]


class TestModelSignature:
    @pytest.fixture
    def svc(self, tmp_path, monkeypatch):
        monkeypatch.setattr(league_service, "MODEL_CACHE_DIR", tmp_path)
        svc = _bare_service()
        svc._save_model(SimpleNamespace(fitted=True, to_dict=lambda: {"elo": {}}), "sig-1")
        return svc

    def test_sidecar_answers_without_the_model(self, svc):
        with mock.patch.object(league_service.json, "load", wraps=json.load) as load:
            assert svc._model_is_fresh("sig-1")
            assert not svc._model_is_fresh("sig-2")
        assert {c.args[0].name for c in load.call_args_list} == {str(svc._signature_path())}

    def test_model_replaced_by_another_writer(self, svc):
        svc._model_path().write_text('{"results_signature": "sig-2", "x": 1}', encoding="utf-8")
        assert svc._model_is_fresh("sig-2")
        assert not svc._model_is_fresh("sig-1")

    def test_model_without_sidecar(self, svc):
        svc._signature_path().unlink()
        assert svc._model_is_fresh("sig-1")

    def test_missing_model_is_not_fresh(self, svc):
        svc._model_path().unlink()
        assert not svc._model_is_fresh("sig-1")


class TestStandingsForm:
    @pytest.mark.parametrize("before,result,after", [
        ("WWDLW", "L", "WDLWL"),
        ("W,W,D,L,W", "L", "W,D,L,W,L"),
        ("W", "D", "WD"),
        ("", "W", "W"),
        (None, "W", "W"),
    ])
    def test_append_form(self, before, result, after):
        assert _append_form(before, result) == after

    def test_results_patch_form_in_date_order(self):
        rows = [{"team": t, "played": 5, "form": f} for t, f in (("A", "WWWWW"), ("B", ""))]
        results = [
            {"home_team": "A", "away_team": "B", "home_score": h, "away_score": a, "date": d}
            for h, a, d in ((1, 1, "2026-12-20"), (0, 1, "2026-12-10"))
        ]
        table = {r["team"]: r for r in _bare_service()._apply_results_to_standings(rows, results)}
        assert table["A"]["form"] == "WWWLD"
        assert table["B"]["form"] == ""  # unknown history stays blank
        assert rows[0]["form"] == "WWWWW"


class TestOddsPrefetch:
    def test_predict_never_fetches(self, monkeypatch):
        m = _fixture()
        row = {"date": prediction_log.kickoff_sast(m["date"]).date(),
               "home": "Arsenal", "away": "Chelsea", "probs": (0.2, 0.2, 0.6)}
        fetch = mock.Mock(side_effect=AssertionError("network"))
        monkeypatch.setattr(odds, "cached_get", fetch)
        monkeypatch.setattr(odds, "_rows_memo", {})
        svc = _bare_service(matches=[m], _odds_rows=[row])
        assert svc._market_probs("Arsenal", "Chelsea") == (0.2, 0.2, 0.6)
        svc._odds_rows = []
        assert svc._market_probs("Arsenal", "Chelsea") is None
        fetch.assert_not_called()

    def test_upcoming_rows_covers_fixtures_and_season_files(self, monkeypatch):
        monkeypatch.setattr(odds, "_fixture_rows", lambda code: ["fixtures"])
        monkeypatch.setattr(odds, "_rows", lambda code, season: [season])
        m = _fixture()
        season = odds._season_code(prediction_log.kickoff_sast(m["date"]).date())
        # A years-old leftover must not pull in a finished season's file.
        stale = _fixture(days=-800)
        assert odds.upcoming_rows("PL", [m, stale]) == ["fixtures", season]
        assert odds.upcoming_rows("PSL", [m]) == []

    def test_prefetch_failure_does_not_fail_a_refresh(self, monkeypatch):
        monkeypatch.setattr(odds, "upcoming_rows", mock.Mock(side_effect=RuntimeError))
        assert _bare_service()._fetch_odds([]) == []

    @pytest.mark.parametrize("url,stale", [
        (odds._FIXTURES_URL, False),
        (odds._URL.format(season="2627", div="E0"), False),
        ("https://api.football-data.org/v4/matches", True),
    ])
    def test_stale_odds_do_not_flag_match_data(self, monkeypatch, url, stale):
        monkeypatch.setattr(utils, "_STALE_SERVED", {url: time.time()})
        assert league_service._matches_served_stale(0) is stale


class TestEscaping:
    EVIL = "<svg/>"  # fits the 10-character date slice

    def _calls(self, fake_st):
        return "".join(str(c.args[0]) for c in
                       fake_st.markdown.call_args_list + fake_st.caption.call_args_list)

    def _service(self):
        svc = mock.Mock()
        svc.get_teams.return_value = ["A", "B"]
        svc.get_matches.return_value = []
        svc.get_team_form.return_value = [
            {"date": self.EVIL, "opponent": self.EVIL, "venue": "H", "result": "W", "score": "1-0"}]
        svc.get_h2h.return_value = ({}, [
            {"home_team": self.EVIL, "away_team": "B", "home_score": 1, "away_score": 0,
             "date": self.EVIL}])
        return svc

    @pytest.mark.parametrize("module,render", [
        (stats, lambda svc: stats._render_form(svc)),
        (stats, lambda svc: stats._render_h2h(svc)),
        (home, lambda svc: home._render_favourite_team(svc, "A")),
    ])
    def test_feed_strings_are_escaped(self, module, render):
        fake_st = mock.MagicMock()
        fake_st.columns.side_effect = lambda n: [mock.MagicMock() for _ in range(n)]
        fake_st.selectbox.side_effect = ["A", "B"]
        with mock.patch.object(module, "st", fake_st):
            render(self._service())
        out = self._calls(fake_st)
        assert "&lt;svg/&gt;" in out
        assert self.EVIL not in out


class _Source:
    def __init__(self, name, rows=None):
        self.name, self.rows = name, rows

    def is_available(self, cfg):
        return True

    def get_matches(self, cfg, season=None):
        if self.rows is None:
            raise RuntimeError("feed down")
        return self.rows

    get_standings = get_matches


class TestCompositeCascade:
    @pytest.mark.parametrize("method", ["get_matches_with_source", "get_standings_with_source"])
    def test_crash_falls_through_to_next_source(self, method):
        sources = [_Source("broken"), _Source("good", [{"team": "A"}])]
        composite = CompositeDataSource(sources, sources)
        assert getattr(composite, method)({}) == ([{"team": "A"}], "good")


class TestScoreMatrix:
    @pytest.mark.parametrize("home_exp,away_exp", [(1.4, 1.1), (4.5, 0.6), (0.6, 4.5)])
    @pytest.mark.parametrize("rho", [0.0, -0.1])
    def test_sums_to_one(self, home_exp, away_exp, rho):
        assert sum(map(sum, _score_matrix(home_exp, away_exp, rho))) == pytest.approx(1.0)

    def test_grows_for_high_scoring_matchups(self):
        low, high = _score_matrix(0.8, 0.8, 0.0), _score_matrix(4.5, 0.8, 0.0)
        assert len(low) == 7
        assert len(low) < len(high) <= 13


class TestHttpRetries:
    @pytest.mark.parametrize("header,attempt,expected", [
        (None, 0, 1.5), ("0", 0, 1.5), ("0", 1, 3.0), ("junk", 0, 1.5),
        ("5", 0, 5.0), ("600", 0, 8.0),
    ])
    def test_backoff_floor_and_cap(self, header, attempt, expected):
        response = mock.Mock(headers={"Retry-After": header} if header else {})
        assert utils._retry_delay(response, attempt) == expected

    def test_rate_limited_fetch_waits_between_attempts(self, http):
        limited = mock.Mock(status_code=429, headers={"Retry-After": "0"})
        good = mock.Mock(status_code=200)
        good.json.return_value = {"ok": 1}
        http.session.get.side_effect = [limited, good]
        assert utils.cached_get("https://x.test/a") == {"ok": 1}
        assert http.sleeps == [1.5]

    def test_stale_served_map_is_capped(self, http, monkeypatch):
        monkeypatch.setattr(utils, "_STALE_MAX", 3)
        http.session.get.side_effect = ValueError("bad payload")
        urls = [f"https://x.test/{i}" for i in range(5)]
        for i, url in enumerate(urls):
            (http.dir / utils._cache_key(url)).write_text("{}", encoding="utf-8")
            with mock.patch.object(utils.time, "time", return_value=time.time() + 1e6 + i):
                assert utils.cached_get(url) == {}
        assert list(utils._STALE_SERVED) == urls[-3:]
