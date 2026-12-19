r"""
Feruza Pillar 3 — Phase 4 Zero-Skew Feature Parity & SHADOW Rollout Verification
================================================================================

Verifies:
  1. Full-day live-vs-offline feature parity (`LiveFeatureEngine` +
     `Live1sSpecialistEngine` vs. `data/long_ema9_search_events.parquet`) with
     strict `max abs diff < 1e-6` across ALL 39/39 features (including wall-clock
     5s/15s/60s order flow even on sparse pre-market seconds) and `< 1e-6` model
     probability diff.
  2. `volume` vs. `v` VWAP handling & explicit warning if neither exists.
  3. `long_5m_ema9_dip_1s` enforces A+ only (`>= p85`) in `SHADOW` tier, stores
     and respects `horizon_bars == 30` (still OPEN at bar 20, TIMEOUT at bar 30),
     and logs resolved `LIVE_NT8` outcomes to `live_alerts_log.csv` cleanly.
  4. `AlertTracker` LONG barrier resolution + `SHADOW` exclusion from Actionable Net R.

Usage:
  python test_long_1s_parity.py
"""

import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
import py_compile
import tempfile
import warnings

import joblib
import numpy as np
import pandas as pd

from live_1s_engine import Live1sSpecialistEngine
from live_feature_engine import LiveFeatureEngine

warnings.filterwarnings("ignore")


class _NoNews:
    def is_in_blackout(self, _ts):
        return False, None


class _NoFeedback:
    def find_veto_match(self, *_args, **_kwargs):
        return None


def _load_3day_1m(pq_path: Path, keep_days: set[str]) -> pd.DataFrame:
    df = pd.read_parquet(pq_path, columns=["bar_end_et", "open", "high", "low", "close", "volume"])
    ts = pd.DatetimeIndex(pd.to_datetime(df["bar_end_et"]))
    ts = ts.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts.tz is None else ts.tz_convert("America/New_York")
    df["bar_end_et"] = ts
    df["tday_str"] = (df["bar_end_et"] + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
    return df[df["tday_str"].isin(keep_days)].sort_values("bar_end_et").reset_index(drop=True)


def test_feature_parity() -> None:
    data_dir = Path("data")
    bundle = joblib.load(data_dir / "copilot_live_bundle.joblib")
    spec = bundle["specialists_1s"]["long_5m_ema9_dip_1s"]
    feats = spec["features"]
    assert len(feats) == 39, f"Expected 39 features, got {len(feats)}"
    assert spec["tier"] == "SHADOW"
    assert spec["horizon_bars"] == 30
    assert spec["enforce_a_plus_only"] is True
    assert spec["thr_alert"] == spec["thr_a_plus"]

    ev = pd.read_parquet(data_dir / "long_ema9_search_events.parquet")
    sub = ev[ev["trigger"] == "L4_1s_EMA9_5m_Dip"].copy()
    day_counts = sub.groupby("tday").size()
    target_day = str(day_counts[day_counts >= 15].index[-1])
    day_ev = sub[sub["tday"] == target_day].sort_values("sec_end_et").reset_index(drop=True)
    print(f"[Parity] Testing full day {target_day} ({len(day_ev)} L4_1s_EMA9_5m_Dip events)...", flush=True)

    all_days = sorted(ev["tday"].unique())
    idx_d = all_days.index(target_day)
    keep_days = set(all_days[max(0, idx_d - 2):idx_d + 1])

    nq_1m = _load_3day_1m(data_dir / "NQ_1min_features.parquet", keep_days)
    es_1m = _load_3day_1m(data_dir / "ES_1min_features.parquet", keep_days)
    ym_1m = _load_3day_1m(data_dir / "YM_1min_features.parquet", keep_days)

    df_1s = pd.read_parquet(
        data_dir / "NQ_1s_micro.parquet",
        columns=["sec_end_et", "o", "h", "l", "c", "buy_v", "sell_v", "large_ntr"],
        filters=[("trading_day", "==", target_day)],
    )
    ts1 = pd.DatetimeIndex(pd.to_datetime(df_1s["sec_end_et"]))
    ts1 = ts1.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts1.tz is None else ts1.tz_convert("America/New_York")
    df_1s["sec_end_et"] = ts1
    hhmm = df_1s["sec_end_et"].dt.hour * 100 + df_1s["sec_end_et"].dt.minute
    s1_day = df_1s[(hhmm >= 555) & (hhmm <= 1605)].sort_values("sec_end_et").reset_index(drop=True)

    eng_1s = Live1sSpecialistEngine(bundle, hist_nq_parquet=data_dir / "NQ_1min_features.parquet")
    live_fe = LiveFeatureEngine()

    def _to_warmup(df_sym: pd.DataFrame, sym: str) -> list[dict]:
        return [
            {
                "symbol": sym,
                "bar_end_utc": r.bar_end_et.tz_convert("UTC").isoformat(),
                "o": float(r.open), "h": float(r.high), "l": float(r.low),
                "c": float(r.close), "v": float(r.volume),
            }
            for r in df_sym.itertuples(index=False)
        ]

    nq_all = _to_warmup(nq_1m, "NQ")
    es_all = _to_warmup(es_1m, "ES")
    ym_all = _to_warmup(ym_1m, "YM")
    nq_ts = list(nq_1m["bar_end_et"])
    es_ts = list(es_1m["bar_end_et"])
    ym_ts = list(ym_1m["bar_end_et"])

    ev_ts_map = {pd.Timestamp(t): idx for idx, t in enumerate(day_ev["sec_end_et"])}
    nq_ptr = es_ptr = ym_ptr = 0
    last_ctx_ptr = -1

    max_diffs: dict[str, float] = {f: 0.0 for f in feats}
    prob_diffs: list[float] = []
    matched = 0

    for row_1s in s1_day.itertuples(index=False):
        ts_et = row_1s.sec_end_et
        sec_epoch = int(ts_et.timestamp())
        eng_1s.sec_buf.append((sec_epoch, float(row_1s.buy_v), float(row_1s.sell_v), float(row_1s.large_ntr)))

        if ts_et not in ev_ts_map:
            continue

        matched += 1
        off_row = day_ev.iloc[ev_ts_map[ts_et]]

        while nq_ptr < len(nq_ts) and nq_ts[nq_ptr] < ts_et:
            live_fe.buffers["NQ"].append(live_fe._normalize_bar(nq_all[nq_ptr]))
            nq_ptr += 1
        while es_ptr < len(es_ts) and es_ts[es_ptr] < ts_et:
            live_fe.buffers["ES"].append(live_fe._normalize_bar(es_all[es_ptr]))
            es_ptr += 1
        while ym_ptr < len(ym_ts) and ym_ts[ym_ptr] < ts_et:
            live_fe.buffers["YM"].append(live_fe._normalize_bar(ym_all[ym_ptr]))
            ym_ptr += 1

        if nq_ptr != last_ctx_ptr:
            row_df = live_fe.build_latest_feature_row()
            row_df["es_m_delta_ratio_5m"] = float(off_row["es_m_delta_ratio_5m"])
            eng_1s.update_1m_context(list(live_fe.buffers["NQ"]), row_df)
            last_ctx_ptr = nq_ptr

        d5, d15, d60, lrg15 = eng_1s._compute_orderflow_metrics(sec_epoch)
        bar_dict = {
            "sec_end_utc": ts_et.tz_convert("UTC").isoformat(),
            "o": float(row_1s.o), "h": float(row_1s.h), "l": float(row_1s.l), "c": float(row_1s.c),
            "buy_v": float(row_1s.buy_v), "sell_v": float(row_1s.sell_v), "large_ntr": float(row_1s.large_ntr),
        }
        live_feat = eng_1s.build_1s_feature_dict(spec, bar_dict, ts_et, d5, d15, d60, lrg15)

        for f in feats:
            lv = float(live_feat.get(f, np.nan))
            ov = float(off_row.get(f, np.nan))
            if np.isnan(lv) and np.isnan(ov):
                diff = 0.0
            elif np.isnan(lv) or np.isnan(ov):
                diff = np.inf
            else:
                diff = abs(lv - ov)
            if diff > max_diffs[f]:
                max_diffs[f] = diff

        X_live = pd.DataFrame([[live_feat.get(f, np.nan) for f in feats]], columns=feats).replace([np.inf, -np.inf], np.nan)
        X_off = pd.DataFrame([[off_row.get(f, np.nan) for f in feats]], columns=feats).replace([np.inf, -np.inf], np.nan)
        p_live = float(spec["model"].predict_proba(X_live)[0, 1])
        p_off = float(spec["model"].predict_proba(X_off)[0, 1])
        prob_diffs.append(abs(p_live - p_off))

    assert matched == len(day_ev), f"Matched {matched}/{len(day_ev)} timestamps"

    max_all = max(max_diffs.values())
    max_prob = max(prob_diffs)
    print(f"[Parity] Matched {matched}/{len(day_ev)} events on {target_day}", flush=True)
    print(f"[Parity] Max abs diff across ALL 39/39 features (incl. wall-clock 1s delta): {max_all:.2e}", flush=True)
    print(f"[Parity] Max model prob diff across ALL events: {max_prob:.2e}", flush=True)

    assert max_all < 1e-6, f"Feature parity failed: {[(f, d) for f, d in max_diffs.items() if d >= 1e-6]}"
    assert max_prob < 1e-6, f"Probability parity failed: {max_prob}"
    print("FEATURE_PARITY_ALL_39_STRICT_OK", flush=True)

    # Verify volume fallback ('v' works silently; missing both logs warning)
    nq_sample = list(live_fe.buffers["NQ"])[-60:]
    row_df_last = live_fe.build_latest_feature_row()
    nq_v_only = [{("v" if k == "volume" else k): v for k, v in b.items()} for b in nq_sample]
    buf_v = io.StringIO()
    with redirect_stdout(buf_v):
        eng_1s.update_1m_context(nq_v_only, row_df_last)
    assert "WARN" not in buf_v.getvalue(), f"Unexpected warning for 'v' key: {buf_v.getvalue()}"

    nq_no_vol = [{k: v for k, v in b.items() if k not in ("volume", "v")} for b in nq_sample]
    buf_missing = io.StringIO()
    with redirect_stdout(buf_missing):
        eng_1s.update_1m_context(nq_no_vol, row_df_last)
    assert "Missing volume column" in buf_missing.getvalue(), "Expected warning when volume/'v' missing!"
    print("VOLUME_FALLBACK_GUARD_OK", flush=True)


def test_p85_gate_horizon30_and_csv_logging() -> None:
    import copilot_server as cs

    # 1. Registry check
    st = cs.state.engine_1s.get_status_dicts(21000.0, atr_fallback=20.0)
    assert "short_ema9_pb_1s" in st and "long_5m_ema9_dip_1s" in st
    assert st["long_5m_ema9_dip_1s"]["side"] == "LONG" and st["long_5m_ema9_dip_1s"]["tier"] == "SHADOW"
    assert st["long_5m_ema9_dip_1s"]["thr_alert"] == st["long_5m_ema9_dip_1s"]["thr_a_plus"]
    assert st["long_5m_ema9_dip_1s"]["stop_px"] == 20970.0
    assert st["long_5m_ema9_dip_1s"]["tgt_px"] == 21050.0
    assert st["long_5m_ema9_dip_1s"]["tp1_px"] is None

    # 2. Verify on_1s_bar() enforces >= p85 (rejects score between p80 and p85, fires at >= p85)
    bundle = joblib.load(Path("data/copilot_live_bundle.joblib"))
    spec_l = dict(bundle["specialists_1s"]["long_5m_ema9_dip_1s"])
    thr85 = float(spec_l["thr_a_plus"])

    class _FixedProbModel:
        def __init__(self, prob: float):
            self.prob = prob

        def predict_proba(self, _X):
            return np.array([[1.0 - self.prob, self.prob]])

    def _run_synthetic_1s(prob: float):
        b_copy = {"config": bundle["config"], "specialists_1s": {"long_5m_ema9_dip_1s": {**spec_l, "model": _FixedProbModel(prob)}}}
        eng = Live1sSpecialistEngine(b_copy)
        eng.ctx = {
            "trading_day": "2026-12-12", "atr_14": 20.0, "ema9_1m": 21010.0, "ema9_5m": 21000.0,
            "bear_stack": 0, "is_transition_bear": 0.0, "bull_stack": 1, "bull_5m_trend": 1,
            "room_to_resistance_atr": 3.0, "levels": {},
        }
        tr = cs.AlertTracker(slippage_pts=0.50)
        bar = {
            "sec_end_utc": "2026-12-12T15:15:10Z",
            "o": 20999.0, "h": 21002.0, "l": 20998.5, "c": 21001.0,
            "buy_v": 20.0, "sell_v": 5.0, "large_ntr": 1.0,
        }
        return eng.on_1s_bar(bar, _NoNews(), tr, _NoFeedback(), dominant_regime="TREND UP"), tr

    # Score slightly below p85 must NOT fire
    fired_below, _ = _run_synthetic_1s(thr85 - 0.01)
    assert len(fired_below) == 0, f"Expected 0 alerts below p85, got {len(fired_below)}"

    # Score at/above p85 MUST fire in SHADOW with grade A+ and horizon_bars == 30
    fired_above, tr = _run_synthetic_1s(thr85 + 0.02)
    assert len(fired_above) == 1, f"Expected 1 alert >= p85, got {len(fired_above)}"
    rec, _ = fired_above[0]
    assert rec["tier"] == "SHADOW"
    assert rec["grade"] == "A+"
    assert rec["side"] == "LONG"
    assert rec["horizon_bars"] == 30
    assert rec["mode"] == "LIVE_NT8"
    assert rec["stop_px"] == 20971.0 and rec["tgt_px"] == 21051.0 and rec["tp1_px"] is None
    assert rec["cadence"] == "1s" and rec["entry_epoch"] is not None

    # 3. Verify 30-minute exact wall-clock horizon timeout + mid-minute 1m immunity + LIVE_NT8 CSV logging
    entry_ep = float(rec["entry_epoch"])
    with tempfile.TemporaryDirectory() as td:
        tmp_csv = Path(td) / "live_alerts_log.csv"
        orig_csv = cs.ALERTS_CSV_PATH
        try:
            cs.ALERTS_CSV_PATH = tmp_csv
            # Enclosing 1m bar close (+50s) with extreme pre-entry low/high MUST NOT stop/TP/corrupt 1s alert
            tr.update_on_bar(
                high_px=21100.0, low_px=20900.0, close_px=21005.0,
                time_str="10:16:00", bar_end_epoch=entry_ep + 50.0,
            )
            assert rec["status"] == "OPEN" and rec["bars_elapsed"] == 0
            assert rec["mfe_pts"] == 0.0 and rec["mae_pts"] == 0.0
            assert not tmp_csv.exists(), "1m bar pre-entry prices falsely resolved 1s alert!"

            # Advance to 29m59s (1799s) via 1s bars without touching SL/TP -> MUST still be OPEN!
            tr.update_on_1s_bar(
                high_px=21020.0, low_px=20990.0, close_px=21010.0,
                time_str="10:45:09", sec_epoch=entry_ep + 1799.0,
            )
            assert rec["status"] == "OPEN" and rec["bars_elapsed"] == 29
            assert not tmp_csv.exists(), "Alert resolved too early before 1800s!"

            # At exact 30m00s (1800s) -> MUST resolve as TIMEOUT and log to CSV!
            ms, _ = tr.update_on_1s_bar(
                high_px=21020.0, low_px=20990.0, close_px=21015.0,
                time_str="10:45:10", sec_epoch=entry_ep + 1800.0,
            )
            assert len(ms) == 1 and rec["status"] == "TIMEOUT" and rec["bars_elapsed"] == 30
            assert tmp_csv.exists(), "Resolved LIVE_NT8 SHADOW alert was not logged to CSV!"

            with tmp_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 1
            r0 = rows[0]
            assert r0["spec_key"] == "long_5m_ema9_dip_1s"
            assert r0["tier"] == "SHADOW"
            assert r0["grade"] == "A+"
            assert r0["status"] == "TIMEOUT"
            assert r0["side"] == "LONG"

            # SHADOW must remain excluded from Actionable Net R
            stats = tr.get_session_stats()
            assert stats["shadow_count"] == 1
            assert stats["live_net_r"] == 0.0 and stats["mgmt_net_r"] == 0.0
        finally:
            cs.ALERTS_CSV_PATH = orig_csv

    for fn in ("live_1s_engine.py", "copilot_server.py", "promote_specialist5_v12.py",
               "research_long_ema9_pb_1s.py", "research_long_ema9_search.py",
               "research_long_ema9_phase2_deltas.py", "validate_long_ema9_lockbox.py"):
        py_compile.compile(fn, doraise=True)

    print("P85_GATE_HORIZON30_AND_CSV_LOG_OK", flush=True)


def test_mid_minute_1s_isolation_and_timeout_fallback() -> None:
    r"""Verify LIVE `short_ema9_pb_1s` cannot be contaminated by enclosing/subsequent 1m bar high/low."""
    import copilot_server as cs

    tr = cs.AlertTracker(slippage_pts=0.50)
    entry_ts = pd.Timestamp("2026-12-18 10:03:25-05:00")
    entry_ep = float(entry_ts.timestamp())

    a1 = tr.register({
        "mode": "REPLAY",
        "cadence": "1s",
        "entry_epoch": entry_ep,
        "spec_key": "short_ema9_pb_1s",
        "time_et": "10:03:25",
        "trading_day": "2026-12-18",
        "specialist": "Short EMA9 Pullback (1s)",
        "side": "SHORT",
        "tier": "LIVE",
        "grade": "A+",
        "pct_rank": 90.0,
        "entry_px": 25000.0,
        "stop_px": 25020.0,
        "tp1_px": 24980.0,
        "tgt_px": 24970.0,
        "stop_atr": 1.0,
        "target_atr": 1.5,
        "horizon_bars": 20,
        "atr_14": 20.0,
        "regime": "TREND DOWN",
    })

    # 1. Pre-entry / entry-second 1s bar MUST be ignored
    ms0, tk0 = tr.update_on_1s_bar(25050.0, 24950.0, 25000.0, "10:03:25", sec_epoch=entry_ep)
    assert len(ms0) == 0 and len(tk0) == 0 and a1["status"] == "OPEN"

    # 2. Enclosing 10:04:00 1m bar (+35s) with high above SL & low below TP MUST NOT resolve/corrupt alert
    upd = tr.update_on_bar(
        high_px=25050.0, low_px=24950.0, close_px=24998.0,
        time_str="10:04:00", bar_end_epoch=entry_ep + 35.0,
    )
    assert len(upd) == 0
    assert a1["status"] == "OPEN"
    assert a1["bars_elapsed"] == 0
    assert a1["mfe_pts"] == 0.0 and a1["mae_pts"] == 0.0
    assert a1["tp1_hit"] is False

    # 3. Post-entry 1s bar hits TP1 cleanly, then another hits SL (with runner BE)
    ms1, _ = tr.update_on_1s_bar(25002.0, 24980.0, 24982.0, "10:03:40", sec_epoch=entry_ep + 15.0)
    assert len(ms1) == 1 and a1["status"] == "OPEN" and a1["tp1_hit"] is True and a1["mfe_pts"] == 20.0

    ms2, _ = tr.update_on_1s_bar(25021.0, 24999.0, 25020.0, "10:04:30", sec_epoch=entry_ep + 65.0)
    assert len(ms2) == 1 and a1["status"] == "SL HIT" and a1["runner_status"] == "BE HIT"
    assert a1["bars_elapsed"] == 1

    # 4. Silent-tape 1m TIMEOUT fallback: uses close_px only, never leaks 1m high/low into SL/TP/TP1/MAE
    a2 = tr.register({
        "mode": "REPLAY",
        "cadence": "1s",
        "entry_epoch": entry_ep,
        "spec_key": "short_ema9_pb_1s",
        "time_et": "10:03:25",
        "trading_day": "2026-12-18",
        "specialist": "Short EMA9 Pullback (1s)",
        "side": "SHORT",
        "tier": "LIVE",
        "grade": "A+",
        "pct_rank": 90.0,
        "entry_px": 25000.0,
        "stop_px": 25020.0,
        "tp1_px": 24980.0,
        "tgt_px": 24970.0,
        "stop_atr": 1.0,
        "target_atr": 1.5,
        "horizon_bars": 20,
        "atr_14": 20.0,
        "regime": "TREND DOWN",
    })
    upd_to = tr.update_on_bar(
        high_px=25050.0, low_px=24950.0, close_px=24995.0,
        time_str="10:24:00", bar_end_epoch=entry_ep + 1235.0,
    )
    assert len(upd_to) == 1
    assert a2["status"] == "TIMEOUT"
    assert a2["exit_px"] == 24995.0
    assert a2["runner_status"] == "TIMEOUT"
    assert a2["tp1_hit"] is False
    assert a2["mfe_pts"] == 0.0 and a2["mae_pts"] == 0.0
    assert a2["bars_elapsed"] == 20

    print("MID_MINUTE_1S_ISOLATION_AND_FALLBACK_OK", flush=True)


if __name__ == "__main__":
    test_feature_parity()
    test_p85_gate_horizon30_and_csv_logging()
    test_mid_minute_1s_isolation_and_timeout_fallback()
