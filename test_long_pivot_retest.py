r"""
Verification Suite for Specialist #6 (`long_pivot_retest_60m`, Bundle v1.3, SHADOW)
===================================================================================

Covers:
  1. Bundle v1.3 integrity & zero regression against v1.2 backup on all 5 prior specialists.
  2. Offline-vs-Live 1-day feature, trigger, and Ridge score parity (`max abs diff < 1e-6`).
  3. Trailing `2m EMA 9` `AlertTracker` mechanics (min 3 bars, 1m close exit, conservative SL
     priority, real-time 1s SL resolution without premature intrabar trail exit, 60m timeout,
     MFE/MAE tracking with `tgt_px=None`, and SHADOW isolation from Actionable stats).
  4. `score_row()` payload schema & `analytics_engine.compute_analytics()` handling of `TRAIL EXIT`.

Usage:
  python test_long_pivot_retest.py
"""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import warnings

import joblib
import numpy as np
import pandas as pd

import analytics_engine
import copilot_server
from intraday_levels import add_intraday_level_columns
from live_feature_engine import BURST_BASE_COLS, LiveFeatureEngine, MICRO_BASE_COLS
from optimize_mean_reversion import add_mr_features_and_triggers
from pivot_retest_features import (
    PIVOT_RETEST_COOLDOWN_BARS,
    PIVOT_RETEST_FEATURES_52,
    add_pivot_retest_features_and_triggers,
)
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features
from validate_fresh_breaks import add_fresh_break_triggers

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path("data")
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
BACKUP_V12_PATH = DATA_DIR / "copilot_live_bundle_v1.2_backup.joblib"


def test_1_bundle_integrity() -> None:
    b13 = joblib.load(BUNDLE_PATH)
    assert b13["version"] in ("v1.3", "v1.4"), f"Expected v1.3/v1.4, got {b13['version']}"

    expected_1m = {"short_fb_stop1.0", "long_mr_stop1.5", "short_mr_stop1.5", "long_pivot_retest_60m"}
    expected_1s = {"short_ema9_pb_1s", "long_5m_ema9_dip_1s"}
    assert expected_1m.issubset(b13["specialists"].keys()), f"Missing 1m specs: {b13['specialists'].keys()}"
    assert expected_1s.issubset(b13["specialists_1s"].keys()), f"Missing 1s specs: {b13['specialists_1s'].keys()}"

    sp = b13["specialists"]["long_pivot_retest_60m"]
    assert sp["tier"] == "SHADOW"
    assert sp["side"] == "LONG"
    assert sp["task"] == "reg"
    assert sp["enforce_a_plus_only"] is True
    assert abs(sp["thr_alert"] - sp["thr_a_plus"]) < 1e-12
    assert sp["exit_mode"] == "trail_ema9_2m"
    assert sp["trail_col"] == "ema9_2m"
    assert sp["min_bars_before_trail"] == 3
    assert sp["horizon_bars"] == 60
    assert sp["stop_atr"] == 1.5
    assert sp["features"] == list(PIVOT_RETEST_FEATURES_52)
    assert len(sp["features"]) == 52

    if BACKUP_V12_PATH.exists():
        b12 = joblib.load(BACKUP_V12_PATH)
        for grp in ("specialists", "specialists_1s"):
            for k, old_sp in b12[grp].items():
                new_sp = b13[grp][k]
                assert new_sp["features"] == old_sp["features"], f"Features drifted for {k}"
                assert abs(new_sp["thr_alert"] - old_sp["thr_alert"]) < 1e-12, f"thr_alert drifted for {k}"
                assert abs(new_sp["thr_a_plus"] - old_sp["thr_a_plus"]) < 1e-12, f"thr_a_plus drifted for {k}"
                assert new_sp["stop_atr"] == old_sp["stop_atr"], f"stop_atr drifted for {k}"
                assert new_sp["target_atr"] == old_sp["target_atr"], f"target_atr drifted for {k}"
                assert new_sp.get("horizon_bars") == old_sp.get("horizon_bars"), f"horizon_bars drifted for {k}"

    print("[PASS 1/4] Bundle v1.3 integrity & zero regression on all 5 prior specialists.")


def test_2_offline_vs_live_feature_parity() -> None:
    bundle = joblib.load(BUNDLE_PATH)
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df = add_fresh_break_triggers(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)
    df = add_pivot_retest_features_and_triggers(df, cooldown_bars=PIVOT_RETEST_COOLDOWN_BARS)

    reg_cfg = bundle["regime"]
    reg_probs = reg_cfg["model"].predict_proba(
        df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    )
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    # Pick a recent Lockbox day bar where long_pivot_retest fired (and has >= 2880 prior bars)
    in_sess = (df["mod"] >= 6 * 60) & (df["mod"] <= 15 * 60 + 45)
    cand_idxs = np.flatnonzero((in_sess & df["long_pivot_retest"].astype(bool)).to_numpy())
    cand_idxs = cand_idxs[cand_idxs >= 2900]
    assert len(cand_idxs) > 0, "No pivot-retest trigger found after warmup"
    target_idx = int(cand_idxs[-1])
    target_ts = pd.Timestamp(df.loc[target_idx, "bar_end_et"])

    # Load raw 1m Parquet files & feed exact 2,880-bar warmup window into LiveFeatureEngine
    win_start = pd.Timestamp(df.loc[target_idx - 2879, "bar_end_et"])
    live_eng = LiveFeatureEngine()

    # Build raw symbol slices from offline df + ES/YM 1m parquets for exact micro/burst parity
    # Note: offline `df` already has aligned nq/es/ym OHLCV + micro + burst columns.
    # To test `LiveFeatureEngine` faithfully with raw symbol streams, reconstruct NQ/ES/YM bars
    # from the 1m feature parquets (OHLCV) joined with the micro/burst columns from `df`.
    nq_raw = pd.read_parquet(DATA_DIR / "NQ_1min_features.parquet")
    es_raw = pd.read_parquet(DATA_DIR / "ES_1min_features.parquet")
    ym_raw = pd.read_parquet(DATA_DIR / "YM_1min_features.parquet")

    df_idx = df.set_index("bar_end_et")

    def _to_nt8_bars(raw_sym: pd.DataFrame, sym: str, m_pfx: str, b_pfx: str) -> list[dict]:
        sub = raw_sym[(raw_sym["bar_end_et"] >= win_start) & (raw_sym["bar_end_et"] <= target_ts)].copy()
        bars = []
        for row in sub.itertuples(index=False):
            ts = pd.Timestamp(row.bar_end_et)
            b = {
                "symbol": sym,
                "bar_end_utc": ts.tz_convert("UTC").isoformat(),
                "o": float(row.open),
                "h": float(row.high),
                "l": float(row.low),
                "c": float(row.close),
                "v": float(row.volume),
            }
            if ts in df_idx.index:
                drow = df_idx.loc[ts]
                if isinstance(drow, pd.DataFrame):
                    drow = drow.iloc[-1]
                for c in MICRO_BASE_COLS:
                    val = drow.get(f"{m_pfx}{c}", np.nan)
                    b[c] = None if pd.isna(val) else float(val)
                for c in BURST_BASE_COLS:
                    val = drow.get(f"{b_pfx}{c}", np.nan)
                    b[c] = None if pd.isna(val) else float(val)
            bars.append(b)
        return bars

    for sym, raw_sym, mp, bp in [
        ("NQ", nq_raw, "nq_m_", "nq_b_"),
        ("ES", es_raw, "es_m_", "es_b_"),
        ("YM", ym_raw, "ym_m_", "ym_b_"),
    ]:
        live_eng.ingest_warmup(_to_nt8_bars(raw_sym, sym, mp, bp))

    live_row_df = live_eng.build_latest_feature_row()
    assert live_row_df is not None, "LiveFeatureEngine returned None"

    # Inject Regime v2 probabilities identically to `score_row()`
    live_reg_probs = reg_cfg["model"].predict_proba(
        live_row_df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    )[0]
    live_row_df["prob_chop"] = float(live_reg_probs[0])
    live_row_df["prob_trend_up"] = float(live_reg_probs[1])
    live_row_df["prob_trend_down"] = float(live_reg_probs[2])

    off_row = df.loc[target_idx]
    live_row = live_row_df.iloc[0]

    assert bool(live_row["long_pivot_retest"]) == bool(off_row["long_pivot_retest"]), (
        f"Trigger mismatch at {target_ts}: live={live_row['long_pivot_retest']} vs off={off_row['long_pivot_retest']}"
    )

    max_diff = 0.0
    worst_feat = ""
    for feat in PIVOT_RETEST_FEATURES_52:
        v_off = float(off_row[feat]) if pd.notna(off_row[feat]) else np.nan
        v_live = float(live_row[feat]) if pd.notna(live_row[feat]) else np.nan
        if np.isnan(v_off) and np.isnan(v_live):
            continue
        assert np.isfinite(v_off) and np.isfinite(v_live), f"NaN mismatch on {feat}: off={v_off}, live={v_live}"
        diff = abs(v_off - v_live)
        if diff > max_diff:
            max_diff = diff
            worst_feat = feat

    assert max_diff < 1e-6, f"Feature parity failed: worst={worst_feat} diff={max_diff:.3e}"

    sp = bundle["specialists"]["long_pivot_retest_60m"]
    off_score = float(sp["model"].predict(df.loc[[target_idx], sp["features"]].replace([np.inf, -np.inf], np.nan))[0])
    live_score = float(sp["model"].predict(live_row_df[sp["features"]].replace([np.inf, -np.inf], np.nan))[0])
    score_diff = abs(off_score - live_score)
    assert score_diff < 1e-6, f"Score parity failed: off={off_score}, live={live_score}, diff={score_diff:.3e}"

    print(
        f"[PASS 2/4] Offline-vs-Live parity at {target_ts}: trigger=True, "
        f"max_feat_diff={max_diff:.2e} ({worst_feat}), score_diff={score_diff:.2e}."
    )


def test_3_trailing_ema_alert_tracker() -> None:
    tracker = copilot_server.AlertTracker(slippage_pts=0.50)

    def _make_trail_alert() -> dict:
        return {
            "mode": "REPLAY",
            "spec_key": "long_pivot_retest_60m",
            "time_et": "10:15:00",
            "trading_day": "2026-12-18",
            "specialist": "Long Pivot Retest (60m)",
            "side": "LONG",
            "tier": "SHADOW",
            "grade": "A+",
            "pct_rank": 92.0,
            "entry_px": 25000.0,
            "stop_px": 24970.0,
            "tgt_px": None,
            "exit_mode": "trail_ema9_2m",
            "trail_col": "ema9_2m",
            "min_bars_before_trail": 3,
            "trail_px": 24998.0,
            "stop_atr": 1.5,
            "target_atr": 0.0,
            "horizon_bars": 60,
            "atr_14": 20.0,
            "regime": "TREND UP",
        }

    # Case A: min_bars_before_trail=3 guard, 1s intrabar safety, then TRAIL EXIT on bar 4
    a1 = tracker.register(_make_trail_alert())
    # Bar 1: closes below ema9_2m, but bars_elapsed=1 < 3 -> stays OPEN
    tracker.update_on_bar(25010.0, 24990.0, 24995.0, "10:16:00", trail_levels={"ema9_2m": 25000.0})
    assert a1["status"] == "OPEN" and a1["bars_elapsed"] == 1
    # Bar 2: closes below ema9_2m, bars_elapsed=2 < 3 -> stays OPEN
    tracker.update_on_bar(25020.0, 24992.0, 24998.0, "10:17:00", trail_levels={"ema9_2m": 25002.0})
    assert a1["status"] == "OPEN" and a1["bars_elapsed"] == 2
    # Intrabar 1s print: below ema9_2m (but above SL) -> MUST stay OPEN (no intrabar trail exit), MFE/MAE tracked
    ms, tk = tracker.update_on_1s_bar(25040.0, 24985.0, 24990.0, "10:17:30")
    assert len(ms) == 0 and len(tk) == 1
    assert a1["status"] == "OPEN"
    assert a1["mfe_pts"] == 40.0 and a1["mae_pts"] == 15.0
    # Bar 3: closes ABOVE ema9_2m (25075 > 25060) -> stays OPEN, updates live trail_px
    tracker.update_on_bar(25080.0, 25040.0, 25075.0, "10:18:00", trail_levels={"ema9_2m": 25060.22})
    assert a1["status"] == "OPEN" and a1["trail_px"] == 25060.25 and a1["mfe_pts"] == 80.0
    # Bar 4: closes BELOW ema9_2m (25060 < 25065) -> resolves as TRAIL EXIT!
    tracker.update_on_bar(25078.0, 25055.0, 25060.0, "10:19:00", trail_levels={"ema9_2m": 25065.0})
    assert a1["status"] == "TRAIL EXIT", f"Expected TRAIL EXIT, got {a1['status']}"
    assert a1["exit_px"] == 25060.0
    assert a1["net_pts"] == 59.5
    assert abs(a1["net_r"] - round((60.0 / 30.0) - (0.50 / 30.0), 3)) < 1e-9

    # Case B: Conservative SL priority on same bar (low <= stop_px AND close < ema9_2m)
    a2 = tracker.register(_make_trail_alert())
    tracker.update_on_bar(25010.0, 24995.0, 25005.0, "10:20:00", trail_levels={"ema9_2m": 25000.0})
    tracker.update_on_bar(25010.0, 24995.0, 25005.0, "10:21:00", trail_levels={"ema9_2m": 25000.0})
    tracker.update_on_bar(25005.0, 24968.0, 24980.0, "10:22:00", trail_levels={"ema9_2m": 24995.0})
    assert a2["status"] == "SL HIT", f"Expected conservative SL HIT, got {a2['status']}"
    assert a2["exit_px"] == 24970.0
    assert a2["net_pts"] == -30.5

    # Case C: Real-time 1s intrabar SL resolution
    a3 = tracker.register(_make_trail_alert())
    ms3, _ = tracker.update_on_1s_bar(24998.0, 24969.5, 24970.0, "10:23:12")
    assert len(ms3) == 1 and a3["status"] == "SL HIT"

    # Case D: 60m horizon TIMEOUT if price holds above ema9_2m
    a4 = tracker.register(_make_trail_alert())
    for k in range(60):
        tracker.update_on_bar(25050.0, 25010.0, 25045.0, f"11:{k:02d}:00", trail_levels={"ema9_2m": 25020.0})
    assert a4["status"] == "TIMEOUT" and a4["bars_elapsed"] == 60
    assert a4["net_pts"] == 44.5

    # Case E: SHADOW tier excluded from Actionable session stats
    st = tracker.get_session_stats()
    assert st["live_net_r"] == 0.0 and st["live_net_pts"] == 0.0
    assert st["shadow_count"] == 4

    print("[PASS 3/4] Trailing 2m EMA9 AlertTracker mechanics (1m, 1s, SL priority, timeout, SHADOW isolation).")


def test_4_score_row_and_analytics_integration() -> None:
    # Verify analytics_engine handles TRAIL EXIT & long_pivot_retest_60m benchmark cleanly
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "live_alerts_log.csv"
        fb_p = Path(td) / "feedback_episodes.jsonl"
        cols = [
            "trading_day", "time_et", "spec_key", "specialist", "side", "tier",
            "grade", "pct_rank", "entry_px", "stop_px", "tgt_px", "status",
            "exit_px", "exit_time_et", "net_r", "net_pts", "mfe_pts", "mae_pts",
            "atr_14", "regime", "sizing_label", "sizing_qty", "actual_risk_usd",
        ]
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerow({
                "trading_day": "2026-12-18", "time_et": "10:15:00",
                "spec_key": "long_pivot_retest_60m", "specialist": "Long Pivot Retest (60m)",
                "side": "LONG", "tier": "SHADOW", "grade": "A+", "pct_rank": 91.5,
                "entry_px": 25000.0, "stop_px": 24970.0, "tgt_px": "", "status": "TRAIL EXIT",
                "exit_px": 25060.0, "exit_time_et": "10:35:00", "net_r": 1.983, "net_pts": 59.5,
                "mfe_pts": 70.0, "mae_pts": 5.0, "atr_14": 20.0, "regime": "TREND UP",
                "sizing_label": "8 MNQ ($488)", "sizing_qty": 8, "actual_risk_usd": 488.0,
            })
            w.writerow({
                "trading_day": "2026-12-18", "time_et": "11:10:00",
                "spec_key": "long_pivot_retest_60m", "specialist": "Long Pivot Retest (60m)",
                "side": "LONG", "tier": "SHADOW", "grade": "A+", "pct_rank": 88.0,
                "entry_px": 25100.0, "stop_px": 25070.0, "tgt_px": "", "status": "SL HIT",
                "exit_px": 25070.0, "exit_time_et": "11:18:00", "net_r": -1.017, "net_pts": -30.5,
                "mfe_pts": 4.0, "mae_pts": 30.0, "atr_14": 20.0, "regime": "TREND UP",
                "sizing_label": "8 MNQ ($488)", "sizing_qty": 8, "actual_risk_usd": 488.0,
            })

        res = analytics_engine.compute_analytics(csv_p, fb_p, bundle=copilot_server.state.bundle)
        sp_map = {s["spec_key"]: s for s in res["specialists"]}
        assert "long_pivot_retest_60m" in sp_map
        lpr = sp_map["long_pivot_retest_60m"]
        assert lpr["n"] == 2
        assert lpr["tp"] + lpr["sl"] + lpr["to_eod"] == 2
        assert lpr["status"] == "COLLECTING (2/30)"
        assert abs(lpr["net_pts"] - 29.0) < 1e-6
        assert res["rollups"]["shadow"]["n"] == 2
        assert res["rollups"]["actionable"]["n"] == 0

    # Verify score_row() returns long_pivot_retest_60m cleanly without touching live state
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df = add_fresh_break_triggers(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)
    df = add_pivot_retest_features_and_triggers(df)
    sample_row = df.iloc[[-100]].copy()

    orig_tracker = copilot_server.state.tracker
    try:
        copilot_server.state.tracker = copilot_server.AlertTracker(slippage_pts=0.50)
        payload = copilot_server.score_row(sample_row, mode="REPLAY")
        sp_res = payload["specialists"]["long_pivot_retest_60m"]
        assert sp_res["tier"] == "SHADOW"
        assert sp_res["exit_mode"] == "trail_ema9_2m"
        assert sp_res["tgt_px"] is None
        assert sp_res["trail_px"] is not None
        assert sp_res["sizing_label"] != ""
    finally:
        copilot_server.state.tracker = orig_tracker

    print("[PASS 4/4] score_row() & analytics_engine.py TRAIL EXIT integration verified.")


def main() -> None:
    test_1_bundle_integrity()
    test_2_offline_vs_live_feature_parity()
    test_3_trailing_ema_alert_tracker()
    test_4_score_row_and_analytics_integration()
    print("\nALL 4/4 SPECIALIST #6 (`long_pivot_retest_60m`) TESTS PASSED!")


if __name__ == "__main__":
    main()
