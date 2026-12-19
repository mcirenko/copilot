r"""
Verification Suite for SHADOW Challenger `short_mr_v2_2sig` (Bundle v1.4)
=========================================================================

Covers:
  1. Bundle v1.4 integrity & zero drift vs. v1.3 backup on all 6 prior specialists.
  2. Offline-vs-Live 1-day feature, trigger, and VWAP-Z score parity (`< 1e-6`).
  3. `score_row()` rule scoring, `prob_trend_up < 0.65` hard veto (must NOT waste
     cooldown!), strict 10-bar same-day cooldown, new-day cooldown reset, and
     `1.5 / 2.5 ATR` (`horizon_bars = 30`, `SHADOW`, `A+`) alert geometry.
  4. `FeedbackStore.find_veto_match()` uniform-weight cosine matching on the
     preprocessing-only pipeline + `specialist_registry` / `weekly_audit`
     Champion-vs-Challenger pairing (`short_mr_stop1.5` vs `short_mr_v2_2sig`).

Usage:
  python test_short_mr_v2.py
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import warnings

import joblib
import numpy as np
import pandas as pd

import copilot_server
from feedback_store import FeedbackStore
from intraday_levels import add_intraday_level_columns
from live_feature_engine import BURST_BASE_COLS, LiveFeatureEngine, MICRO_BASE_COLS
from optimize_mean_reversion import add_mr_features_and_triggers
from pivot_retest_features import add_pivot_retest_features_and_triggers
from short_mr_v2_features import (
    SHORT_MR_V2_COOLDOWN_BARS,
    SHORT_MR_V2_FEATURES_24,
    SHORT_MR_V2_MAX_P_TREND_UP,
    add_short_mr_v2_trigger,
)
import specialist_registry as sr
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features
from validate_fresh_breaks import add_fresh_break_triggers
import weekly_audit as wa

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path("data")
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
BACKUP_V13_PATH = DATA_DIR / "copilot_live_bundle_v1.3_backup.joblib"


def test_1_bundle_integrity_and_no_drift() -> None:
    b14 = joblib.load(BUNDLE_PATH)
    assert b14["version"] == "v1.4", f"Expected v1.4, got {b14['version']}"

    expected_1m = {
        "short_fb_stop1.0", "long_mr_stop1.5", "short_mr_stop1.5",
        "long_pivot_retest_60m", "short_mr_v2_2sig",
    }
    expected_1s = {"short_ema9_pb_1s", "long_5m_ema9_dip_1s"}
    assert expected_1m.issubset(b14["specialists"].keys())
    assert expected_1s.issubset(b14["specialists_1s"].keys())

    sp = b14["specialists"]["short_mr_v2_2sig"]
    assert sp["tier"] == "SHADOW"
    assert sp["side"] == "SHORT"
    assert sp["parent_key"] == "short_mr_stop1.5"
    assert sp["task"] == "rule"
    assert sp["score_feature"] == "vwap_z"
    assert sp["enforce_a_plus_only"] is True
    assert sp["thr_alert"] == 2.0 and sp["thr_a_plus"] == 2.0
    assert sp["max_prob_trend_up"] == 0.65
    assert sp["stop_atr"] == 1.5 and sp["target_atr"] == 2.5
    assert sp["horizon_bars"] == 30 and sp["cooldown_bars"] == 10
    assert sp["features"] == list(SHORT_MR_V2_FEATURES_24)
    # Confirm preprocessing-only pipeline has NO clf/reg estimator weights
    assert "clf" not in sp["model"].named_steps and "reg" not in sp["model"].named_steps

    if BACKUP_V13_PATH.exists():
        b13 = joblib.load(BACKUP_V13_PATH)
        for grp in ("specialists", "specialists_1s"):
            for k, old_sp in b13[grp].items():
                new_sp = b14[grp][k]
                assert new_sp["features"] == old_sp["features"], f"Features drifted for {k}"
                assert abs(new_sp["thr_alert"] - old_sp["thr_alert"]) < 1e-12
                assert abs(new_sp["thr_a_plus"] - old_sp["thr_a_plus"]) < 1e-12
                assert new_sp["stop_atr"] == old_sp["stop_atr"]
                assert new_sp["target_atr"] == old_sp["target_atr"]
                assert new_sp.get("horizon_bars") == old_sp.get("horizon_bars")

    print("[PASS 1/4] Bundle v1.4 integrity & zero drift across all 6 prior specialists.")


def test_2_offline_vs_live_feature_parity() -> None:
    bundle = joblib.load(BUNDLE_PATH)
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df = add_fresh_break_triggers(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)
    df = add_pivot_retest_features_and_triggers(df)
    df = add_short_mr_v2_trigger(df)

    reg_cfg = bundle["regime"]
    reg_probs = reg_cfg["model"].predict_proba(
        df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    )
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    in_sess = (df["mod"] >= 6 * 60) & (df["mod"] <= 15 * 60 + 45)
    cand_idxs = np.flatnonzero(
        (in_sess & df["short_mr_v2_raw"].astype(bool) & (df["prob_trend_up"] < SHORT_MR_V2_MAX_P_TREND_UP)).to_numpy()
    )
    cand_idxs = cand_idxs[cand_idxs >= 2900]
    assert len(cand_idxs) > 0, "No short_mr_v2 trigger found after warmup"
    target_idx = int(cand_idxs[-1])
    target_ts = pd.Timestamp(df.loc[target_idx, "bar_end_et"])
    win_start = pd.Timestamp(df.loc[target_idx - 2879, "bar_end_et"])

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
                "o": float(row.open), "h": float(row.high), "l": float(row.low),
                "c": float(row.close), "v": float(row.volume),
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

    live_eng = LiveFeatureEngine()
    for sym, raw_sym, mp, bp in [
        ("NQ", nq_raw, "nq_m_", "nq_b_"),
        ("ES", es_raw, "es_m_", "es_b_"),
        ("YM", ym_raw, "ym_m_", "ym_b_"),
    ]:
        live_eng.ingest_warmup(_to_nt8_bars(raw_sym, sym, mp, bp))

    live_row_df = live_eng.build_latest_feature_row()
    assert live_row_df is not None
    live_reg_probs = reg_cfg["model"].predict_proba(
        live_row_df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    )[0]
    live_row_df["prob_chop"] = float(live_reg_probs[0])
    live_row_df["prob_trend_up"] = float(live_reg_probs[1])
    live_row_df["prob_trend_down"] = float(live_reg_probs[2])

    off_row = df.loc[target_idx]
    live_row = live_row_df.iloc[0]

    assert bool(live_row["short_mr_v2_raw"]) is True
    max_diff = 0.0
    worst_feat = ""
    for feat in SHORT_MR_V2_FEATURES_24:
        v_off = float(off_row[feat]) if pd.notna(off_row[feat]) else np.nan
        v_live = float(live_row[feat]) if pd.notna(live_row[feat]) else np.nan
        if np.isnan(v_off) and np.isnan(v_live):
            continue
        diff = abs(v_off - v_live)
        if diff > max_diff:
            max_diff = diff
            worst_feat = feat

    assert max_diff < 1e-6, f"Parity failed: {worst_feat} diff={max_diff:.3e}"
    print(f"[PASS 2/4] Offline-vs-Live parity at {target_ts}: trigger=True, max_feat_diff={max_diff:.2e} ({worst_feat}).")


def test_3_cooldown_hard_veto_and_score_row() -> None:
    tracker = copilot_server.AlertTracker(slippage_pts=0.50)
    t0 = pd.Timestamp("2026-12-18 10:00:00-05:00")
    t5 = pd.Timestamp("2026-12-18 10:05:00-05:00")
    t10 = pd.Timestamp("2026-12-18 10:10:00-05:00")
    t11 = pd.Timestamp("2026-12-18 10:11:00-05:00")
    t_next = pd.Timestamp("2026-12-19 10:02:00-05:00")

    assert tracker.is_in_cooldown("short_mr_v2_2sig", "2026-12-18", t0, SHORT_MR_V2_COOLDOWN_BARS) is False
    tracker.mark_fired("short_mr_v2_2sig", "2026-12-18", t0)
    assert tracker.is_in_cooldown("short_mr_v2_2sig", "2026-12-18", t5, SHORT_MR_V2_COOLDOWN_BARS) is True
    assert tracker.is_in_cooldown("short_mr_v2_2sig", "2026-12-18", t10, SHORT_MR_V2_COOLDOWN_BARS) is True
    assert tracker.is_in_cooldown("short_mr_v2_2sig", "2026-12-18", t11, SHORT_MR_V2_COOLDOWN_BARS) is False
    assert tracker.is_in_cooldown("short_mr_v2_2sig", "2026-12-19", t_next, SHORT_MR_V2_COOLDOWN_BARS) is False

    # Build a synthetic row matching all required features for score_row()
    bundle = copilot_server.state.bundle
    req_cols = set(bundle["required_features"]) | set(bundle["regime"]["features"]) | {
        "bar_end_et", "trading_day", "open", "high", "low", "close", "volume",
        "atr_14", "vwap", "vwap_z", "vwap_std", "ema9_1m", "ema9_2m", "ema9_5m",
        "short_fb", "long_mr", "short_mr", "long_pivot_retest", "short_mr_v2_raw",
    }
    base_row = {c: 0.0 for c in req_cols}
    base_row.update({
        "bar_end_et": t0,
        "trading_day": "2026-12-18",
        "open": 25015.0, "high": 25020.0, "low": 24998.0, "close": 25000.0, "volume": 1000.0,
        "atr_14": 20.0, "vwap": 24900.0, "vwap_z": 2.35, "vwap_std": 42.5,
        "dist_to_vwap_atr": 5.0, "ema9_1m": 25005.0, "ema9_2m": 25008.0, "ema9_5m": 24995.0,
        "short_fb": False, "long_mr": False, "short_mr": False, "long_pivot_retest": False,
        "short_mr_v2_raw": True,
    })

    orig_tracker = copilot_server.state.tracker
    orig_reg_model = bundle["regime"]["model"]

    class _MockRegime:
        def __init__(self, p_up: float):
            self.p_up = p_up

        def predict_proba(self, X):
            return np.array([[1.0 - self.p_up, self.p_up, 0.0]])

    try:
        copilot_server.state.tracker = copilot_server.AlertTracker(slippage_pts=0.50)

        # 1. Vetoed bar (P(Trend Up) = 0.72 >= 0.65) -> MUST NOT fire and MUST NOT start cooldown!
        bundle["regime"]["model"] = _MockRegime(0.72)
        p_veto = copilot_server.score_row(pd.DataFrame([base_row]), mode="REPLAY")
        assert p_veto["specialists"]["short_mr_v2_2sig"]["is_alert"] is False
        assert len(p_veto["alerts"]) == 0
        assert "short_mr_v2_2sig" not in copilot_server.state.tracker.last_fire_ts

        # 2. Next minute with P(Trend Up) = 0.40 < 0.65 -> fires A+ SHADOW cleanly!
        bundle["regime"]["model"] = _MockRegime(0.40)
        row_ok = dict(base_row, bar_end_et=pd.Timestamp("2026-12-18 10:01:00-05:00"))
        p_fire = copilot_server.score_row(pd.DataFrame([row_ok]), mode="REPLAY")
        assert p_fire["specialists"]["short_mr_v2_2sig"]["is_alert"] is True
        assert p_fire["specialists"]["short_mr_v2_2sig"]["is_a_plus"] is True
        assert len(p_fire["alerts"]) == 1
        a = p_fire["alerts"][0]
        assert a["spec_key"] == "short_mr_v2_2sig"
        assert a["tier"] == "SHADOW" and a["grade"] == "A+" and a["side"] == "SHORT"
        assert a["stop_px"] == 25030.0 and a["tgt_px"] == 24950.0 and a["horizon_bars"] == 30

        # 3. 5 minutes later -> blocked by 10-bar cooldown!
        row_cd = dict(base_row, bar_end_et=pd.Timestamp("2026-12-18 10:06:00-05:00"))
        p_cd = copilot_server.score_row(pd.DataFrame([row_cd]), mode="REPLAY")
        assert p_cd["specialists"]["short_mr_v2_2sig"]["is_alert"] is False

        # 4. 11 minutes later -> cooldown expired, fires again!
        row_after = dict(base_row, bar_end_et=pd.Timestamp("2026-12-18 10:12:00-05:00"))
        p_after = copilot_server.score_row(pd.DataFrame([row_after]), mode="REPLAY")
        assert p_after["specialists"]["short_mr_v2_2sig"]["is_alert"] is True
    finally:
        bundle["regime"]["model"] = orig_reg_model
        copilot_server.state.tracker = orig_tracker

    print("[PASS 3/4] score_row() rule scoring, P(Up)<0.65 veto (no wasted cooldown), and 10m cooldown verified.")


def test_4_veto_matching_and_registry_pairing() -> None:
    bundle = joblib.load(BUNDLE_PATH)
    sp = bundle["specialists"]["short_mr_v2_2sig"]

    with tempfile.TemporaryDirectory() as td:
        fb = FeedbackStore(Path(td) / "fb.jsonl")
        feats_dict = {f: 1.5 for f in SHORT_MR_V2_FEATURES_24}
        fb.save_episode({
            "alert_id": 1, "trading_day": "2026-12-18", "time_et": "10:15:00",
            "spec_key": "short_mr_v2_2sig", "specialist": sp["title"],
            "side": "SHORT", "vote": "VETO", "tag": "Bull EMA Stack",
            "note": "Strong parabolic squeeze", "outcome": "SL HIT", "net_r": -1.02,
            "features": feats_dict,
        })
        X_cur = pd.DataFrame([feats_dict])[SHORT_MR_V2_FEATURES_24]
        match = fb.find_veto_match("short_mr_v2_2sig", sp, X_cur, min_sim=0.72)
        assert match is not None, "Expected FeedbackStore VETO match on preprocessing-only pipeline"
        assert match["similarity"] >= 99.0 and match["match_count"] == 1

    reg = sr.load_registry(sr.DEFAULT_REGISTRY_PATH, create_if_missing=False)
    assert "short_mr_v2_2sig" in reg["specialists"]
    pairs = sr.get_champion_challenger_pairs(reg)
    assert ("short_mr_stop1.5", "short_mr_v2_2sig") in pairs

    audit = wa.compute_weekly_audit()
    h2h_pairs = [(h["champion_key"], h["challenger_key"]) for h in audit["champion_vs_challenger"]]
    assert ("short_mr_stop1.5", "short_mr_v2_2sig") in h2h_pairs
    assert audit["portfolio_meta"]["active_shadow_slots"] == "4/4"

    print("[PASS 4/4] FeedbackStore VETO match + Specialist Registry & weekly_audit Champion/Challenger pairing verified.")


def main() -> None:
    test_1_bundle_integrity_and_no_drift()
    test_2_offline_vs_live_feature_parity()
    test_3_cooldown_hard_veto_and_score_row()
    test_4_veto_matching_and_registry_pairing()
    print("\nALL 4/4 CHALLENGER `short_mr_v2_2sig` (BUNDLE v1.4) TESTS PASSED!")


if __name__ == "__main__":
    main()
