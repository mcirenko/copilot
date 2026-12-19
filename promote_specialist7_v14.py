r"""
Feruza Specialist #7 — Package `short_mr_v2_2sig` SHADOW Challenger (Bundle v1.4)
=================================================================================

Packages Option A (`S16` — Pure Structural Short VWAP +2.0σ Failed-Pop Challenger
of `short_mr_stop1.5`) into `data/copilot_live_bundle.joblib` (`v1.4`) and registers
it in `data/specialist_registry.json` (`SHADOW` / `CHALLENGER`, `parent_key = short_mr_stop1.5`):

  - Zero fitted ML prediction weights (`task = "rule"`, `score_feature = "vwap_z"`).
  - Structural trigger: `vwap_z >= 2.0`, `close < open`, `close_pos_in_bar <= 0.45`,
    `close < ema9_1m`, `prob_trend_up < 0.65`, `10-bar` per-day cooldown.
  - Geometry: `1.5 ATR SL / 2.5 ATR TP`, `30m` horizon (enforced A+ only).
  - Fits a preprocessing-only `SimpleImputer -> RobustScaler` on 24 structural
    context features solely so `FeedbackStore.find_veto_match()` continues to work
    with uniform cosine weights.
  - Zero changes to any of the 6 existing specialists.

Usage:
  python promote_specialist7_v14.py
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from intraday_levels import add_intraday_level_columns
from optimize_mean_reversion import add_mr_features_and_triggers
from pivot_retest_features import add_pivot_retest_features_and_triggers
from research_long_pivot_retest_stress import stats_with_extop1
from research_short_mr_v2_challenger import eval_short_mr
from short_mr_v2_features import (
    SHORT_MR_V2_COOLDOWN_BARS,
    SHORT_MR_V2_FEATURES_24,
    SHORT_MR_V2_MAX_P_TREND_UP,
    SHORT_MR_V2_MIN_VWAP_Z,
    add_short_mr_v2_trigger,
)
import specialist_registry as sr
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features, debounce_mask_by_day

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path("data")
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
BACKUP_PATH = DATA_DIR / "copilot_live_bundle_v1.3_backup.joblib"

STOP_ATR = 1.5
TARGET_ATR = 2.5
HORIZON_BARS = 30
SLIPPAGE_PTS = 0.50


def main() -> None:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Missing {BUNDLE_PATH}.")

    if not BACKUP_PATH.exists():
        shutil.copy2(BUNDLE_PATH, BACKUP_PATH)
        print(f"[Backup] Saved v1.3 backup -> {BACKUP_PATH}")
    else:
        print(f"[Backup] Existing v1.3 backup preserved at {BACKUP_PATH}")

    bundle = joblib.load(BUNDLE_PATH)

    print("[1/4] Loading 261-day dataset & running exact live feature pipeline...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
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
    gated_trig = df["short_mr_v2_raw"].astype(bool) & (df["prob_trend_up"] < SHORT_MR_V2_MAX_P_TREND_UP)
    deb_trig = debounce_mask_by_day(gated_trig, df["trading_day"], SHORT_MR_V2_COOLDOWN_BARS)
    idxs = np.flatnonzero((in_sess & deb_trig).to_numpy())

    res = eval_short_mr(df, idxs, stop_atr=STOP_ATR, tgt_atr=TARGET_ATR, horizon_bars=HORIZON_BARS, slippage_pts=SLIPPAGE_PTS)
    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])
    sd = stats_with_extop1(res[res["trading_day"].isin(dev_days)])
    sl = stats_with_extop1(res[res["trading_day"].isin(lkb_days)])
    sall = stats_with_extop1(res)

    print(f"\n[2/4] Verification of `short_mr_v2_2sig` (S16 Pure Structural, 1.5/2.5 ATR, 30m, cd=10):")
    print(f"      Dev  (230d): N={sd['n']} WR={sd['wr']}% EV={sd['ev_r']:+.4f}R (Ex1={sd['ex1_ev']:+.4f}R) PF={sd['pf']} TotATR={sd['tot_atr']:+.1f}")
    print(f"      Lkb  ( 31d): N={sl['n']} WR={sl['wr']}% EV={sl['ev_r']:+.4f}R (Ex1={sl['ex1_ev']:+.4f}R) PF={sl['pf']} TotATR={sl['tot_atr']:+.1f}")
    print(f"      Full (261d): N={sall['n']} WR={sall['wr']}% EV={sall['ev_r']:+.4f}R (Ex1={sall['ex1_ev']:+.4f}R) PF={sall['pf']} TotATR={sall['tot_atr']:+.1f}")

    # Calibrate percentile gauge on all red failed-1m9 pop candidates (vwap_z >= 1.0, P(Up) < 0.65)
    # so dashboard OOF Pct bar scales intuitively (vwap_z = 2.0 maps cleanly to ~90%+).
    gauge_mask = (
        in_sess
        & (df["vwap_z"] >= 1.0)
        & (df["close"] < df["open"])
        & (df["close_pos_in_bar"] <= 0.45)
        & (df["close"] < df["ema9_1m"])
        & (df["prob_trend_up"] < SHORT_MR_V2_MAX_P_TREND_UP)
    )
    gauge_vz = df.loc[gauge_mask, "vwap_z"].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    pct_grid = np.linspace(0.0, 100.0, 101)
    oof_quantiles = np.nanquantile(gauge_vz, pct_grid / 100.0)
    pct_at_2sig = float(np.interp(SHORT_MR_V2_MIN_VWAP_Z, oof_quantiles, pct_grid))
    print(f"      VWAP-Z gauge calibration: {len(gauge_vz):,} failed-pop bars | vwap_z=2.0 maps to {pct_at_2sig:.1f}th pct")

    # Preprocessing-only pipeline (ZERO prediction weights) so FeedbackStore VETO matching works
    X_veto = df.loc[idxs, SHORT_MR_V2_FEATURES_24].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    veto_scaler_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler()),
    ])
    veto_scaler_pipe.fit(X_veto)

    spec_payload = {
        "key": "short_mr_v2_2sig",
        "title": "Short VWAP 2σ Failed-Pop (v2)",
        "side": "SHORT",
        "tier": "SHADOW",
        "parent_key": "short_mr_stop1.5",
        "enforce_a_plus_only": True,
        "task": "rule",
        "score_feature": "vwap_z",
        "model": veto_scaler_pipe,
        "features": list(SHORT_MR_V2_FEATURES_24),
        "oof_quantiles": oof_quantiles,
        "pct_grid": pct_grid,
        "thr_alert": SHORT_MR_V2_MIN_VWAP_Z,
        "thr_a_plus": SHORT_MR_V2_MIN_VWAP_Z,
        "max_prob_trend_up": SHORT_MR_V2_MAX_P_TREND_UP,
        "stop_atr": STOP_ATR,
        "target_atr": TARGET_ATR,
        "exit_mode": "fixed",
        "horizon_bars": HORIZON_BARS,
        "cooldown_bars": SHORT_MR_V2_COOLDOWN_BARS,
        "note": (
            "SHADOW Challenger vs short_mr_stop1.5 | Pure structural (zero ML weights): "
            "vwap_z>=2.0, close<1m EMA9, P(Up)<65%, 10m cd | 1.5/2.5 ATR (30m)"
        ),
    }

    bundle["version"] = "v1.4"
    bundle["updated_utc"] = datetime.now(timezone.utc).isoformat()
    bundle["specialists"]["short_mr_v2_2sig"] = spec_payload

    req_feats = list(bundle.get("required_features", []))
    for f in SHORT_MR_V2_FEATURES_24:
        if f not in req_feats:
            req_feats.append(f)
    bundle["required_features"] = req_feats

    joblib.dump(bundle, BUNDLE_PATH)
    print(f"\n[3/4] Saved {BUNDLE_PATH} (version={bundle['version']})")
    print(f"      1m specialists: {list(bundle['specialists'].keys())}")
    print(f"      1s specialists: {list(bundle['specialists_1s'].keys())}")

    # Register in permanent specialist_registry.json (idempotent)
    reg = sr.load_registry(sr.DEFAULT_REGISTRY_PATH, create_if_missing=True)
    if "short_mr_v2_2sig" not in reg.get("specialists", {}):
        sr.register_challenger(
            reg,
            spec_key="short_mr_v2_2sig",
            parent_key="short_mr_stop1.5",
            title="Short VWAP 2σ Failed-Pop (v2)",
            version="v1.4",
            params_summary={
                "model": "PureStructuralRule (zero ML weights)",
                "n_features": 24,
                "stop_atr": STOP_ATR,
                "target_atr": TARGET_ATR,
                "exit_mode": "fixed",
                "horizon_bars": HORIZON_BARS,
                "threshold_policy": "vwap_z>=2.0, close<ema9_1m, close_pos<=0.45, P(Up)<0.65, 10m cd",
            },
            offline_baseline={
                "ev_r": round(float(sd["ev_r"]), 3),
                "win_pct": round(float(sd["wr"]), 1),
                "source": f"Dev 230d ({sd['ev_r']:+.3f}R) / Lkb 31d ({sl['ev_r']:+.3f}R) Pure Structural",
            },
            note="Option A (S16) pure structural SHADOW challenger vs short_mr_stop1.5 (bundle v1.4)",
            payoff_profile="standard",
            min_eval_trades=30,
            min_eval_weeks=4,
            min_eval_regimes=2,
            deployed_date=date.today().isoformat(),
        )
        sr.save_registry(reg, sr.DEFAULT_REGISTRY_PATH)
        print(f"[4/4] Registered `short_mr_v2_2sig` in {sr.DEFAULT_REGISTRY_PATH} (CHALLENGER of `short_mr_stop1.5`).")
    else:
        print(f"[4/4] `short_mr_v2_2sig` already registered in {sr.DEFAULT_REGISTRY_PATH}.")


if __name__ == "__main__":
    main()
