r"""
Human-in-the-Loop Feedback Store & Coefficient-Weighted VETO Matcher (Pillar 4)
===============================================================================

Persists VETO/APPROVE episodes with feature snapshots to `data/feedback_episodes.jsonl`,
matches incoming alerts against historical VETO fingerprints using `|coef_|`-weighted
cosine similarity (with readable top-3 shared feature drivers and match count), and
atomically backfills realized alert outcomes (`TP HIT`, `SL HIT`, `TIMEOUT`, `EOD`)
and `net_r` whenever a live alert resolves.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FEATURE_LABELS: dict[str, str] = {
    "vwap_z": "VWAP Z",
    "abs_vwap_z": "|VWAP Z|",
    "dist_to_vwap_atr": "Room to VWAP (ATR)",
    "vwap_band_level": "VWAP Band",
    "vwap_z_slope5": "VWAP Z Slope(5)",
    "atr_14": "ATR(14)",
    "atr_rel_30": "Rel ATR(30)",
    "atr_used_pct": "Daily ATR Used %",
    "prob_chop": "P(Chop)",
    "prob_trend_up": "P(Trend Up)",
    "prob_trend_down": "P(Trend Down)",
    "idx_align_5m": "5m Idx Align",
    "idx_burst_align_15s": "15s Burst Align",
    "bars_in_bull_stack": "Bull Stack Bars",
    "bars_in_bear_stack": "Bear Stack Bars",
    "body_ratio": "Candle Body %",
    "upper_wick_ratio": "Upper Wick %",
    "lower_wick_ratio": "Lower Wick %",
    "close_pos_in_bar": "Close Pos",
    "bar_range_atr": "Bar Range (ATR)",
    "delta_div_long": "Long Delta Div",
    "delta_div_short": "Short Delta Div",
    # 1-second specialist labels
    "dlt_5s": "5s Delta",
    "dlt_15s": "15s Delta",
    "dlt_60s": "60s Delta",
    "dlt_accel_5v15": "5s/15s Delta Accel",
    "lrg_15s": "15s Large Prints",
    "sec_lower_wick_atr": "1s Lower Wick (ATR)",
    "is_transition_bear": "Transition Bear",
    "in_5m_sma54_chop": "5m SMA54 Chop",
    "res_confluence": "Resistance Confluence",
    "sup_confluence": "Support Confluence",
    "room_to_support_atr": "Room to Support (ATR)",
    "room_to_resistance_atr": "Room to Resistance (ATR)",
    "ema9_touch_cnt_15m": "15m EMA9 Touches",
    "ema_spread_1m_atr": "1m EMA Spread",
    "ema_spread_2m_atr": "2m EMA Spread",
    "ema_spread_5m_atr": "5m EMA Spread",
    "ema_spread_5m_chg5": "5m EMA Spread Chg",
    "dist_ema9_5m": "Dist 5m EMA9",
    "es_dist_ema9_5m": "ES Dist 5m EMA9",
    "ym_dist_ema9_5m": "YM Dist 5m EMA9",
    "rsi_14": "RSI(14)",
    "er_10": "Efficiency Ratio(10)",
    "overlap_ratio_15": "15m Overlap Ratio",
    "dist_onh_atr": "Dist ONH (ATR)",
    "dist_onl_atr": "Dist ONL (ATR)",
    "dist_pdh_atr": "Dist PDH (ATR)",
    "dist_pdl_atr": "Dist PDL (ATR)",
    "min_from_open": "Min From Open",
    # Pivot retest & VWAP band-width labels
    "vwap_std": "VWAP σ Width (pts)",
    "vwap_std_atr": "VWAP σ / ATR",
    "room_to_vwap_down_atr": "Above VWAP (ATR)",
    "room_to_vwap_up_atr": "Below VWAP (ATR)",
    "ema9_5m_below_sma54": "5m EMA9 < SMA54",
    "dist_sma54_5m_atr": "Dist 5m SMA54 (ATR)",
    "ema_spread_1m": "1m EMA Spread",
    "ema_spread_2m": "2m EMA Spread",
    "ema_spread_5m": "5m EMA Spread",
    "ema9_slope10_1m": "1m EMA9 Slope(10)",
    "ema9_slope10_2m": "2m EMA9 Slope(10)",
    "ema9_slope10_5m": "5m EMA9 Slope(10)",
    "dist_ema9_1m": "Dist 1m EMA9",
    "dist_ema9_2m": "Dist 2m EMA9",
    "es_ema_spread_5m": "ES 5m EMA Spread",
    "ym_ema_spread_5m": "YM 5m EMA Spread",
    "nq_minus_es_5": "NQ-ES 5m Spread",
    "idx_delta_align_5m": "5m Idx Delta Align",
    "vol_rel_20": "Rel Volume(20)",
    "er_5": "Efficiency Ratio(5)",
    "overlap_ratio_5": "5m Overlap Ratio",
    "mod": "ET Minute of Day",
    "is_rth": "RTH Session",
}


def format_feature_label(feat: str) -> str:
    r"""Convert raw model feature names into compact, readable dashboard labels."""
    if feat in FEATURE_LABELS:
        return FEATURE_LABELS[feat]
    label = (
        feat.replace("nq_b_", "NQ ")
        .replace("es_b_", "ES ")
        .replace("ym_b_", "YM ")
        .replace("nq_m_", "NQ ")
        .replace("es_m_", "ES ")
        .replace("ym_m_", "YM ")
        .replace("dlt_ratio_", "Delta ")
        .replace("delta_ratio_", "Delta ")
        .replace("dlt_accel_15s_vs_60s", "15s/60s Accel")
        .replace("ntr_share_15s", "15s Tape Share")
        .replace("large_ntr_", "Large Prints ")
        .replace("spread_", "Spread ")
        .replace("ema_spread_", "EMA Spread ")
        .replace("_", " ")
    )
    return label.strip()


class FeedbackStore:
    r"""
    Persists human-in-the-loop alert feedback (with full feature snapshots)
    to `data/feedback_episodes.jsonl`, checks live alerts against past VETO
    fingerprints using `|coef_|`-weighted cosine similarity, and atomically
    backfills realized alert outcomes upon resolution.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.episodes: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        self.episodes.append(json.loads(line))
                    except Exception:
                        pass

    @staticmethod
    def _episode_match_key(ep: dict[str, Any]) -> tuple[str, str, str]:
        return (
            str(ep.get("trading_day", "") or ""),
            str(ep.get("time_et", "") or ""),
            str(ep.get("spec_key", "") or ""),
        )

    def _rewrite_file(self) -> None:
        r"""Atomically rewrite the JSONL file from in-memory episodes (Windows-safe)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            for ep in self.episodes:
                f.write(json.dumps(ep) + "\n")
        os.replace(tmp_path, self.path)

    def save_episode(self, episode: dict[str, Any]) -> bool:
        r"""
        Insert a new feedback episode or update an existing one in-place
        (matched by trading_day, time_et, spec_key). Returns True if an
        existing episode was updated, False if a new episode was appended.
        """
        key = self._episode_match_key(episode)
        existing_idx = None
        if all(key):
            for idx in range(len(self.episodes) - 1, -1, -1):
                if self._episode_match_key(self.episodes[idx]) == key:
                    existing_idx = idx
                    break
        else:
            aid = episode.get("alert_id")
            for idx in range(len(self.episodes) - 1, -1, -1):
                ep = self.episodes[idx]
                if (
                    ep.get("alert_id") == aid
                    and ep.get("time_et") == episode.get("time_et")
                    and ep.get("spec_key") == episode.get("spec_key")
                ):
                    existing_idx = idx
                    break

        if existing_idx is not None:
            prev = self.episodes[existing_idx]
            if not episode.get("features") and prev.get("features"):
                episode = {**episode, "features": prev["features"]}
            self.episodes[existing_idx] = episode
            self._rewrite_file()
            return True

        self.episodes.append(episode)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(episode) + "\n")
        return False

    def update_episode_outcome(
        self,
        trading_day: str,
        time_et: str,
        spec_key: str,
        alert_id: int | None,
        outcome: str,
        net_r: float,
        net_pts: float | None = None,
    ) -> int:
        r"""
        Backfill realized outcome, net_r, and optional net_pts on matching
        in-memory feedback episodes and atomically rewrite `feedback_episodes.jsonl`.
        Returns count updated.
        """
        key = (str(trading_day or ""), str(time_et or ""), str(spec_key or ""))
        new_outcome = str(outcome or "UNKNOWN")
        new_net_r = round(float(net_r), 3)
        new_net_pts = round(float(net_pts), 2) if net_pts is not None else None
        updated_count = 0

        for ep in self.episodes:
            ep_key = self._episode_match_key(ep)
            matched = False
            if all(key) and all(ep_key):
                matched = ep_key == key
            elif alert_id is not None:
                matched = (
                    ep.get("alert_id") == alert_id
                    and str(ep.get("time_et", "") or "") == key[1]
                    and str(ep.get("spec_key", "") or "") == key[2]
                )
            if not matched:
                continue
            pts_changed = new_net_pts is not None and ep.get("net_pts") != new_net_pts
            if ep.get("outcome") != new_outcome or ep.get("net_r") != new_net_r or pts_changed:
                ep["outcome"] = new_outcome
                ep["net_r"] = new_net_r
                if new_net_pts is not None:
                    ep["net_pts"] = new_net_pts
                updated_count += 1

        if updated_count > 0:
            self._rewrite_file()
        return updated_count

    @staticmethod
    def _extract_feature_weights(model: Any, n_features: int) -> np.ndarray:
        r"""Return |est.coef_| for linear pipelines, or uniform 1.0 weights as fallback."""
        est = None
        if hasattr(model, "named_steps"):
            est = model.named_steps.get("clf") or model.named_steps.get("reg")
        if est is not None and hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float)
            if coef.ndim == 2 and coef.shape[0] > 1 and coef.shape[1] == n_features:
                w = np.mean(np.abs(coef), axis=0)
            else:
                w = np.abs(coef.ravel())
            if w.shape == (n_features,) and np.all(np.isfinite(w)) and float(np.linalg.norm(w)) > 1e-12:
                return w
        return np.ones(n_features, dtype=float)

    def find_veto_match(
        self,
        spec_key: str,
        spec: dict[str, Any],
        X_spec: pd.DataFrame,
        min_sim: float = 0.72,
    ) -> dict[str, Any] | None:
        r"""
        Compare current bar against saved VETO episodes for the same specialist
        using |coef_|-weighted cosine similarity in scaled feature space.
        """
        vetoes = [
            e for e in self.episodes
            if e.get("vote") == "VETO" and e.get("spec_key") == spec_key and e.get("features")
        ]
        if not vetoes:
            return None

        model = spec["model"]
        feats = spec["features"]
        if not hasattr(model, "named_steps"):
            return None

        try:
            prep = model[:-1]  # Imputer + Scaler from the trained pipeline
            cur_vec = np.asarray(prep.transform(X_spec), dtype=float).ravel()
            w = self._extract_feature_weights(model, len(cur_vec))
            cur_w = cur_vec * w
            cur_norm = float(np.linalg.norm(cur_w))
            if cur_norm < 1e-9:
                return None

            best_sim = -1.0
            best_ep: dict[str, Any] | None = None
            best_ep_w: np.ndarray | None = None
            match_count = 0

            for ep in vetoes:
                ep_df = pd.DataFrame(
                    [[ep["features"].get(f, np.nan) for f in feats]],
                    columns=feats,
                )
                ep_vec = np.asarray(prep.transform(ep_df), dtype=float).ravel()
                ep_w = ep_vec * w
                ep_norm = float(np.linalg.norm(ep_w))
                if ep_norm < 1e-9:
                    continue
                sim = float(np.dot(cur_w, ep_w) / (cur_norm * ep_norm))
                if sim >= min_sim:
                    match_count += 1
                if sim > best_sim:
                    best_sim = sim
                    best_ep = ep
                    best_ep_w = ep_w

            if best_ep is not None and best_ep_w is not None and best_sim >= min_sim:
                shared_prod = cur_w * best_ep_w
                order = np.argsort(shared_prod)[::-1]
                top_shared_features: list[str] = []
                for idx in order:
                    if shared_prod[idx] <= 1e-9:
                        break
                    if idx < len(feats):
                        top_shared_features.append(format_feature_label(feats[idx]))
                    if len(top_shared_features) >= 3:
                        break

                return {
                    "similarity": round(best_sim * 100, 1),
                    "tag": best_ep.get("tag", "VETO"),
                    "note": best_ep.get("note", ""),
                    "ref_time": f"{best_ep.get('trading_day', '')} {best_ep.get('time_et', '')}".strip(),
                    "ref_outcome": best_ep.get("outcome", "UNKNOWN"),
                    "match_count": match_count,
                    "top_shared_features": top_shared_features,
                }
        except Exception:
            return None
        return None
