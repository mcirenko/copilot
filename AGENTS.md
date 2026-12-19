# FERUZA — NQ Quant Copilot (`AGENTS.md`)

## 1. Project Overview
**Feruza** is a human-in-the-loop quantitative trading copilot for E-mini / Micro E-mini Nasdaq-100 futures (**NQ / MNQ**), built on a local Python/FastAPI sidecar, a real-time browser dashboard, and NinjaTrader 8 (NT8) C# indicators.

- **Primary Goal:** High-signal, low-overfit intraday alerts (06:00–16:00 ET) with strict macro-news defense, chart-level execution overlays, and structured human feedback logging.
- **Root Directory:** `C:\Users\Freedom\Documents\Business\Trading\quants\copilot`
- **Local Server:** `http://127.0.0.1:8000` (`GET /`, `GET /journal`, `GET /analytics`, `GET /api/analytics`, `WS /ws/ui`, `WS /ws/nt8`)

---

## 2. Repository & Architecture Map

### Core Runtime (Python)
- `features/` (`indicators.py`, `core.py`, `triggers.py`) — Frozen canonical base indicators (Wilder `atr_14`, MTF 1m/2m/5m EMAs, 5m SMA 54, Globex VWAP), 1m structural, intermarket, 1s rollup, sub-minute burst, trigger, and `score_model` primitives. Production runtime & `etl_1min.py` import strictly from `features/` (never from `train_*` / `optimize_*` / `validate_*` / `research_*` scripts); research scripts import from `features/`.
- `copilot_server.py` — FastAPI + Uvicorn sidecar. Runs Regime Engine v2 + 1m specialists (`score_row`), tracks live/replay alert outcomes (`AlertTracker`), manages `/ws/nt8` and `/ws/ui` (with `session_sync` hydration), and persists feedback/alert logs.
- `live_feature_engine.py` — Builds real-time 3-index (NQ, ES, YM) 1m + rolled-up 1s microstructure features from NT8 live/warmup bars (3,000-bar rolling buffer for full ETH PDH/PDL), using split 15m structural vs. 65s order-flow `merge_asof` tolerances.
- `pivot_retest_features.py` — Shared zero-lookahead 5m SMA 54, VWAP band-width (`vwap_std_atr`), intraday magnet-distance, and swing-pivot break/retest-hold (`long_pivot_retest`) feature & trigger module imported identically by training, replay, and live NT8 engines.
- `short_mr_v2_features.py` — Shared pure-structural trigger (`short_mr_v2_raw`: `vwap_z >= 2.0`, `close < open`, `close_pos_in_bar <= 0.45`, `close < ema9_1m`) and 24-feature VETO context list for SHADOW Challenger `short_mr_v2_2sig`.
- `live_1s_engine.py` — Multi-specialist 1-second intrabar engine (`short_ema9_pb_1s` [LIVE], `long_5m_ema9_dip_1s` [SHADOW]) using strictly prior closed 1m bear/bull/intraday-level context + real-time 5s/15s/60s order-flow deques.
- `intraday_levels.py` — Shared zero-lookahead intraday magnet engine (`ETH PDH/PDL`, `ONH/ONL`, 60m `IBH/IBL`, `VWAP` & `±1σ`/`±2σ`), blocking-magnet detection (`MAGNET @ ...`), and `PRE-OPEN SCALP` (`09:15–09:29 ET`) tagging.
- `risk_sizer.py` — Stateless fixed-dollar CME contract sizer (`NQ = $20/pt`, `MNQ = $2/pt`, floor-only budget guarantee, `OVER_RISK` guard, `AUTO`/`MNQ_ONLY`/`NQ_ONLY` modes, persisted to `data/risk_config.json`).
- `feedback_store.py` — Human-in-the-loop VETO/APPROVE episode persistence (`data/feedback_episodes.jsonl`), `|coef_|`-weighted cosine VETO matcher (`match_count` + top-3 shared feature drivers), and atomic outcome backfill on live alert resolution.
- `analytics_engine.py` — Strictly read-only live calibration scorecard (per-specialist vs. OOF/Lockbox baselines, `HEALTHY`/`DRIFT WARNING`/`READY FOR PROMOTION REVIEW`/`COLLECTING` badges), VETO/APPROVE & reason-tag value-add (`saved_r`), time-of-day ET breakdown, and cumulative Net R equity curves (`/api/analytics`).
- `specialist_registry.py` — Permanent Champion/Challenger lineage & retired-specialist archive (`data/specialist_registry.json`, immutable originals, never deletes retired agents).
- `weekly_audit.py` — Strictly read-only weekly governance audit requiring multi-regime evidence (min trades + min calendar weeks + ≥2 regimes) plus `Ex-Top1-Day`, 90% bootstrap CI, Champion-vs-Challenger shared-day comparison, and VETO research leads (`data/audits/YYYY-MM-DD.md`).
- `news_calendar.py` — Weekly USD ForexFactory calendar blackout manager (`-3m` to `+2m` alert suppression).
- `news_wire.py` — Live breaking macro news wire with 2-minute `CRITICAL` auto-pause.
- `voice_journal.py` — Push-to-talk voice note recorder/transcriber (`Ctrl+Shift+Space`), syncing chart snapshots and 137-feature context to `data/journal/`.

### Frontend
- `dashboard.html` — Single-file live trading dashboard (Breaking News Wire, Regime Engine v2, Active Alert Log with mandatory-reason Veto/Approve feedback, Specialist cards, category-specific WebAudio chimes).
- `journal.html` — Separate EOD Voice & Trade Journal UI (`/journal`).
- `analytics.html` — Offline-safe, read-only Live Calibration & Feedback Analytics dashboard (`/analytics`).

### NinjaTrader 8 (C# Indicators)
*(Edit in repo / sync to NT8 `Indicators` folder, then press `F5` in NinjaScript Editor to compile.)*
- `CopilotStreamer.cs` — Single-chart multi-instrument (NQ/ES/YM) WebSocket streamer (`ws://127.0.0.1:8000/ws/nt8`). Sends chunked 1m warmup bars (default 2,880 bars = ~2 sessions), live 1m bars with 1s quote-test order flow, and live 1s NQ bars.
- `CopilotOverlay.cs` — Display-only NQ/MNQ chart overlay (`ws://127.0.0.1:8000/ws/ui`). Draws Entry / SL / TP1 (+1.0R on trend shorts) / TP lines, per-alert `sizing_label`, `[PRE-OPEN SCALP]`, `[TP1 HIT -> BE]`, `[CUT? 3m]`, and `! MAGNET @ ...` banner tags; auto-clears on resolution and hydrates via `session_sync`.

### Key Data & Logs (`data/`)
- `copilot_live_bundle.joblib` — Active production model bundle (Regime v2 + 1m & 1s specialists + OOF quantiles/thresholds).
- `NQ_1min_features.parquet`, `ES_1min_features.parquet`, `YM_1min_features.parquet` — Historical 1m base datasets.
- `NQ_1s_micro.parquet`, `ES_1s_micro.parquet`, `YM_1s_micro.parquet` — Historical 1s microstructure datasets.
- `task2_1s_transition_ema9.csv` — 1s EMA9 pullback research dataset (includes `0.75/0.75`, `0.75/1.0`, `1.0/1.0`, `1.0/1.5` Net R columns).
- `feedback_episodes.jsonl` — Human-in-the-loop VETO/APPROVE episodes with full feature snapshots (used by `FeedbackStore.find_veto_match()`).
- `live_alerts_log.csv` — Resolved `LIVE_NT8` alert outcomes.
- `journal/<YYYY-MM-DD>/episodes.jsonl` — Voice journal episodes with outcomes and feature snapshots.

---

## 3. Active Specialist Portfolio & Guardrails

| Specialist Key | Title | Side | Tier | SL / TP (ATR) | Active Rules & Guardrails |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `short_ema9_pb_1s` | Short EMA9 Pullback (1s) | SHORT | **LIVE** | `1.0 / 1.5` | 1s intrabar EMA9 rejection in `bear_stack` or `is_transition_bear`; `dlt_5s <= -0.15`; 180s cooldown. Plots `TP1 (+1.0R)` + advisory 50%/BE runner tracking. |
| `short_fb_stop1.0` | Short Fresh Break | SHORT | **LIVE** | `1.0 / 2.0` | MTF bear stack break. Plots `TP1 (+1.0R)` + advisory 50%/BE runner tracking. **Advisory `CUT? 3m` badge + low warning tone** if bar-3 close is `<= -0.25 ATR` (official SL/TP tracking stays untouched). |
| `long_mr_stop1.5` | Long VWAP Mean-Rev | LONG | **CONDITIONAL** | `1.5 / 2.0` | Hard veto: `bear_1m2m` stack. **Enforced A+ only (`>= p85`)**. |
| `short_mr_stop1.5` | Short VWAP Mean-Rev | SHORT | **SHADOW** | `1.5 / 2.0` | Paper-observe only (no chime, excluded from Actionable Net R & NT8 overlay unless `ShowShadowAlerts=true`). **Hard gate: `prob_trend_up < 0.75`**. |
| `long_5m_ema9_dip_1s` | Long 5m-EMA9 Dip (1s) | LONG | **SHADOW** | `1.5 / 2.5` | Paper-observe only (**enforced A+ only `>= p85`**, 30m horizon, `CORE_LEVELS_39` + `StdLogReg`). 1s bounce off 5m EMA9 in 5m bull trend (`dlt_5s >= +0.05`); requires **30–50 live shadow trades** in `live_alerts_log.csv` as the true untouched OOS gate before any promotion review. |
| `long_pivot_retest_60m` | Long Pivot Retest (60m) | LONG | **SHADOW** | `1.5 / Trail 2m EMA9` | Paper-observe only (**enforced A+ only `>= p85`**, 60m horizon, `PIVOT_RETEST_FEATURES_52` + `Ridge(alpha=500, RobustScaler)`, bundle v1.3). Structural 25-bar swing-pivot break & retest-hold in `bull_stack` (`atr_14 >= 8.0`, 10-bar cooldown); exits on 1m close `< 2m EMA9` after min 3 bars (`TRAIL EXIT`). Right-skewed trend follower; requires **30–50 live shadow trades** in `live_alerts_log.csv` before any promotion review. |
| `short_mr_v2_2sig` | Short VWAP 2σ Failed-Pop (v2) | SHORT | **SHADOW** | `1.5 / 2.5` | **SHADOW Challenger** vs. `short_mr_stop1.5` (bundle v1.4, pure structural rule — **zero fitted ML weights**): `vwap_z >= 2.0`, `close < open`, `close_pos_in_bar <= 0.45`, `close < ema9_1m`, hard gate `prob_trend_up < 0.65`, 10-bar post-veto cooldown, 30m horizon; all alerts `A+`. Tracked head-to-head in `weekly_audit.py` & `specialist_registry.json`. |

### Validated Findings — DO NOT Re-Introduce / Overfit
- **Do NOT tighten fixed SL distances:** Offline Dev/Lockbox sweeps proved tighter fixed stops (`0.50` / `0.75 ATR`) destroy Lockbox ATR expectancy across all 4 specialists because winners routinely breathe into NQ's noise floor (`short_fb` p75 MAE = `0.63 ATR`; MR p75 MAE = `0.86–0.87 ATR`). Control dollar pain via contract sizing, not tighter fixed stops.
- **Do NOT veto `short_ema9_pb_1s` on positive 1m/2m EMA9 slopes or positive ES 5m delta:** Offline Dev/Lockbox tests showed both slices *outperform* baseline (`+0.40R` and `+0.21R` Lockbox EV).
- **Do NOT add a hard `room_to_support_atr` cutoff on `short_ema9_pb_1s`:** High-EV winners routinely fire with `~0.17 ATR` room to nearby support.
- **Do NOT keep iterating on 1s/15s long EMA9 dip-buying:** Direct 1s 1m-EMA9 bull mirrors (`research_long_ema9_pb_1s.py`, `research_long_ema9_phase2_deltas.py`) failed across all geometries, `dlt_5s` (`+0.10`/`+0.15`), scalers, and models; `long_5m_ema9_dip_1s` is frozen in `SHADOW` (`>= p85`) pending live OOS proof. When revisiting bull-side alpha later, test **structural breakout/retest archetypes** (Opening Range, IBH/ONH break-and-hold, or fresh bull-stack continuation on a 45–60m horizon) instead of 1s dip-buying.

---

## 4. Quant & Engineering Discipline (Mandatory)
1. **Strict Dev vs. Lockbox Validation:** Never promote a new specialist, filter, or exit rule based on a single day's live trades. Validate offline on **Dev** vs. the **30-day Lockbox** (measuring both `EV(R)` and `EV(ATR)` / `TotATR`).
2. **Zero Lookahead & Wall-Clock 1s Parity:** All 1s features referencing 1m/2m/5m structure must use strictly prior closed 1m bars (`.shift(1)` / `allow_exact_matches=False`). All 1s research/retraining scripts must compute `dlt_5s`, `dlt_15s`, `dlt_60s`, and `lrg_15s` using **time-based wall-clock rolling** (`.rolling("5s"/"15s"/"60s")` indexed on `sec_end_et`), never row-count `.rolling(5/15/60)`, to match `Live1sSpecialistEngine`'s wall-clock deque with zero train-serve skew.
3. **Conservative Outcome Accounting:** Same-bar SL + TP touch always resolves as `SL HIT`; deduct 2-tick (`0.50 pt`) slippage on all evaluations.
4. **Reconnect-Safe State:** Never wipe `AlertTracker` on same-day `/ws/nt8` reconnects; only reset on a new trading day or Replay start. Always hydrate new `/ws/ui` clients via `session_sync`.
5. **Code Style:** Use raw `r"""..."""` docstrings in Python files to avoid escape-sequence warnings on Windows paths. Keep `dashboard.html` self-contained (single file).

---

## 5. Priority Roadmap (Next Pillars)
1. **Level-Aware TP1 & Magnet Warnings (DONE):**
   - Live distance to key intraday magnets (`VWAP`, `±1σ`/`±2σ` VWAP, `ETH PDH/PDL`, `ONH/ONL`, 60m `IBH/IBL`) + `MAGNET @ ...` warning on Dashboard & NT8 banner.
   - `TP1 (+1.0R)` line + chime + separate advisory 50%-scale/BE runner Net R on trend shorts (`short_ema9_pb_1s`, `short_fb_stop1.0`).
   - `PRE-OPEN SCALP` tag on `09:15–09:29 ET` alerts.
2. **Fixed-Dollar Risk / Contract Sizer (DONE):**
   - Replaced binary `30 ATR` MINIS/MICROS cutoff with per-specialist CME contract sizing ([risk_sizer.py](file:///c:/Users/Freedom/Documents/Business/Trading/quants/copilot/risk_sizer.py), `/api/risk_config`, `data/risk_config.json`), floor-only budget guarantee, `OVER_RISK` guard, `AUTO` achievable-risk efficiency switchover, live Dashboard topbar/card/log UI, NT8 overlay `sizing_label`, and atomic `live_alerts_log.csv` migration.
3. **Research `long_ema9_pb_1s` (DONE — Frozen in `SHADOW` `>= p85`):**
   - Direct 1s 1m-EMA9 bull mirror rejected; `long_5m_ema9_dip_1s` (`1.5/2.5 ATR`, 30m, `CORE_LEVELS_39`, enforced A+ only `>= p85`) deployed in `SHADOW` (bundle v1.2) with `< 1e-6` wall-clock feature parity; awaiting 30–50 live shadow trades in `live_alerts_log.csv` as true untouched OOS gate. Future bull-side alpha work should target **structural breakout/retest archetypes** (Opening Range, IBH/ONH break-and-hold, or fresh bull-stack continuation on a 45–60m horizon) rather than 1s dip-buying.
4. **Weighted VETO Matcher & Rolling Live Calibration (DONE):**
   - Extracted `FeedbackStore` into [feedback_store.py](file:///c:/Users/Freedom/Documents/Business/Trading/quants/copilot/feedback_store.py) with `|coef_|`-weighted cosine similarity (`match_count`, top-3 shared feature drivers, uniform fallback for non-linear models) and atomic outcome backfill on `AlertTracker` resolution (`update_on_bar` & `close_remaining_eod`).
   - Built read-only [analytics_engine.py](file:///c:/Users/Freedom/Documents/Business/Trading/quants/copilot/analytics_engine.py), `GET /api/analytics`, and offline-safe [analytics.html](file:///c:/Users/Freedom/Documents/Business/Trading/quants/copilot/analytics.html) (`/analytics`) covering specialist calibration scorecards & advisory badges, VETO/APPROVE reason-tag value-add (`saved_r`), time-of-day ET buckets, and Actionable vs. Shadow equity curves.
5. **NT8 Position Sync & Confluence Merging:**
   - Stream flat/long/short position state from NT8 so management chimes (`CUT? 3m`, `TP1 HIT`) only fire for active positions.
   - Merge/boost aligned alerts firing within 60–90 seconds.

---

## 6. Common Commands
```powershell
# Run the live sidecar & dashboard (http://127.0.0.1:8000)
python copilot_server.py

# Run offline hypothesis, SL, risk sizer, 1s feature parity & Pillar 4 analytics tests
python test_feedback_hypotheses.py
python test_sl_tightening.py
python test_risk_sizer.py
python test_long_1s_parity.py
python test_pillar4_analytics.py
python test_long_pivot_retest.py
python test_short_mr_v2.py
python test_governance_audit.py
python weekly_audit.py --no-write
```