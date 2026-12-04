r"""
ForexFactory USD Economic Calendar Manager (Phase 5D)
=====================================================

Design Decisions & Behavior:
* Official Weekly JSON Feed + Disk Cache: Fetches
  `https://nfs.faireconomy.media/ff_calendar_thisweek.json` and caches it to
  `data/ff_calendar_cache.json` for 4 hours to avoid 429 rate limits. Falls
  back gracefully to the cached file if offline or throttled.
* Strict USD & Timestamp Filtering: Keeps only `country == "USD"` events with
  impact in `("High", "Medium", "Low")` and a real scheduled timestamp
  (ignoring Holidays, Tentative, and 00:00 ET all-day placeholders).
* Simultaneous Event Grouping: Merges USD events releasing at the exact same
  minute into one banner entry using the highest impact color
  (`High -> red`, `Medium -> orange`, `Low -> yellow`) and abbreviated titles.
* Prop-Account Blackout Window: Flags `-180s` (3 min before) through `+120s`
  (2 min after) so `copilot_server.py` suppresses live specialist alerts and
  `dashboard.html` displays the full-width countdown banner.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any
import urllib.request
import pandas as pd

FF_FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
CACHE_TTL_SEC = 4 * 3600  # Refresh at most once every 4 hours

PRE_WARN_SEC = 180   # 3 minutes before release
POST_CLEAR_SEC = 120 # 2 minutes after release

IMPACT_RANK = {"High": 3, "Medium": 2, "Low": 1}
IMPACT_COLOR = {"High": "red", "Medium": "orange", "Low": "yellow"}

# Compact abbreviations for common multi-event USD releases
TITLE_ABBREVS = [
    ("Unemployment", "Unemp"),
    ("Preliminary", "Prelim"),
    ("Revised", "Rev"),
    ("Manufacturing", "Mfg"),
    ("Non-Farm Employment Change", "NFP"),
    ("Average Hourly Earnings", "Avg Hourly Earn"),
    ("Consumer Price Index", "CPI"),
    ("Producer Price Index", "PPI"),
    ("Purchasing Managers", "PMI"),
    ("Federal Funds Rate", "Fed Rate"),
    ("FOMC Press Conference", "FOMC Presser"),
    ("FOMC Statement", "FOMC Stmt"),
    ("Consumer Sentiment", "Cons Sent"),
    ("Consumer Confidence", "Cons Conf"),
    ("Existing Home Sales", "Exist Home Sales"),
    ("New Home Sales", "New Home Sales"),
    ("Pending Home Sales", "Pend Home Sales"),
    ("Building Permits", "Bldg Permits"),
    ("Crude Oil Inventories", "Crude Oil Inv"),
    ("Natural Gas Storage", "Nat Gas"),
    ("Treasury", "Treas"),
    (" m/m", " M/M"),
    (" q/q", " Q/Q"),
    (" y/y", " Y/Y"),
]


def abbreviate_title(title: str, max_len: int = 34) -> str:
    r"""Shorten verbose macro titles so simultaneous releases fit cleanly."""
    out = title.strip()
    for full, short in TITLE_ABBREVS:
        out = out.replace(full, short)
    if len(out) > max_len:
        out = out[: max_len - 1].rstrip() + "…"
    return out


class NewsCalendarManager:
    r"""Caches, parses, and groups weekly USD ForexFactory events."""

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.events: list[dict[str, Any]] = []
        self.last_fetch_ts: float = 0.0
        self.refresh(force=False)

    def _fetch_raw_json(self) -> list[dict[str, Any]] | None:
        r"""Download weekly calendar JSON with a standard User-Agent."""
        req = urllib.request.Request(
            FF_FEED_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                if isinstance(data, list) and len(data) > 0:
                    self.cache_path.write_text(raw, encoding="utf-8")
                    return data
        except Exception as exc:
            print(f"[News] Feed fetch failed (using cache if available): {exc}")
        return None

    def _load_cache_file(self) -> tuple[list[dict[str, Any]], float]:
        r"""Read cached JSON and its mtime if present."""
        if not self.cache_path.exists():
            return [], 0.0
        try:
            mtime = self.cache_path.stat().st_mtime
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return (data if isinstance(data, list) else []), mtime
        except Exception:
            return [], 0.0

    def refresh(self, force: bool = False) -> None:
        r"""Reload USD events from cache or network if stale."""
        now = time.time()
        cached_data, cache_mtime = self._load_cache_file()
        cache_fresh = bool(cached_data) and ((now - cache_mtime) < CACHE_TTL_SEC)

        if not force and cache_fresh and self.events:
            return

        raw_data = cached_data
        if force or not cache_fresh:
            fetched = self._fetch_raw_json()
            if fetched is not None:
                raw_data = fetched
                self.last_fetch_ts = now
        else:
            self.last_fetch_ts = cache_mtime

        if raw_data:
            self.events = self._parse_and_group(raw_data)
            print(f"[News] Loaded {len(self.events)} scheduled USD event slots for this week.")

    def _parse_and_group(self, raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        r"""Filter to timestamped USD High/Medium/Low events and group by minute."""
        grouped: dict[int, dict[str, Any]] = {}

        for item in raw_items:
            if str(item.get("country", "")).upper() != "USD":
                continue

            impact = str(item.get("impact", "")).strip()
            if impact not in IMPACT_RANK:
                continue

            date_str = str(item.get("date", "")).strip()
            # Skip entries without a time component
            if "T" not in date_str:
                continue

            try:
                ts_utc = pd.Timestamp(date_str).tz_convert("UTC")
                ts_et = ts_utc.tz_convert("America/New_York")
            except Exception:
                continue

            # Ignore 00:00 ET placeholders (All-Day / Tentative items)
            if ts_et.hour == 0 and ts_et.minute == 0:
                continue

            # Bucket key = exact UTC epoch minute
            epoch_sec = int(ts_utc.timestamp())
            bucket_sec = (epoch_sec // 60) * 60
            title = str(item.get("title", "")).strip()
            if not title:
                continue

            if bucket_sec not in grouped:
                grouped[bucket_sec] = {
                    "id": f"usd_{bucket_sec}",
                    "epoch_sec": bucket_sec,
                    "epoch_ms": bucket_sec * 1000,
                    "time_et": ts_et.strftime("%H:%M ET"),
                    "day_time_et": ts_et.strftime("%a %H:%M ET"),
                    "impact": impact,
                    "color": IMPACT_COLOR[impact],
                    "rank": IMPACT_RANK[impact],
                    "titles": [abbreviate_title(title)],
                    "full_titles": [title],
                }
            else:
                g = grouped[bucket_sec]
                g["titles"].append(abbreviate_title(title))
                g["full_titles"].append(title)
                if IMPACT_RANK[impact] > g["rank"]:
                    g["impact"] = impact
                    g["color"] = IMPACT_COLOR[impact]
                    g["rank"] = IMPACT_RANK[impact]

        result = []
        for bsec in sorted(grouped.keys()):
            g = grouped[bsec]
            g["summary"] = " + ".join(g["titles"])
            result.append(g)
        return result

    def is_in_blackout(self, ref_ts: pd.Timestamp | None = None) -> tuple[bool, dict[str, Any] | None]:
        r"""
        Return `(True, event_dict)` if `ref_ts` (or current UTC time) falls
        inside `[event - 3m, event + 2m]` for any scheduled USD event.
        """
        self.refresh(force=False)
        now_sec = (
            float(ref_ts.tz_convert("UTC").timestamp())
            if ref_ts is not None
            else datetime.now(timezone.utc).timestamp()
        )
        matches = []
        for ev in self.events:
            delta = ev["epoch_sec"] - now_sec
            if -POST_CLEAR_SEC <= delta <= PRE_WARN_SEC:
                matches.append(ev)

        if not matches:
            return False, None
        # Highest impact wins if two adjacent-minute slots overlap
        matches.sort(key=lambda e: (-e["rank"], abs(e["epoch_sec"] - now_sec)))
        return True, matches[0]

    def get_schedule_payload(self) -> dict[str, Any]:
        r"""Return compact weekly USD schedule for the browser's 1-second timer."""
        self.refresh(force=False)
        return {
            "pre_warn_sec": PRE_WARN_SEC,
            "post_clear_sec": POST_CLEAR_SEC,
            "events": self.events,
        }