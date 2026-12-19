r"""
Feruza Phase 7 — Free Zero-Signup Breaking News Wire & Macro Evaluator (Option A)
=================================================================================

Features:
  * Async two-tier RSS polling using ETag / If-Modified-Since (304 Not Modified):
      - Fast Tier (8s):  FinancialJuice RSS, MarketWatch Bulletins, Fed All & Monetary
      - Context (45s):   Bloomberg Markets/Econ, WSJ Markets/Econ/World, CNBC, IBD
  * Near-duplicate clustering (10m window) with live corroboration counts (x2, x3...).
  * Deterministic <1ms macro-polarity evaluator (`score_headline`) tailored for NQ.
  * Toggleable 2-minute Feruza alert pause on fresh CRITICAL headlines (startup
    backfill populates the feed without triggering chimes or pauses).
  * Appends evaluated headlines to `data/breaking_news_log.jsonl` for later audit.
"""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
from pathlib import Path
import re
import time
from typing import Any, Awaitable, Callable
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# (name, tier, poll_interval_sec, url)
FEEDS: list[tuple[str, str, int, str]] = [
    ("FinancialJuice", "FAST", 8, "https://www.financialjuice.com/feed.ashx?xy=rss"),
    ("MarketWatch", "FAST", 10, "https://feeds.marketwatch.com/marketwatch/bulletins"),
    ("Fed_All", "FAST", 10, "https://www.federalreserve.gov/feeds/press_all.xml"),
    ("Fed_FOMC", "FAST", 10, "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("Bloomberg_Mkts", "CTX", 45, "https://feeds.bloomberg.com/markets/news.rss"),
    ("Bloomberg_Econ", "CTX", 45, "https://feeds.bloomberg.com/economics/news.rss"),
    ("WSJ_Markets", "CTX", 45, "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain"),
    ("WSJ_Economy", "CTX", 45, "https://feeds.content.dowjones.io/public/rss/socialeconomyfeed"),
    ("WSJ_World", "CTX", 45, "https://feeds.content.dowjones.io/public/rss/RSSWorldNews"),
    ("CNBC_Top", "CTX", 45, "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("CNBC_Finance", "CTX", 45, "https://www.cnbc.com/id/10000664/device/rss/rss.html"),
    ("IBD", "CTX", 60, "https://www.investors.com/feed/"),
]

STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "will", "have", "says",
    "said", "after", "over", "into", "about", "more", "than", "are", "was", "were",
    "has", "had", "not", "but", "its", "new", "out", "amid", "says", "report",
}

# --- Deterministic NQ Macro-Polarity Rule Tables ---
RE_FOMC = re.compile(
    r"\b(fomc|federal reserve|fed\b|powell|waller|williams|jefferson|bowman|bostic|goolsbee|rate cut|rate hike|interest rate|dot plot|beige book|quantitative tightening)\b",
    re.I,
)
RE_INFL_JOBS = re.compile(
    r"\b(cpi|core cpi|ppi|core ppi|pce|core pce|nonfarm|payrolls|nfp|unemployment|jobless claims|jolts|gdp|retail sales|ism manufacturing|ism services|consumer sentiment)\b",
    re.I,
)
RE_TARIFF_GEO = re.compile(
    r"\b(tariff|tariffs|trade war|export control|chip ban|sanction|sanctions|retaliat|missile|airstrike|invasion|ceasefire|nuclear|strait of hormuz|taiwan|shutdown|debt ceiling)\b",
    re.I,
)
RE_MAG7_SEMI = re.compile(
    r"\b(nvidia|nvda|apple|aapl|microsoft|msft|amazon|amzn|meta\b|alphabet|googl|tesla|tsla|broadcom|avgo|amd\b|tsmc|asml|semiconductor|ai chip|openai|anthropic)\b",
    re.I,
)
RE_RATES = re.compile(
    r"\b(treasury|10-year|10y|2-year|2y|yield|yields|bond auction|30-year|tail|bid-to-cover|boj|bank of japan|ecb|boe|pboc|yen intervention)\b",
    re.I,
)
RE_OIL = re.compile(
    r"\b(opec|crude|wti|brent|oil price|strategic petroleum|spr release)\b",
    re.I,
)

# Critical escalation triggers (instant NQ volatility catalysts)
RE_CRIT_SHOCK = re.compile(
    r"\b(fomc statement|emergency|unscheduled|surprise|breaking:|flash:|halts|circuit breaker|rate cut|rate hike|announces tariff|imposes tariff|new tariffs|export ban|airstrike|missile strike|bank failure|default)\b",
    re.I,
)
RE_DATA_RELEASE = re.compile(
    r"\b(actual|est\.|exp\.|consensus|forecast|vs\.?\s*-?\d|y/y|m/m|bps)\b",
    re.I,
)

# Directional polarity cues
RE_HOT_HAWKISH = re.compile(
    r"\b(hotter|above est|above forecast|beats est|higher than expected|accelerates|surges|jumps|hawkish|hike|higher for longer|no rush to cut|sticky inflation|yields spike|yields surge|tail|weak auction|tariff|tariffs|export curb|export ban|sanction|smuggling|misses|cuts guidance|downgrade|warns|probe|antitrust|subpoena|lawsuit|attack|strike)\b",
    re.I,
)
RE_COOL_DOVISH = re.compile(
    r"\b(cooler|below est|below forecast|lower than expected|slows|eases|cools|dovish|rate cut|cuts rates|pause|yields fall|yields drop|strong auction|tariff pause|tariff exemption|trade deal|ceasefire|beats|raises guidance|upgrade|blowout|record revenue|approved)\b",
    re.I,
)
RE_TWO_WAY = re.compile(
    r"\b(fomc statement|powell speaks|powell:|mixed|split|volatile|whipsaw|emergency|unscheduled|revisions)\b",
    re.I,
)


def _clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(FinancialJuice:\s*)", "", text, flags=re.I)
    return text.strip()


def _parse_ts(raw: str | None) -> datetime:
    if raw:
        raw = raw.strip()
        try:
            dt = parsedate_to_datetime(raw)
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            pass
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return datetime.now(timezone.utc)


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def score_headline(title: str, source: str) -> dict[str, Any]:
    r"""
    Deterministic Option A macro-polarity evaluator for NQ futures (<1 ms).
    Clean interface so an optional FinBERT tie-breaker can plug in later.
    """
    t = title.strip()
    cats: list[str] = []
    if RE_FOMC.search(t):
        cats.append("FOMC / FED")
    if RE_INFL_JOBS.search(t):
        cats.append("INFLATION / JOBS")
    if RE_TARIFF_GEO.search(t):
        cats.append("TARIFF / GEO")
    if RE_MAG7_SEMI.search(t):
        cats.append("MAG-7 / SEMIS")
    if RE_RATES.search(t):
        cats.append("RATES")
    if RE_OIL.search(t):
        cats.append("ENERGY")

    if not cats:
        # Keep fast squawk wire items as LOW/MEDIUM context; ignore off-topic articles
        if source in ("FinancialJuice", "MarketWatch"):
            return {"category": "MARKET", "impact": "LOW", "bias": "NEUTRAL", "keep": True}
        return {"category": "OTHER", "impact": "LOW", "bias": "NEUTRAL", "keep": False}

    primary_cat = cats[0]

    # Impact tier
    is_gov = source in ("Fed_All", "Fed_FOMC")
    has_shock = bool(RE_CRIT_SHOCK.search(t))
    has_data = bool(RE_DATA_RELEASE.search(t))

    if is_gov and ("FOMC / FED" in cats):
        impact = "CRITICAL"
    elif has_shock and primary_cat in ("FOMC / FED", "INFLATION / JOBS", "TARIFF / GEO"):
        impact = "CRITICAL"
    elif has_data and primary_cat == "INFLATION / JOBS":
        impact = "CRITICAL"
    elif primary_cat in ("FOMC / FED", "INFLATION / JOBS", "TARIFF / GEO", "MAG-7 / SEMIS"):
        impact = "HIGH" if (source in ("FinancialJuice", "MarketWatch") or has_shock) else "MEDIUM"
    else:
        impact = "MEDIUM"

    # NQ Bias polarity (macro-aware: hot inflation/hawkish/tariffs = BEARISH NQ)
    hot_hits = len(RE_HOT_HAWKISH.findall(t))
    cool_hits = len(RE_COOL_DOVISH.findall(t))

    if RE_TWO_WAY.search(t) or (hot_hits > 0 and cool_hits > 0):
        bias = "TWO-WAY VOL"
    elif primary_cat == "MAG-7 / SEMIS":
        # For Mag-7/Semis, "beats/surges/raises" is bullish; "misses/ban/curb/probe" is bearish
        bear_m7 = bool(re.search(r"\b(miss|misses|cuts guidance|downgrade|warns|ban|curb|smuggling|probe|lawsuit|sinks|drops|falls|plunge)\b", t, re.I))
        bull_m7 = bool(re.search(r"\b(beat|beats|raises guidance|upgrade|record|surges|jumps|rallies|deal|approved)\b", t, re.I))
        if bear_m7 and not bull_m7:
            bias = "BEARISH NQ"
        elif bull_m7 and not bear_m7:
            bias = "BULLISH NQ"
        else:
            bias = "NEUTRAL"
    else:
        if hot_hits > cool_hits:
            bias = "BEARISH NQ"
        elif cool_hits > hot_hits:
            bias = "BULLISH NQ"
        elif impact == "CRITICAL":
            bias = "TWO-WAY VOL"
        else:
            bias = "NEUTRAL"

    return {"category": primary_cat, "impact": impact, "bias": bias, "keep": True}


class BreakingNewsWire:
    r"""Async zero-signup breaking news poller, deduplicator, and CRITICAL pause manager."""

    def __init__(
        self,
        log_path: Path,
        broadcast_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        pause_seconds: int = 120,
        auto_pause_enabled: bool = False,
    ):
        self.log_path = log_path
        self.broadcast_cb = broadcast_cb
        self.pause_seconds = pause_seconds

        self.auto_pause_enabled: bool = bool(auto_pause_enabled)
        self.pause_until_epoch: float = 0.0
        self.pause_headline: str = ""
        self.pause_category: str = ""

        self.items: deque[dict[str, Any]] = deque(maxlen=80)
        self._seen_keys: set[str] = set()
        self._http_cache: dict[str, dict[str, str]] = {}
        self._last_polled: dict[str, float] = {}
        self._executor = ThreadPoolExecutor(max_workers=6)
        self._bootstrapped = False
        self._running = False

    def set_auto_pause(self, enabled: bool) -> dict[str, Any]:
        self.auto_pause_enabled = bool(enabled)
        if not self.auto_pause_enabled:
            self.pause_until_epoch = 0.0
            self.pause_headline = ""
            self.pause_category = ""
        return self.get_pause_state()

    def clear_active_pause(self) -> dict[str, Any]:
        self.pause_until_epoch = 0.0
        self.pause_headline = ""
        self.pause_category = ""
        return self.get_pause_state()

    def get_pause_state(self) -> dict[str, Any]:
        now = time.time()
        rem = max(0, int(round(self.pause_until_epoch - now)))
        active = self.auto_pause_enabled and rem > 0
        return {
            "auto_pause_enabled": self.auto_pause_enabled,
            "paused": active,
            "remaining_sec": rem if active else 0,
            "headline": self.pause_headline if active else "",
            "category": self.pause_category if active else "",
        }

    def is_paused(self) -> tuple[bool, dict[str, Any] | None]:
        st = self.get_pause_state()
        if st["paused"]:
            return True, st
        return False, None

    def get_payload(self) -> dict[str, Any]:
        return {
            "items": [self._public_item(it) for it in list(self.items)[:40]],
            "pause": self.get_pause_state(),
        }
    
    def _fetch_feed_sync(self, name: str, url: str) -> list[tuple[datetime, str, str]]:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/xml, text/xml, */*"}
        cache = self._http_cache.get(name, {})
        if "etag" in cache:
            headers["If-None-Match"] = cache["etag"]
        if "last_mod" in cache:
            headers["If-Modified-Since"] = cache["last_mod"]

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.headers.get("ETag"):
                    cache["etag"] = resp.headers["ETag"]
                if resp.headers.get("Last-Modified"):
                    cache["last_mod"] = resp.headers["Last-Modified"]
                self._http_cache[name] = cache
                body = resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 304:
                return []
            return []
        except Exception:
            return []

        try:
            root = ET.fromstring(body)
        except Exception:
            return []

        parsed: list[tuple[datetime, str, str]] = []
        for el in root.findall(".//item"):
            title = _clean_text(el.findtext("title") or "")
            link = (el.findtext("link") or "").strip()
            pub = el.findtext("pubDate") or el.findtext("{http://purl.org/dc/elements/1.1/}date")
            if title:
                parsed.append((_parse_ts(pub), title, link))

        if not parsed:
            ns = "{http://www.w3.org/2005/Atom}"
            for el in root.findall(f".//{ns}entry"):
                title = _clean_text(el.findtext(f"{ns}title") or "")
                link_el = el.find(f"{ns}link")
                link = link_el.attrib.get("href", "") if link_el is not None else ""
                pub = el.findtext(f"{ns}updated") or el.findtext(f"{ns}published")
                if title:
                    parsed.append((_parse_ts(pub), title, link))

        return parsed[:25]

    def _find_duplicate(self, tokens: set[str], pub_epoch: float) -> dict[str, Any] | None:
        if len(tokens) < 3:
            return None
        for existing in self.items:
            if abs(pub_epoch - existing["_pub_epoch"]) > 600:
                continue
            ex_toks = existing["_tokens"]
            inter = len(tokens & ex_toks)
            union = len(tokens | ex_toks)
            if union > 0 and (inter / union >= 0.45 or inter >= 4):
                return existing
        return None

    def _log_item(self, item: dict[str, Any]) -> None:
        try:
            rec = {k: v for k, v in item.items() if not k.startswith("_")}
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _public_item(self, item: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in item.items() if not k.startswith("_")}

    async def poll_once(self, force_all: bool = False) -> list[dict[str, Any]]:
        now = time.time()
        due = [
            (name, tier, interval, url)
            for name, tier, interval, url in FEEDS
            if force_all or (now - self._last_polled.get(name, 0.0) >= interval)
        ]
        if not due:
            return []

        loop = asyncio.get_running_loop()
        tasks = []
        for name, _, _, url in due:
            self._last_polled[name] = now
            tasks.append(loop.run_in_executor(self._executor, self._fetch_feed_sync, name, url))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        new_events: list[dict[str, Any]] = []

        for (name, _, _, _), res in zip(due, results):
            if not isinstance(res, list):
                continue
            for pub_dt, title, link in res:
                key = hashlib.md5(f"{name}|{title.lower()}".encode("utf-8")).hexdigest()
                if key in self._seen_keys:
                    continue
                self._seen_keys.add(key)

                ev = score_headline(title, name)
                if not ev["keep"]:
                    continue

                pub_epoch = pub_dt.timestamp()
                tokens = _tokenize(title)
                dup = self._find_duplicate(tokens, pub_epoch)
                if dup is not None:
                    if name not in dup["sources"]:
                        dup["sources"].append(name)
                        dup["corroboration"] = len(dup["sources"])
                        # Escalate MEDIUM -> HIGH if corroborated by 2+ independent outlets
                        if dup["impact"] == "MEDIUM" and dup["corroboration"] >= 2:
                            dup["impact"] = "HIGH"
                        new_events.append(self._public_item(dup))
                    continue

                pub_et = pub_dt.astimezone(ET_TZ)
                item = {
                    "id": key[:10],
                    "time_et": pub_et.strftime("%H:%M:%S"),
                    "iso_et": pub_et.isoformat(),
                    "title": title,
                    "link": link,
                    "sources": [name],
                    "corroboration": 1,
                    "category": ev["category"],
                    "impact": ev["impact"],
                    "bias": ev["bias"],
                    "is_live": self._bootstrapped,
                    "_pub_epoch": pub_epoch,
                    "_tokens": tokens,
                }
                self.items.appendleft(item)

                # Trigger 2-min CRITICAL pause ONLY on fresh live headlines (< 3 min old)
                age_sec = now - pub_epoch
                if self._bootstrapped and item["impact"] == "CRITICAL" and age_sec <= 180:
                    if self.auto_pause_enabled:
                        self.pause_until_epoch = max(self.pause_until_epoch, now + self.pause_seconds)
                        self.pause_headline = title
                        self.pause_category = item["category"]
                        print(f"[NewsWire] CRITICAL PAUSE ({self.pause_seconds}s): {title[:90]}")

                if self._bootstrapped:
                    self._log_item(item)
                    new_events.append(self._public_item(item))

        # Keep items sorted newest-first after bootstrap
        if not self._bootstrapped:
            sorted_items = sorted(self.items, key=lambda x: x["_pub_epoch"], reverse=True)
            self.items = deque(sorted_items[:80], maxlen=80)
            self._bootstrapped = True
            print(f"[NewsWire] Bootstrapped {len(self.items)} recent headlines across {len(FEEDS)} feeds.")

        return new_events

    async def run_loop(self) -> None:
        self._running = True
        await self.poll_once(force_all=True)
        if self.broadcast_cb is not None:
            await self.broadcast_cb({"type": "news_wire_sync", **self.get_payload()})

        while self._running:
            try:
                await asyncio.sleep(4.0)
                updates = await self.poll_once(force_all=False)
                if updates and self.broadcast_cb is not None:
                    await self.broadcast_cb({
                        "type": "news_wire_update",
                        "updates": updates,
                        "pause": self.get_pause_state(),
                    })
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[NewsWire] Poll error: {exc!r}")
                await asyncio.sleep(5.0)