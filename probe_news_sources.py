r"""
Feruza Phase 7 — Free Zero-Signup Breaking News Endpoint Probe
==============================================================

Tests Tier 1 (Gov RSS), Tier 2 (Zero-Signup Squawk RSS & t.me/s/), and Tier 3
(Media RSS + Finviz HTML) concurrently using only Python stdlib. Reports HTTP
status, latency (ms), item count, freshness of newest headline, and sample text.

Usage:
  python probe_news_sources.py
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import html
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

SOURCES = [
    # Tier 1: Official Gov / Central Bank RSS
    ("T1_Gov", "Fed_All", "rss", "https://www.federalreserve.gov/feeds/press_all.xml"),
    ("T1_Gov", "Fed_Monetary", "rss", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("T1_Gov", "BLS_Latest", "rss", "https://www.bls.gov/feed/bls_latest.rss"),
    ("T1_Gov", "BLS_CPI", "rss", "https://www.bls.gov/feed/cpi_latest.rss"),
    ("T1_Gov", "BLS_PPI", "rss", "https://www.bls.gov/feed/ppi_latest.rss"),
    # Tier 2: Zero-Signup Squawk / Wire Relays
    ("T2_Squawk", "FinancialJuice_RSS", "rss", "https://www.financialjuice.com/feed.ashx?xy=rss"),
    ("T2_Squawk", "TG_WalterBloomberg", "tg_web", "https://t.me/s/WalterBloomberg"),
    ("T2_Squawk", "TG_FirstSquawk", "tg_web", "https://t.me/s/FirstSquawk"),
    # Tier 3: Financial Media RSS & Finviz
    ("T3_Media", "Bloomberg_Markets", "rss", "https://feeds.bloomberg.com/markets/news.rss"),
    ("T3_Media", "Bloomberg_Econ", "rss", "https://feeds.bloomberg.com/economics/news.rss"),
    ("T3_Media", "WSJ_Markets", "rss", "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain"),
    ("T3_Media", "WSJ_Economy", "rss", "https://feeds.content.dowjones.io/public/rss/socialeconomyfeed"),
    ("T3_Media", "WSJ_World", "rss", "https://feeds.content.dowjones.io/public/rss/RSSWorldNews"),
    ("T3_Media", "MarketWatch_RT", "rss", "https://feeds.marketwatch.com/marketwatch/realtimeheadlines"),
    ("T3_Media", "MarketWatch_Pulse", "rss", "https://feeds.marketwatch.com/marketwatch/marketpulse"),
    ("T3_Media", "MarketWatch_Bull", "rss", "https://feeds.marketwatch.com/marketwatch/bulletins"),
    ("T3_Media", "CNBC_Markets", "rss", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10001147"),
    ("T3_Media", "IBD_Main", "rss", "https://www.investors.com/feed/"),
    ("T3_Media", "Finviz_News", "finviz", "https://finviz.com/news.ashx"),
]


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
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
        return None


def _clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_rss(body: bytes) -> list[tuple[datetime | None, str]]:
    root = ET.fromstring(body)
    items = []
    # Standard RSS <item>
    for el in root.findall(".//item"):
        title = _clean_text(el.findtext("title") or "")
        pub = el.findtext("pubDate") or el.findtext("{http://purl.org/dc/elements/1.1/}date")
        if title:
            items.append((_parse_ts(pub), title))
    # Atom <entry>
    if not items:
        ns = "{http://www.w3.org/2005/Atom}"
        for el in root.findall(f".//{ns}entry"):
            title = _clean_text(el.findtext(f"{ns}title") or "")
            pub = el.findtext(f"{ns}updated") or el.findtext(f"{ns}published")
            if title:
                items.append((_parse_ts(pub), title))
    return items


def _parse_tg_web(body: bytes) -> list[tuple[datetime | None, str]]:
    text = body.decode("utf-8", errors="ignore")
    # Pair message text blocks with their <time datetime="...">
    blocks = text.split('class="tgme_widget_message_wrap')
    items = []
    for blk in blocks[1:]:
        m_txt = re.search(r'class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', blk, re.S)
        m_ts = re.search(r'<time[^>]+datetime="([^"]+)"', blk)
        if m_txt:
            headline = _clean_text(m_txt.group(1))
            if headline:
                items.append((_parse_ts(m_ts.group(1) if m_ts else None), headline))
    return list(reversed(items))


def _parse_finviz(body: bytes) -> list[tuple[datetime | None, str]]:
    text = body.decode("utf-8", errors="ignore")
    matches = re.findall(r'class="nn-tab-link"[^>]*>(.*?)</a>', text, re.S)
    return [(None, _clean_text(m)) for m in matches if _clean_text(m)]


def probe_one(tier: str, name: str, kind: str, url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status = resp.status
            body = resp.read()
        ms = int((time.perf_counter() - t0) * 1000)

        if kind == "rss":
            items = _parse_rss(body)
        elif kind == "tg_web":
            items = _parse_tg_web(body)
        else:
            items = _parse_finviz(body)

        now = datetime.now(timezone.utc)
        dated = [x for x in items if x[0] is not None]
        if dated:
            dated.sort(key=lambda x: x[0], reverse=True)
            newest_dt, newest_title = dated[0]
            age_min = round((now - newest_dt).total_seconds() / 60.0, 1)
            age_str = f"{age_min:6.1f}m"
        elif items:
            newest_title = items[0][1]
            age_str = "   n/a "
        else:
            newest_title = "(0 items parsed)"
            age_str = "   n/a "

        return {
            "tier": tier, "name": name, "status": str(status),
            "ms": ms, "count": len(items), "age": age_str,
            "sample": newest_title[:78],
        }
    except urllib.error.HTTPError as e:
        return {
            "tier": tier, "name": name, "status": f"HTTP {e.code}",
            "ms": int((time.perf_counter() - t0) * 1000), "count": 0,
            "age": "   err ", "sample": str(e.reason)[:78],
        }
    except Exception as e:
        return {
            "tier": tier, "name": name, "status": "ERR",
            "ms": int((time.perf_counter() - t0) * 1000), "count": 0,
            "age": "   err ", "sample": f"{type(e).__name__}: {e}"[:78],
        }


def main() -> None:
    print(f"Probing {len(SOURCES)} free zero-signup news endpoints...\n")
    results = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(probe_one, *s) for s in SOURCES]
        for fut in as_completed(futs):
            results.append(fut.result())

    order = {s[1]: i for i, s in enumerate(SOURCES)}
    results.sort(key=lambda r: order[r["name"]])

    hdr = f"{'Tier':<10} {'Source':<20} {'Status':<9} {'ms':>5} {'Items':>5} {'Newest':>8}  Latest Headline"
    print(hdr)
    print("-" * len(hdr) + "-" * 50)
    for r in results:
        print(f"{r['tier']:<10} {r['name']:<20} {r['status']:<9} {r['ms']:>5} {r['count']:>5} {r['age']:>8}  {r['sample']}")


if __name__ == "__main__":
    main()