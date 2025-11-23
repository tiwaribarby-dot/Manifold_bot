# utils.py
"""
Utility functions and Manifold API wrapper used by the bot.
- Provides a light ManifoldAPI class for reading markets.
- Implements place_order in 'paper' mode (simulated) by default.
- If manifoldbot package is installed and API key provided, can try to place live orders.
- Implements simple logging to trades.csv
"""

import os
import json
import time
from typing import List, Dict, Optional
import csv
from datetime import datetime

import requests

# Try to import manifoldbot for live writes (optional)
try:
    import manifoldbot  # type: ignore
    HAVE_MANIFOLDBOT = True
except Exception:
    HAVE_MANIFOLDBOT = False

# Load config.json by default if present
CONFIG_PATH = os.environ.get("MANIFOLD_BOT_CONFIG", "config.json")
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        CONFIG = json.load(f)
else:
    CONFIG = {}

MANIFOLD_API_KEY = CONFIG.get("MANIFOLD_API_KEY", "")
BOT_USERNAME = CONFIG.get("BOT_USERNAME", "MikhailBot")
TRADING_MODE = CONFIG.get("TRADING_MODE", "paper")  # "paper" or "live"

# public manifold API base (read-only)
MANIFOLD_API_BASE = "https://manifold.markets"

# ======= Utilities =======


class ManifoldAPI:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or MANIFOLD_API_KEY
        self.session = requests.Session()
        # Helpful headers (read-only endpoints mostly don't require auth)
        self.session.headers.update({"User-Agent": f"mikhail-bot/1.0 ({BOT_USERNAME})"})

    def fetch_markets_by_creator(self, creator: str, limit: int = 100) -> List[Dict]:
        """
        Fetch list of markets created by `creator` using public manifold endpoints.
        We will query the search endpoint for creator:username.
        Fallback: call /api/v0/markets?creator=xxx (if available).
        """
        try:
            # Use search endpoint which supports creator:username queries
            q = f"creator:{creator}"
            url = f"{MANIFOLD_API_BASE}/api/v0/search"
            params = {"q": q, "limit": limit}
            resp = self.session.get(url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            # 'rows' or direct list depending on API response
            if isinstance(data, dict) and "rows" in data:
                rows = data["rows"]
            elif isinstance(data, list):
                rows = data
            else:
                rows = data.get("rows", [])
            return rows
        except Exception as e:
            # Last resort: try markets endpoint (may not support creator param)
            try:
                url = f"{MANIFOLD_API_BASE}/api/v0/markets"
                resp = self.session.get(url, timeout=15)
                resp.raise_for_status()
                all_markets = resp.json()
                # filter locally by creator field if present
                filtered = [m for m in all_markets if (m.get("creatorUsername") == creator or m.get("creator") == creator)]
                return filtered
            except Exception as ee:
                print("fetch_markets_by_creator error:", e, " / fallback error:", ee)
                return []

    def get_market(self, market_id_or_slug: str) -> Optional[Dict]:
        """Fetch single market by id or slug."""
        try:
            # Some markets use slug like 'username/slug' or id
            if "/" in market_id_or_slug:
                # slug form - use site URL
                slug = market_id_or_slug.split("/")[-1]
                url = f"{MANIFOLD_API_BASE}/api/v0/markets/{slug}"
            else:
                url = f"{MANIFOLD_API_BASE}/api/v0/market/{market_id_or_slug}"
            resp = self.session.get(url, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except Exception:
            # try alternative endpoint
            try:
                url = f"{MANIFOLD_API_BASE}/api/v0/markets/{market_id_or_slug}"
                resp = self.session.get(url, timeout=10)
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                print("get_market failed:", e)
                return None

    def get_latest_prob(self, market: Dict) -> Optional[float]:
        """
        Compute a current implied probability for YES if possible.
        Many markets expose 'probability' or 'mechanism' fields; otherwise try to derive from 'answers' or 'contractType'.
        """
        try:
            # Many APIs return 'probability' as 0..1 or 0..100
            p = market.get("probability") or market.get("prob") or market.get("price")
            if p is None:
                # fallback: if 'outcomes' or 'answers' present, find YES outcome prob
                outcomes = market.get("outcomes") or market.get("answers") or []
                if isinstance(outcomes, list) and len(outcomes) >= 2:
                    # try to find outcome labeled 'YES' or first outcome prob
                    for o in outcomes:
                        if isinstance(o, dict) and ("name" in o and o["name"].lower() == "yes"):
                            return float(o.get("probability") or o.get("prob") or o.get("price") or 0.0)
                    # else take probability of first outcome
                    first = outcomes[0]
                    if isinstance(first, dict):
                        return float(first.get("probability") or first.get("prob") or first.get("price") or 0.0)
            else:
                p = float(p)
                if p > 1:
                    # if percent-like (0..100)
                    p = p / 100.0
                return max(0.0, min(1.0, p))
        except Exception:
            pass
        return None


# High-level helper functions that trader.py expects
def fetch_markets_by_creator(creator: str) -> List[Dict]:
    api = ManifoldAPI()
    return api.fetch_markets_by_creator(creator)


def get_market_current_prob(market_id: str) -> Optional[float]:
    api = ManifoldAPI()
    m = api.get_market(market_id)
    if not m:
        return None
    return api.get_latest_prob(m)


def get_recent_market_probs(market_id: str, n: int = 16) -> List[float]:
    """
    Try to return a short historical series of implied probabilities.
    Manifold does not provide long historical snapshots publicly; we'll synthesise by calling the market endpoint
    and returning repeated current probability if history not available.
    """
    api = ManifoldAPI()
    m = api.get_market(market_id)
    if not m:
        return []
    cur = api.get_latest_prob(m)
    # Some markets include a 'probabilityHistory' or 'priceHistory' — if present, use it
    history = m.get("probabilityHistory") or m.get("priceHistory") or m.get("prices") or m.get("probabilitySeries")
    if isinstance(history, list) and len(history) >= n:
        # map to floats 0..1
        probs = []
        for v in history[-n:]:
            try:
                vt = float(v)
                if vt > 1:
                    vt = vt / 100.0
                probs.append(max(0.0, min(1.0, vt)))
            except Exception:
                continue
        if probs:
            return probs
    # Fallback: return list repeating current prob
    if cur is None:
        return []
    return [cur] * max(1, n)


# ========== Trading helpers: place_order (paper & optional live) ==========
TRADE_LOG = CONFIG.get("TRADE_LOG", "trades.csv")


def place_order(market_id: str, outcome: str, amount: float, reason: str = "") -> Dict:
    """
    Place an order. Default mode is 'paper' which simulates an order and returns a receipt dict.
    If TRADING_MODE == 'live' and manifoldbot is installed, attempt to place a live order via manifoldbot writer.
    """
    mode = TRADING_MODE.lower()
    ts = time.time()

    if mode == "paper" or not HAVE_MANIFOLDBOT:
        # simulated receipt
        receipt = {
            "market_id": market_id,
            "outcome": outcome,
            "size": amount,
            "mode": "paper",
            "reason": reason,
            "timestamp": ts,
            "status": "simulated",
        }
        # append to local log
        log_trade({
            "timestamp": datetime.utcfromtimestamp(ts).isoformat() + "Z",
            "market_id": market_id,
            "outcome": outcome,
            "size": amount,
            "mode": "paper",
            "reason": reason,
        })
        return receipt

    # live mode with manifoldbot if available
    if HAVE_MANIFOLDBOT:
        # NOTE: manifoldbot usage depends on that package's API; implement best-effort call.
        try:
            # This is a suggested pattern; adjust as manifoldbot exposes.
            # Example: writer = manifoldbot.manifold.basic_writer.BasicWriter(api_key=self.api_key)
            writer = manifoldbot.manifold.basic_writer.BasicWriter(api_key=MANIFOLD_API_KEY)
            # The writer function signature may vary; consult manifoldbot docs if needed.
            r = writer.place_order(market_id=market_id, outcome=outcome, amount=amount)
            receipt = {"market_id": market_id, "outcome": outcome, "size": amount, "mode": "live", "status": "sent", "raw": r}
            log_trade({
                "timestamp": datetime.utcfromtimestamp(ts).isoformat() + "Z",
                "market_id": market_id,
                "outcome": outcome,
                "size": amount,
                "mode": "live",
                "reason": reason,
            })
            return receipt
        except Exception as e:
            # fallback to paper mode if live failed
            print("Live order failed (falling back to simulated):", e)
            receipt = {
                "market_id": market_id,
                "outcome": outcome,
                "size": amount,
                "mode": "paper_fallback",
                "reason": reason,
                "timestamp": ts,
                "status": "simulated_fallback",
                "error": str(e),
            }
            log_trade({
                "timestamp": datetime.utcfromtimestamp(ts).isoformat() + "Z",
                "market_id": market_id,
                "outcome": outcome,
                "size": amount,
                "mode": "paper_fallback",
                "reason": reason,
            })
            return receipt

    # default fallback:
    return {
        "market_id": market_id,
        "outcome": outcome,
        "size": amount,
        "mode": "unknown",
        "status": "failed",
    }


def log_trade(trade: Dict):
    """
    Append trade record to TRADE_LOG CSV.
    """
    header = ["timestamp", "market_id", "outcome", "size", "mode", "reason"]
    file_exists = os.path.exists(TRADE_LOG)
    try:
        with open(TRADE_LOG, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(header)
            row = [
                trade.get("timestamp", datetime.utcnow().isoformat() + "Z"),
                trade.get("market_id", trade.get("market_id")),
                trade.get("outcome", trade.get("outcome")),
                trade.get("size", trade.get("size")),
                trade.get("mode", trade.get("mode", TRADING_MODE)),
                trade.get("reason", trade.get("reason", "")),
            ]
            writer.writerow(row)
    except Exception as e:
        print("Failed to write trade log:", e)