# market_scanner.py
"""
MarketScanner - fetches and filters markets created by a specific creator (e.g. MikhailTal).
Requires utils.ManifoldAPI or similar API wrapper to perform HTTP requests.
"""

from typing import List, Dict, Optional
from datetime import datetime, timezone

# Try to import the API wrapper from utils.py
try:
    from utils import ManifoldAPI
except Exception:
    ManifoldAPI = None  # We'll error later if not found


class MarketScanner:
    def __init__(self, api: Optional[ManifoldAPI] = None, creator: str = "MikhailTal"):
        """
        api: instance of ManifoldAPI (from utils.py). If not supplied, MarketScanner will instantiate one
             using environment/config as handled in utils.
        creator: the manifold username of the market creator to watch
        """
        if api is None:
            if ManifoldAPI is None:
                raise RuntimeError("ManifoldAPI not found: please ensure utils.py defines ManifoldAPI")
            self.api = ManifoldAPI()  # uses config.json internally
        else:
            self.api = api
        self.creator = creator

    def get_markets(self) -> List[Dict]:
        """
        Return a list of market dicts created by self.creator, filtered to:
          - unresolved markets
          - binary/yes-no style markets (if identifiable)
        Each market dict will have at least: id, title/question, url, createdTime, resolutionTime (if any)
        """
        try:
            raw = self.api.fetch_markets_by_creator(self.creator)
        except Exception as e:
            print("Error fetching markets:", e)
            return []

        # Filter and normalize
        markets = []
        for r in raw:
            # Skip resolved markets if 'resolved' field exists
            resolved = r.get("resolved", False) or r.get("isResolved", False)
            if resolved:
                continue

            # Try to determine if it's a binary/yes-no market
            # Manifold market types may vary; we'll include all and let trader decide if not binary
            market = {
                "id": r.get("id") or r.get("_id") or r.get("slug") or r.get("url", ""),
                "question": r.get("question") or r.get("title") or r.get("name") or r.get("text", ""),
                "url": r.get("url") or f"https://manifold.markets/{self.creator}/{r.get('slug','')}",
                "createdTime": r.get("createdTime"),
                "resolution": r.get("resolution"),
                "raw": r,
            }
            markets.append(market)
        # Optionally sort by recency (newest first)
        markets.sort(key=lambda m: m.get("createdTime") or 0, reverse=True)
        return markets

    def get_active_binary_markets(self) -> List[Dict]:
        """
        Convenience method: attempt to filter markets that look binary.
        This is heuristic: check if market has 'outcomes' or if question contains 'yes' or 'no'.
        """
        all_markets = self.get_markets()
        binaries = []
        for m in all_markets:
            q = (m.get("question") or "").lower()
            raw = m.get("raw", {})
            outcomes = raw.get("outcomes") or raw.get("answers") or []
            # Heuristics: outcomes length == 2 or question contains "yes" / "no" or "will" (binary phrasing)
            if isinstance(outcomes, list) and len(outcomes) == 2:
                binaries.append(m)
            elif "yes" in q or "no" in q or q.strip().startswith("will ") or "will " in q:
                binaries.append(m)
            else:
                # include but mark as unsure (trader can ignore)
                # skip if clearly multi-answer
                if isinstance(outcomes, list) and len(outcomes) > 2:
                    continue
                binaries.append(m)
        return binaries


# Quick test when run directly
if __name__ == "__main__":
    try:
        scanner = MarketScanner()
        mks = scanner.get_active_binary_markets()
        print(f"Found {len(mks)} candidate markets for creator {scanner.creator}")
        for mm in mks[:10]:
            print("-", mm["id"], "|", (mm["question"] or "")[:120])
    except Exception as e:
        print("MarketScanner quick test failed:", e)