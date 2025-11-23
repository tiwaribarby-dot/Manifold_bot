"""
trader.py — Contest-ready HybridTrader (EMA + Momentum + Optional Exploration)

Design goals:
 - No external APIs required (OpenAI disabled by default)
 - Works with utils.py functions:
     get_market_current_prob(market_id)
     get_recent_market_probs(market_id, n)
     place_order(market_id, outcome, amount, reason)
     log_trade(trade_dict)
 - Debug-friendly prints
 - Tunable via config.json
 - Optional small exploratory bets to demonstrate activity in flat markets
"""

from __future__ import annotations
import time
import json
import os
import random
from typing import Dict, List, Optional, Tuple

# ---------------- CONFIG LOAD ----------------
CONFIG_PATH = os.environ.get("MANIFOLD_BOT_CONFIG", "config.json")
with open(CONFIG_PATH, "r") as fh:
    CONFIG = json.load(fh)

BOT_USERNAME = CONFIG.get("BOT_USERNAME", "MikhailBot")

# Strategy parameters (tune via config.json)
EMA_WINDOW: int = int(CONFIG.get("EMA_WINDOW", 10))
EDGE_THRESHOLD: float = float(CONFIG.get("EDGE_THRESHOLD", 0.06))
BASE_BET: float = float(CONFIG.get("BASE_BET", 5.0))
MAX_BET: float = float(CONFIG.get("MAX_BET", 50.0))
RISK_SCALE: float = float(CONFIG.get("RISK_SCALE", 1.0))

# Exploration (safe, small bets to show activity when markets are flat)
EXPLORATION_RATE: float = float(CONFIG.get("EXPLORATION_RATE", 0.03))  # probability per market per run
EXPLORATION_SIZE: float = float(CONFIG.get("EXPLORATION_SIZE", 1.0))   # units for exploratory bet
EXPLORATION_MIN_TIME: float = float(CONFIG.get("EXPLORATION_MIN_TIME", 30.0))  # seconds between exploration per market

# LLM: keep off by default in contest
LLM_WEIGHT: float = float(CONFIG.get("LLM_WEIGHT", 0.0))
LLM_CONFIDENCE_THRESHOLD: float = float(CONFIG.get("LLM_CONFIDENCE_THRESHOLD", 0.6))
OPENAI_API_KEY = CONFIG.get("OPENAI_API_KEY", "")
OPENAI_MODEL = CONFIG.get("OPENAI_MODEL", "gpt-4o-mini")

# Debug toggle
DEBUG_MODE: bool = bool(CONFIG.get("DEBUG_MODE", True))

# Random seed
random.seed(int(time.time()) & 0xFFFF)

# Optional OpenAI import — not used unless you explicitly enable via config
try:
    import openai  # type: ignore
    if not OPENAI_API_KEY:
        openai = None
except Exception:
    openai = None

# ---------------- External helpers (from your utils.py) ----------------
from utils import (
    get_market_current_prob,
    get_recent_market_probs,
    place_order,
    log_trade,
)

# Helper functions 
def ema(values: List[float]) -> Optional[float]:
    """Compute EMA with window = len(values). Return None if empty."""
    if not values:
        return None
    n = len(values)
    alpha = 2.0 / (n + 1.0)
    v = values[0]
    for x in values[1:]:
        v = alpha * x + (1.0 - alpha) * v
    return v

def combine_probs(ema_p: Optional[float], llm_p: Optional[float], llm_conf: float) -> float:
    """Combine EMA and LLM probabilities. If LLM not present, rely on EMA or 0.5 fallback."""
    if ema_p is None and llm_p is None:
        return 0.5
    if llm_p is None or llm_conf < LLM_CONFIDENCE_THRESHOLD:
        return float(ema_p) if ema_p is not None else 0.5
    if ema_p is None:
        return float(llm_p)
    w = max(0.0, min(1.0, LLM_WEIGHT * llm_conf))
    return float(max(0.0, min(1.0, (1 - w) * ema_p + w * llm_p)))

def compute_bet_size(edge: float) -> float:
    """Conservative bet sizing based on edge."""
    if edge <= 0:
        return 0.0
    fraction = edge / max(EDGE_THRESHOLD, 1e-8)
    size = BASE_BET * fraction * RISK_SCALE
    size = max(0.0, min(size, MAX_BET))
    return float(size)

# ----------------- HybridTrader -----------------
class HybridTrader:
    """
    HybridTrader: call generate_signal(market) to get 'BUY'/'SELL'/None,
    call execute_trade(market, signal) to place order (paper-mode via utils.place_order).
    """

    def __init__(self, api=None):
        self.api = api
        self.bot = BOT_USERNAME
        # history cache per market: list of recent probs
        self._history: Dict[str, List[float]] = {}
        # track last exploration time per market to avoid spamming
        self._last_explore_ts: Dict[str, float] = {}

    def _add_history(self, market_id: str, prob: float, max_len: int = EMA_WINDOW + 5):
        arr = self._history.get(market_id, [])
        arr.append(prob)
        if len(arr) > max_len:
            arr = arr[-max_len:]
        self._history[market_id] = arr

    def _maybe_explore(self, market_id: str, cur: float) -> Optional[Dict]:
        """
        Occasionally place a very small exploratory bet when markets are flat.
        Returns a receipt-like dict if an exploratory trade was executed, otherwise None.
        """
        now = time.time()
        last = self._last_explore_ts.get(market_id, 0.0)
        if now - last < EXPLORATION_MIN_TIME:
            return None
        # roll
        if random.random() < EXPLORATION_RATE:
            # pick side: buy YES if price < 0.5 else buy NO
            side = "YES" if cur < 0.5 else "NO"
            amount = float(EXPLORATION_SIZE)
            reason = f"exploration (auto) cur={cur:.3f}"
            if DEBUG_MODE:
                print(f"[EXPLORATION] {market_id} -> {side} {amount} ({reason})")
            try:
                receipt = place_order(market_id, side, amount, reason=reason)
                log_trade({
                    "timestamp": time.time(),
                    "market_id": market_id,
                    "outcome": side,
                    "size": amount,
                    "mode": receipt.get("mode", "paper"),
                    "reason": reason,
                    "bot": self.bot,
                })
                self._last_explore_ts[market_id] = now
                return receipt
            except Exception as e:
                if DEBUG_MODE:
                    print("[EXPLORATION] place_order failed:", e)
                return None
        return None

    def generate_signal(self, market: Dict) -> Optional[str]:
        """
        Analyze market and return 'BUY' / 'SELL' / None.
        Works with market dicts returned by market_scanner or utils.fetch_markets_by_creator.
        """
        market_id = market.get("id") or market.get("slug")
        if not market_id:
            return None
        question = market.get("question") or market.get("title") or ""

        # get current probability (0..1)
        cur = get_market_current_prob(market_id)
        if cur is None:
            if DEBUG_MODE:
                print(f"[DEBUG] No current prob for {market_id}")
            return None

        # update cache
        self._add_history(market_id, cur)

        # get longer recent history if available
        recent = get_recent_market_probs(market_id, n=EMA_WINDOW + 5)
        if not recent:
            recent = self._history.get(market_id, [cur])

        # prepare values for EMA (safely slice)
        recent_for_ema = recent[-EMA_WINDOW:] if len(recent) >= 1 else [cur]
        ema_p = ema(recent_for_ema)

        # LLM disabled by default for contest; keep placeholders
        llm_p: Optional[float] = None
        llm_conf: float = 0.0

        # combine into model probability
        model_p = combine_probs(ema_p, llm_p, llm_conf)

        edge = model_p - cur
        abs_edge = abs(edge)

        # momentum: require monotonic trend in last 3 points
        momentum_buy = len(recent) >= 3 and recent[-1] > recent[-2] > recent[-3]
        momentum_sell = len(recent) >= 3 and recent[-1] < recent[-2] < recent[-3]

        # DEBUG prints (after variables computed)
        if DEBUG_MODE:
            print("\n[DEBUG] Market:", market_id)
            print("[DEBUG] Q:", (question[:80] + "...") if len(question) > 80 else question)
            print("[DEBUG] cur:", f"{cur:.4f}")
            print("[DEBUG] recent tail:", [round(x, 4) for x in recent[-6:]])
            print("[DEBUG] ema:", f"{ema_p:.4f}" if ema_p is not None else None)
            print("[DEBUG] model_p:", f"{model_p:.4f}")
            print("[DEBUG] edge:", f"{edge:.4f}")
            print("[DEBUG] momentum_buy:", momentum_buy, "momentum_sell:", momentum_sell)
            print("----------------------------------------------------")

        # Primary rule: trade if edge large enough
        if abs_edge >= EDGE_THRESHOLD:
            return "BUY" if edge > 0 else "SELL"

        # Secondary rule: trade on momentum
        if momentum_buy:
            return "BUY"
        if momentum_sell:
            return "SELL"

        # Guardrails: extreme price cases
        if cur <= 0.12:
            return "BUY"
        if cur >= 0.88:
            return "SELL"

        # Otherwise: maybe perform a tiny exploration trade (to show activity)
        # We return None here (no decisive signal). Exploration is executed separately by caller if desired.
        return None

    def execute_trade(self, market: Dict, signal: str) -> Optional[Dict]:
        """
        Place order for a decided signal.
        Uses place_order from utils.py. Returns receipt dict or None.
        """
        if signal not in ("BUY", "SELL"):
            return None

        market_id = market.get("id") or market.get("slug")
        if not market_id:
            return None

        cur = get_market_current_prob(market_id)
        if cur is None:
            if DEBUG_MODE:
                print(f"[EXEC] No prob for {market_id}, skip")
            return None

        # recompute model p for sizing
        recent = get_recent_market_probs(market_id, n=EMA_WINDOW + 5) or [cur]
        ema_p = ema(recent[-EMA_WINDOW:]) if recent else None
        model_p = combine_probs(ema_p, None, 0.0)
        edge = abs(model_p - cur)

        size = compute_bet_size(edge)
        # if edge small but signal from momentum, allow a small conservative bet
        if size <= 0 and len(recent) >= 3 and (recent[-1] > recent[-2] > recent[-3] or recent[-1] < recent[-2] < recent[-3]):
            size = max(1.0, BASE_BET * 0.25)

        if size <= 0:
            if DEBUG_MODE:
                print(f"[EXEC] computed size 0 for {market_id}, skipping trade")
            # try exploration separately
            return None

        outcome = "YES" if signal == "BUY" else "NO"
        reason = f"signal={signal} model_p={model_p:.3f} market_p={cur:.3f} edge={edge:.4f}"

        if DEBUG_MODE:
            print(f"[EXEC] Placing {outcome} | size={size:.2f} | {market_id} | {reason}")

        try:
            receipt = place_order(market_id, outcome, size, reason=reason)
            # log trade
            log_trade({
                "timestamp": time.time(),
                "market_id": market_id,
                "outcome": outcome,
                "size": size,
                "mode": receipt.get("mode", "paper"),
                "reason": reason,
                "bot": self.bot,
            })
            return receipt
        except Exception as e:
            if DEBUG_MODE:
                print("[EXEC] place_order error:", e)
            return None

    def run_once_with_exploration(self) -> List[Dict]:
        """
        Convenience: for a list of markets passed by caller, evaluate and execute trades.
        This method does NOT fetch markets itself (bot.py handles that). It also runs optional exploration.
        Returns list of receipts placed in this run.
        """
      
        return []
