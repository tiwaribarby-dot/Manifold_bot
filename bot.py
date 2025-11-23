import time
import json
from market_scanner import MarketScanner
from trader import HybridTrader
from utils import ManifoldAPI


class MikhailBot:
    def __init__(self, config_path="config.json"):
        with open(config_path) as f:
            cfg = json.load(f)

        api_key = cfg.get("MANIFOLD_API_KEY", "")

        # --- Safe API init: if key empty → paper mode ---
        try:
            self.api = ManifoldAPI(api_key if api_key else None)
            mode = "REAL" if api_key else "PAPER"
            print(f"[INIT] ManifoldAPI initialized in {mode} mode")
        except Exception as e:
            print("[INIT] Failed to initialize API, falling back to PAPER mode:", e)
            self.api = ManifoldAPI(None)

        self.username = cfg.get("BOT_USERNAME", "MikhailBot")

        # Scanner will automatically use this API instance
        self.scanner = MarketScanner(api=self.api, creator=cfg.get("TARGET_CREATOR", "MikhailTal"))

        # Trader also gets same API reference (paper/real auto-switch)
        self.trader = HybridTrader(api=self.api)

        self.sleep_time = cfg.get("SLEEP_BETWEEN_RUNS", 45)

    def run(self, loop_interval=None):
        if loop_interval is None:
            loop_interval = self.sleep_time

        print(f"[START] MikhailBot running as {self.username}")
        print(f"[LOOP] Interval set to {loop_interval}s\n")

        while True:
            try:
                # 1. Fetch markets
                markets = self.scanner.get_markets()
                print(f"[SCAN] Found {len(markets)} active markets")

                # 2. Trade each market
                for m in markets:
                    signal = self.trader.generate_signal(m)
                    if signal:
                        self.trader.execute_trade(m, signal)

                print(f"[SLEEP] {loop_interval}s...\n")
                time.sleep(loop_interval)

            except KeyboardInterrupt:
                print("Bot stopped manually.")
                break

            except Exception as e:
                print(f"[ERROR] {e}")
                time.sleep(10)


if __name__ == "__main__":
    bot = MikhailBot()
    bot.run()