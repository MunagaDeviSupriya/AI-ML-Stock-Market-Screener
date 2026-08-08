"""
Requirement 7: Real-Time Dashboard.

Tkinter (stdlib, no extra install, packages cleanly with PyInstaller)
showing:
  - a live table, one row per stock, with screening/liquidity/technical/
    ETQ/average-price/market-depth columns, auto-refreshed on a timer
  - rows that pass the screen highlighted
  - a side panel of recent SMMA crossover signals with the AI/ML
    accept/avoid call, confidence, and plain-language explanation
  - a status/model bar showing how many labeled trades have accumulated
    and whether the model is trained yet
"""

import tkinter as tk
from tkinter import ttk
from datetime import datetime

from . import config
from .engine import ScreenerEngine
from .data_providers import get_provider

COLUMNS = [
    ("symbol", "Symbol", 90),
    ("ltp", "LTP", 70),
    ("smma20", "SMMA20", 75),
    ("smma120", "SMMA120", 75),
    ("etq5", "ETQ 5m", 80),
    ("etq20", "ETQ 20m", 80),
    ("etq60", "ETQ 60m", 80),
    ("avg20", "AvgLTP 20m", 90),
    ("avg60", "AvgLTP 60m", 90),
    ("bid_price", "Bid Px", 70),
    ("bid_qty", "Bid Qty", 90),
    ("ask_price", "Ask Px", 70),
    ("ask_qty", "Ask Qty", 90),
    ("screen", "Screen", 60),
    ("signal", "Last Signal", 90),
    ("decision", "AI Call", 80),
    ("confidence", "Confidence", 85),
]


class DashboardApp:
    def __init__(self, root: tk.Tk, engine: ScreenerEngine):
        self.root = root
        self.engine = engine
        self.root.title("AI/ML NSE Stock Screener & Analysis System")
        self.root.geometry("1500x760")

        self._build_layout()
        self._schedule_refresh()

    # ------------------------------------------------------------------ UI
    def _build_layout(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)

        self.status_var = tk.StringVar(value="Starting...")
        ttk.Label(top, textvariable=self.status_var, font=("Segoe UI", 10, "bold")).pack(side="left")

        self.filter_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Show only screened stocks", variable=self.filter_var).pack(side="right")

        main = ttk.PanedWindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True, padx=8, pady=4)

        # --- table ---
        table_frame = ttk.Frame(main)
        main.add(table_frame, weight=3)

        self.tree = ttk.Treeview(table_frame, columns=[c[0] for c in COLUMNS], show="headings", height=28)
        for key, label, width in COLUMNS:
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, anchor="center")
        self.tree.tag_configure("screened", background="#d9f2d9")
        self.tree.tag_configure("buy", foreground="#0a7d17")
        self.tree.tag_configure("sell", foreground="#b00020")

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # --- signal / AI panel ---
        side = ttk.Frame(main, width=420)
        main.add(side, weight=1)

        ttk.Label(side, text="AI/ML Crossover Analysis (most recent first)",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))

        self.signal_box = tk.Text(side, width=48, height=38, wrap="word", state="disabled")
        self.signal_box.pack(fill="both", expand=True)
        self.signal_box.tag_configure("accept", foreground="#0a7d17")
        self.signal_box.tag_configure("avoid", foreground="#b00020")
        self.signal_box.tag_configure("meta", foreground="#555555")

    # ------------------------------------------------------------- refresh
    def _schedule_refresh(self):
        self._refresh()
        self.root.after(config.DASHBOARD_REFRESH_MS, self._schedule_refresh)

    def _refresh(self):
        self._refresh_status()
        self._refresh_table()
        self._refresh_signals()

    def _refresh_status(self):
        n_screened = len(self.engine.screened_rows())
        n_total = len(self.engine.all_rows())
        n_trades = len(self.engine.trade_tracker.closed_trades)
        trained = "trained" if self.engine.model.is_trained else "heuristic fallback (collecting data)"
        self.status_var.set(
            f"{datetime.now().strftime('%H:%M:%S')}  |  "
            f"{n_screened}/{n_total} stocks pass screen  |  "
            f"{n_trades} labeled trades  |  model: {trained}"
        )

    def _refresh_table(self):
        selected = set(self.tree.selection())
        self.tree.delete(*self.tree.get_children())

        rows = self.engine.screened_rows() if self.filter_var.get() else self.engine.all_rows()
        rows = sorted(rows, key=lambda r: r.symbol)

        for r in rows:
            tags = []
            if r.passes_screen:
                tags.append("screened")
            if r.last_signal == "BUY":
                tags.append("buy")
            elif r.last_signal == "SELL":
                tags.append("sell")

            values = [
                r.symbol,
                f"{r.ltp:.2f}",
                f"{r.smma_fast:.2f}" if r.smma_fast else "-",
                f"{r.smma_slow:.2f}" if r.smma_slow else "-",
                f"{r.etq_5:,}",
                f"{r.etq_20:,}",
                f"{r.etq_60:,}",
                f"{r.avg_price_20:.2f}" if r.avg_price_20 else "-",
                f"{r.avg_price_60:.2f}" if r.avg_price_60 else "-",
                f"{r.bid_price:.2f}",
                f"{r.bid_qty:,}",
                f"{r.ask_price:.2f}",
                f"{r.ask_qty:,}",
                "YES" if r.passes_screen else "no",
                r.last_signal or "-",
                r.last_decision or "-",
                f"{r.last_confidence:.0%}" if r.last_confidence is not None else "-",
            ]
            self.tree.insert("", "end", iid=r.symbol, values=values, tags=tags)

        for iid in selected:
            if self.tree.exists(iid):
                self.tree.selection_add(iid)

    def _refresh_signals(self):
        self.signal_box.configure(state="normal")
        self.signal_box.delete("1.0", "end")

        for ev in reversed(self.engine.signal_log[-40:]):
            tag = "accept" if ev.decision == "ACCEPT" else "avoid"
            ts = ev.timestamp.strftime("%H:%M:%S")
            self.signal_box.insert("end", f"[{ts}] {ev.symbol}  {ev.direction} @ {ev.ltp:.2f}\n", "meta")
            self.signal_box.insert("end", f"  -> {ev.decision} ({ev.confidence:.0%} confidence)\n", tag)
            self.signal_box.insert("end", f"  {ev.explanation}\n\n", "meta")

        self.signal_box.configure(state="disabled")


def run_dashboard(symbols=None, source=None):
    symbols = symbols or config.DEFAULT_SYMBOLS
    provider = get_provider(source=source, symbols=symbols)
    engine = ScreenerEngine(symbols=provider.get_symbols())

    root = tk.Tk()
    app = DashboardApp(root, engine)

    provider.start(on_tick=engine.on_tick)

    def _periodic_retrain():
        engine.retrain_if_ready()
        root.after(60_000, _periodic_retrain)  # try retraining every minute

    root.after(60_000, _periodic_retrain)

    def _on_close():
        provider.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()
