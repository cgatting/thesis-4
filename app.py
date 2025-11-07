import os
import glob
from typing import Dict, List

import pandas as pd
import customtkinter as ctk
import tkinter as tk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import mplfinance as mpf
import threading
import queue
import time
import json
from pathlib import Path
import numpy as np
try:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
except Exception:
    SAC = None
    class BaseCallback:  # fallback
        def __init__(self, verbose=0):
            self.verbose = verbose
        def _on_step(self):
            return True
from portfolio_env import PortfolioEnv, create_master_dataframe


def discover_markets(base_dir: str) -> Dict[str, str]:
    pattern = os.path.join(base_dir, "live_*.csv")
    files = glob.glob(pattern)
    markets: Dict[str, str] = {}
    for fp in files:
        name = os.path.basename(fp)
        try:
            parts = name.replace(".csv", "").split("_")
            ticker = parts[1]
        except Exception:
            ticker = name
        markets[ticker] = fp
    return markets


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])  # infer format
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])  # allow volume to be NaN
    if "time" in df.columns:
        df = df.sort_values("time")
    return df.reset_index(drop=True)


class CandleSimulatorApp:
    def __init__(self, root: ctk.CTk):
        self.root = root
        self.root.title("Stock Candle Simulation (CustomTkinter)")
        ctk.set_appearance_mode("system")
        ctk.set_default_color_theme("blue")

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.markets = discover_markets(self.base_dir)
        if not self.markets:
            # Minimal fallback UI
            label = ctk.CTkLabel(self.root, text="No CSV files found. Place 'live_*.csv' here.")
            label.pack(padx=20, pady=20)
            return

        self.tickers: List[str] = sorted(self.markets.keys())
        self.selected_ticker = ctk.StringVar(value=self.tickers[0])

        # Controls frame
        self.controls = ctk.CTkFrame(self.root)
        self.controls.pack(side="left", fill="y", padx=10, pady=10)

        ctk.CTkLabel(self.controls, text="Market").pack(anchor="w")
        self.market_menu = ctk.CTkOptionMenu(
            self.controls,
            values=self.tickers,
            variable=self.selected_ticker,
            command=self.on_market_change,
        )
        self.market_menu.pack(fill="x", pady=(0, 10))

        # Config ranges
        self.window_min, self.window_max = 30, 500
        self.speed_min, self.speed_max = 0.05, 2.0
        self.preview_min, self.preview_max = 50, 600

        ctk.CTkLabel(self.controls, text="Window (candles shown)").pack(anchor="w")
        self.window_slider = ctk.CTkSlider(self.controls, from_=self.window_min, to=self.window_max, number_of_steps=47, command=self.on_window_change)
        self.window_slider.set(120)
        self.window_slider.pack(fill="x", pady=(0, 10))
        self.window_entry = ctk.CTkEntry(self.controls)
        self.window_entry.insert(0, "120")
        self.window_entry.pack(fill="x", pady=(0, 10))
        self.window_entry.bind("<Return>", self.on_window_entry_submit)
        self.window_entry.bind("<FocusOut>", self.on_window_entry_submit)

        ctk.CTkLabel(self.controls, text="Speed (sec per candle)").pack(anchor="w")
        self.speed_slider = ctk.CTkSlider(self.controls, from_=self.speed_min, to=self.speed_max, number_of_steps=39, command=self.on_speed_change)
        self.speed_slider.set(0.2)
        self.speed_slider.pack(fill="x", pady=(0, 10))
        self.speed_entry = ctk.CTkEntry(self.controls)
        self.speed_entry.insert(0, "0.2")
        self.speed_entry.pack(fill="x", pady=(0, 10))
        self.speed_entry.bind("<Return>", self.on_speed_entry_submit)
        self.speed_entry.bind("<FocusOut>", self.on_speed_entry_submit)

        ctk.CTkLabel(self.controls, text="Preview length (initial)").pack(anchor="w")
        self.preview_slider = ctk.CTkSlider(self.controls, from_=self.preview_min, to=self.preview_max, number_of_steps=11, command=self.on_preview_change)
        self.preview_slider.set(300)
        self.preview_slider.pack(fill="x", pady=(0, 10))
        self.preview_entry = ctk.CTkEntry(self.controls)
        self.preview_entry.insert(0, "300")
        self.preview_entry.pack(fill="x", pady=(0, 10))
        self.preview_entry.bind("<Return>", self.on_preview_entry_submit)
        self.preview_entry.bind("<FocusOut>", self.on_preview_entry_submit)

        self.start_btn = ctk.CTkButton(self.controls, text="Start simulation", command=self.start_simulation)
        self.start_btn.pack(fill="x", pady=(10, 5))
        self.stop_btn = ctk.CTkButton(self.controls, text="Stop", command=self.stop_simulation)
        self.stop_btn.pack(fill="x")

        self.status_label = ctk.CTkLabel(self.controls, text="Idle")
        self.status_label.pack(fill="x", pady=(10, 0))

        # Plot frame and canvas
        self.plot_frame = ctk.CTkFrame(self.root)
        self.plot_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.fig, self.ax = plt.subplots(figsize=(10, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Data and playback state
        self.df = load_data(self.markets[self.selected_ticker.get()])
        self.pointer = 0
        self.running = False

        # Initial preview
        self.update_preview()

    def on_market_change(self, _value=None):
        self.df = load_data(self.markets[self.selected_ticker.get()])
        self.pointer = 0
        self.update_preview()

    def on_window_change(self, _value=None):
        # Sync entry with slider and update preview
        val = int(self.window_slider.get())
        self._set_entry(self.window_entry, str(val))
        self.update_preview()

    def on_speed_change(self, _value=None):
        val = round(float(self.speed_slider.get()), 3)
        self._set_entry(self.speed_entry, str(val))

    def on_preview_change(self, _value=None):
        val = int(self.preview_slider.get())
        self._set_entry(self.preview_entry, str(val))
        self.update_preview()

    # Entry handlers
    def on_window_entry_submit(self, _event=None):
        val = self._parse_int(self.window_entry.get(), default=int(self.window_slider.get()))
        val = self._clamp(val, self.window_min, self.window_max)
        self.window_slider.set(val)
        self._set_entry(self.window_entry, str(val))
        self.update_preview()

    def on_speed_entry_submit(self, _event=None):
        val = self._parse_float(self.speed_entry.get(), default=float(self.speed_slider.get()))
        val = self._clamp(val, self.speed_min, self.speed_max)
        self.speed_slider.set(val)
        self._set_entry(self.speed_entry, str(round(val, 3)))

    def on_preview_entry_submit(self, _event=None):
        val = self._parse_int(self.preview_entry.get(), default=int(self.preview_slider.get()))
        val = self._clamp(val, self.preview_min, self.preview_max)
        self.preview_slider.set(val)
        self._set_entry(self.preview_entry, str(val))
        self.update_preview()

    def get_window(self) -> int:
        return max(10, int(self.window_slider.get()))

    def get_speed_ms(self) -> int:
        return max(10, int(self.speed_slider.get() * 1000))

    def get_preview_len(self) -> int:
        return max(10, int(self.preview_slider.get()))

    def plot_slice(self, df_slice: pd.DataFrame, title: str):
        self.ax.clear()
        if "time" in df_slice.columns:
            df_plot = df_slice.set_index("time")
        else:
            df_plot = df_slice.copy()
        try:
            mpf.plot(df_plot, type="candle", ax=self.ax, style="yahoo")
        except Exception:
            # Fallback: simple line plot of close
            self.ax.plot(df_plot.index, df_plot["close"], color="#1976d2")
        self.ax.set_title(title)
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("Price")
        self.fig.tight_layout()
        self.canvas.draw()

    def update_preview(self):
        length = min(self.get_preview_len(), len(self.df))
        preview_df = self.df.iloc[:length]
        self.plot_slice(preview_df, title=f"{self.selected_ticker.get()} — preview ({length} candles)")
        self.status_label.configure(text=f"Preview loaded | rows: {len(self.df)}")

    def start_simulation(self):
        if self.running:
            return
        self.running = True
        self.pointer = max(self.get_window(), 1)
        self.status_label.configure(text="Simulation running…")
        self.root.after(self.get_speed_ms(), self._step)

    # Utilities
    @staticmethod
    def _clamp(val, min_v, max_v):
        try:
            return max(min_v, min(max_v, val))
        except Exception:
            return min_v

    @staticmethod
    def _parse_int(text: str, default: int) -> int:
        try:
            return int(float(text))
        except Exception:
            return default

    @staticmethod
    def _parse_float(text: str, default: float) -> float:
        try:
            return float(text)
        except Exception:
            return default

    @staticmethod
    def _set_entry(entry: ctk.CTkEntry, value: str):
        entry.delete(0, tk.END)
        entry.insert(0, value)

    def stop_simulation(self):
        self.running = False
        self.status_label.configure(text="Stopped")

    def _step(self):
        if not self.running:
            return
        n = len(self.df)
        end = min(self.pointer, n)
        start = max(0, end - self.get_window())
        slice_df = self.df.iloc[start:end]
        self.plot_slice(slice_df, title=f"{self.selected_ticker.get()} — last {len(slice_df)} candles")
        self.status_label.configure(text=f"Showing {start}–{end} of {n} | speed {self.get_speed_ms()/1000:.2f}s")
        self.pointer = end + 1 if end < n else self.pointer
        # If reached end, keep showing last window without advancing
        self.root.after(self.get_speed_ms(), self._step)


# === Multi-chart trading simulation components ===
"""
Trading bot removed per user request.
This placeholder exists only to avoid historical references; it is not used.
"""
class TradingBot:
    pass


class ChartPanel:
    def __init__(self, parent: ctk.CTkFrame, ticker: str, df: pd.DataFrame):
        self.ticker = ticker
        self.df = df.reset_index(drop=True)
        self.frame = ctk.CTkFrame(parent)
        self.frame.pack(fill="x", pady=6)
        header = ctk.CTkFrame(self.frame)
        header.pack(fill="x")
        ctk.CTkLabel(header, text=f"{ticker}").pack(side="left", padx=6)
        self.remove_btn = ctk.CTkButton(header, text="Remove", width=80)
        self.remove_btn.pack(side="right", padx=6)

        self.fig, self.ax = plt.subplots(figsize=(8, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def bind_remove(self, callback):
        self.remove_btn.configure(command=lambda: callback(self))

    def plot_slice(self, start:int, end:int):
        slice_df = self.df.iloc[start:end]
        self.ax.clear()
        df_plot = slice_df.set_index("time") if "time" in slice_df.columns else slice_df
        try:
            mpf.plot(df_plot, type="candle", ax=self.ax, style="yahoo")
        except Exception:
            self.ax.plot(df_plot.index, df_plot["close"], color="#1976d2")
        self.ax.set_title(f"{self.ticker} — {end-start} candles")
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("Price")
        self.fig.tight_layout()
        self.canvas.draw()

    # New: plot directly from a prepared OHLCV dataframe (with optional time column)
    def plot_slice_from_df(self, slice_df: pd.DataFrame):
        self.ax.clear()
        if slice_df is None or slice_df.empty:
            self.ax.plot([], [])
            self.canvas.draw()
            return
        df_plot = slice_df.set_index("time") if "time" in slice_df.columns else slice_df
        try:
            mpf.plot(df_plot, type="candle", ax=self.ax, style="yahoo")
        except Exception:
            if "close" in df_plot.columns:
                self.ax.plot(df_plot.index, df_plot["close"], color="#1976d2")
            else:
                self.ax.plot([], [])
        self.ax.set_title(f"{self.ticker} — last {len(df_plot)} candles")
        self.fig.tight_layout()
        self.canvas.draw()


class MultiChartSimulatorApp:
    def __init__(self, parent):
        # parent can be a CTk root window or any CTk frame (e.g., Tabview tab)
        self.root = parent
        if hasattr(self.root, "title"):
            self.root.title("Multi-Chart Trading Simulation (CustomTkinter)")
        ctk.set_appearance_mode("system")
        ctk.set_default_color_theme("blue")

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.markets = discover_markets(self.base_dir)
        if not self.markets:
            label = ctk.CTkLabel(self.root, text="No CSV files found. Place 'live_*.csv' here.")
            label.pack(padx=20, pady=20)
            return

        self.tickers: List[str] = sorted(self.markets.keys())

        # Left controls
        self.controls = ctk.CTkFrame(self.root)
        self.controls.pack(side="left", fill="y", padx=10, pady=10)

        ctk.CTkLabel(self.controls, text="Add chart").pack(anchor="w")
        self.add_symbol = ctk.StringVar(value=self.tickers[0])
        self.add_menu = ctk.CTkOptionMenu(self.controls, values=self.tickers, variable=self.add_symbol)
        self.add_menu.pack(fill="x")
        self.add_btn = ctk.CTkButton(self.controls, text="Add", command=self.add_chart)
        self.add_btn.pack(fill="x", pady=(5,10))

        # Common params
        self.window_min, self.window_max = 30, 500
        self.speed_min, self.speed_max = 0.05, 2.0
        self.preview_min, self.preview_max = 50, 600
        ctk.CTkLabel(self.controls, text="Window (candles)").pack(anchor="w")
        self.window_slider = ctk.CTkSlider(self.controls, from_=self.window_min, to=self.window_max, number_of_steps=47, command=lambda _v: self.sync_entry(self.window_entry, int(self.window_slider.get())))
        self.window_slider.set(120)
        self.window_slider.pack(fill="x")
        self.window_entry = ctk.CTkEntry(self.controls)
        self.window_entry.insert(0, "120")
        self.window_entry.pack(fill="x", pady=(0,10))
        self.window_entry.bind("<Return>", lambda e: self.set_slider_from_entry(self.window_entry, self.window_slider, self.window_min, self.window_max))

        ctk.CTkLabel(self.controls, text="Speed (sec/candle)").pack(anchor="w")
        self.speed_slider = ctk.CTkSlider(self.controls, from_=self.speed_min, to=self.speed_max, number_of_steps=39, command=lambda _v: self.sync_entry(self.speed_entry, round(float(self.speed_slider.get()),3)))
        self.speed_slider.set(0.2)
        self.speed_slider.pack(fill="x")
        self.speed_entry = ctk.CTkEntry(self.controls)
        self.speed_entry.insert(0, "0.2")
        self.speed_entry.pack(fill="x", pady=(0,10))
        self.speed_entry.bind("<Return>", lambda e: self.set_slider_from_entry(self.speed_entry, self.speed_slider, self.speed_min, self.speed_max))

        ctk.CTkLabel(self.controls, text="Preview length").pack(anchor="w")
        self.preview_slider = ctk.CTkSlider(self.controls, from_=self.preview_min, to=self.preview_max, number_of_steps=11, command=lambda _v: self.sync_entry(self.preview_entry, int(self.preview_slider.get())))
        self.preview_slider.set(300)
        self.preview_slider.pack(fill="x")
        self.preview_entry = ctk.CTkEntry(self.controls)
        self.preview_entry.insert(0, "300")
        self.preview_entry.pack(fill="x", pady=(0,10))
        self.preview_entry.bind("<Return>", lambda e: self.set_slider_from_entry(self.preview_entry, self.preview_slider, self.preview_min, self.preview_max))

        # Bot params
        # (Trading bot removed)

        # Sim controls
        btn_row = ctk.CTkFrame(self.controls)
        btn_row.pack(fill="x", pady=(5,5))
        self.start_btn = ctk.CTkButton(btn_row, text="Start", command=self.start)
        self.start_btn.pack(side="left", expand=True, fill="x", padx=2)
        self.pause_btn = ctk.CTkButton(btn_row, text="Pause", command=self.pause)
        self.pause_btn.pack(side="left", expand=True, fill="x", padx=2)
        self.stop_btn = ctk.CTkButton(btn_row, text="Stop", command=self.stop)
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=2)
        self.resync_btn = ctk.CTkButton(self.controls, text="Resync", command=self.resync)
        self.resync_btn.pack(fill="x")

        self.status_label = ctk.CTkLabel(self.controls, text="Idle")
        self.status_label.pack(fill="x", pady=(10, 0))
        self.metrics_label = ctk.CTkLabel(self.controls, text="Metrics: charts=0 timeline=0")
        self.metrics_label.pack(fill="x")

        # Right: charts container (scrollable)
        self.chart_container = ctk.CTkScrollableFrame(self.root)
        self.chart_container.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        # State
        self.charts: List[ChartPanel] = []
        self.timeline = []  # common timestamps
        self.pointer = 0
        self.running = False
        # No trading bot

        # Add initial one chart
        self.add_chart()
        self.update_preview_all()

        # Agent/Env integration (optional)
        try:
            self.assets_to_trade = self.tickers
            self.master_df_env = create_master_dataframe(self.base_dir, self.assets_to_trade, [])
            self.env = PortfolioEnv(
                self.master_df_env,
                assets_to_trade=self.assets_to_trade,
                external_data_cols=[],
                lookback_window=60,
                initial_capital=10000.0,
            )
            # Try to load an agent if available
            self.agent = None
            if SAC is not None:
                for name in ["models/sac_ADRL_agent", "models/sac_baseline_agent"]:
                    if os.path.exists(f"{name}.zip"):
                        self.agent = SAC.load(name, env=self.env)
                        break
        except Exception:
            self.env = None
            self.agent = None

        # Agent HUD
        ctk.CTkLabel(self.controls, text="Agent playback", font=("Arial", 13, "bold")).pack(fill="x", pady=(10, 4))
        self.agent_status = ctk.CTkLabel(self.controls, text=("Agent loaded" if self.agent else "No agent found; using passive"))
        self.agent_status.pack(fill="x")
        btn_row2 = ctk.CTkFrame(self.controls)
        btn_row2.pack(fill="x", pady=(4,4))
        self.btn_start_passive = ctk.CTkButton(btn_row2, text="Start passive", command=self.start_passive)
        self.btn_start_passive.pack(side="left", expand=True, fill="x", padx=2)
        self.btn_start_model = ctk.CTkButton(btn_row2, text="Start model", command=self.start_model)
        self.btn_start_model.pack(side="left", expand=True, fill="x", padx=2)
        # Reset dashboard to initial state
        self.btn_reset = ctk.CTkButton(self.controls, text="Reset dashboard", command=self.reset_dashboard)
        self.btn_reset.pack(fill="x", pady=(4,6))
        self.hud_value = ctk.CTkLabel(self.controls, text="Value: N/A")
        self.hud_value.pack(fill="x")
        self.hud_lambda = ctk.CTkLabel(self.controls, text="Risk (λ): N/A")
        self.hud_lambda.pack(fill="x")

    # Helpers for entries/sliders
    def sync_entry(self, entry: ctk.CTkEntry, value):
        entry.delete(0, tk.END)
        entry.insert(0, str(value))

    def set_slider_from_entry(self, entry: ctk.CTkEntry, slider: ctk.CTkSlider, min_v: float, max_v: float):
        try:
            val = float(entry.get())
        except Exception:
            val = slider.get()
        val = max(min_v, min(max_v, val))
        slider.set(val)
        self.sync_entry(entry, val)
        if slider is self.preview_slider or slider is self.window_slider:
            self.update_preview_all()

    def add_chart(self):
        ticker = self.add_symbol.get()
        df = load_data(self.markets[ticker])
        panel = ChartPanel(self.chart_container, ticker, df)
        panel.bind_remove(self.remove_chart)
        self.charts.append(panel)
        self.rebuild_timeline()
        self.update_preview_all()

    def remove_chart(self, panel: ChartPanel):
        try:
            panel.frame.destroy()
        except Exception:
            pass
        self.charts = [c for c in self.charts if c is not panel]
        self.rebuild_timeline()
        self.update_preview_all()

    def rebuild_timeline(self):
        if not self.charts:
            self.timeline = []
            return
        sets = []
        for c in self.charts:
            if "time" in c.df.columns:
                sets.append(set(c.df["time"].astype("datetime64[ns]").tolist()))
        if not sets:
            self.timeline = []
            return
        common = set.intersection(*sets)
        self.timeline = sorted(common)

    def validate_sync(self) -> bool:
        if len(self.charts) == 0:
            self.status_label.configure(text="Add at least one chart")
            return False
        self.rebuild_timeline()
        if len(self.timeline) < int(float(self.preview_entry.get())):
            self.status_label.configure(text="Insufficient common candles for preview")
            return False
        return True

    def update_preview_all(self):
        if not self.validate_sync():
            return
        preview_len = int(float(self.preview_entry.get()))
        # For each chart, plot first preview_len candles limited to common timeline
        for c in self.charts:
            aligned = c.df[c.df["time"].isin(self.timeline)].reset_index(drop=True)
            length = min(preview_len, len(aligned))
            c.plot_slice(0, length)
        self.metrics_label.configure(text="Metrics: charts={} timeline={}".format(len(self.charts), len(self.timeline)))

    def start(self):
        if not self.validate_sync():
            return
        # Update bot params
        self.pointer = max(int(float(self.window_entry.get())), 1)
        self.running = True
        self.status_label.configure(text="Running…")
        self.root.after(self.get_speed_ms(), self._step)

    def start_passive(self):
        if self.env is None:
            self.status_label.configure(text="Env unavailable")
            return
        self.running = True
        self.obs = self.env.reset()
        self.status_label.configure(text="Passive 1/N running…")
        self.root.after(self.get_speed_ms(), self._step_agent_passive)

    def start_model(self):
        if self.env is None:
            self.status_label.configure(text="Env unavailable")
            return
        if self.agent is None:
            self.status_label.configure(text="No agent found; use passive or train")
            return
        self.running = True
        self.obs = self.env.reset()
        self.status_label.configure(text="Agent running…")
        self.root.after(self.get_speed_ms(), self._step_agent_model)

    def pause(self):
        self.running = False
        self.status_label.configure(text="Paused")

    def stop(self):
        self.running = False
        self.pointer = 0
        self.status_label.configure(text="Stopped")

    def resync(self):
        self.rebuild_timeline()
        self.pointer = max(int(float(self.window_entry.get())), 1)
        self.status_label.configure(text="Resynced")
        self.update_preview_all()

    def get_speed_ms(self) -> int:
        return max(10, int(float(self.speed_entry.get()) * 1000))

    def _step(self):
        if not self.running:
            return
        window = int(float(self.window_entry.get()))
        n = len(self.timeline)
        end = min(self.pointer, n)
        start = max(0, end - window)
        desync = False
        for c in self.charts:
            aligned = self.align_df(c.df)
            if end > len(aligned):
                desync = True
                continue
            # Plot synchronized slice
            c.df = aligned  # keep aligned frame for plotting order
            c.plot_slice(start, end)
        if desync:
            self.status_label.configure(text="Desync detected; consider Resync")
        else:
            self.status_label.configure(text=f"Showing {start}–{end} of {n}")
        self.metrics_label.configure(text=f"Metrics: charts={len(self.charts)} timeline={len(self.timeline)}")
        self.pointer = end + 1 if end < n else self.pointer
        self.root.after(self.get_speed_ms(), self._step)

    def _step_agent_passive(self):
        if not self.running or self.env is None:
            return
        n = self.env.n_assets + 1
        action = pd.np.array([1/n] * n) if hasattr(pd, 'np') else __import__('numpy').array([1/n] * n)
        self.obs, reward, done, info = self.env.step(action)
        self._update_agent_view(info, done)
        if self.running:
            self.root.after(self.get_speed_ms(), self._step_agent_passive)

    def _step_agent_model(self):
        if not self.running or self.env is None or self.agent is None:
            return
        action, _ = self.agent.predict(self.obs, deterministic=True)
        self.obs, reward, done, info = self.env.step(action)
        self._update_agent_view(info, done)
        if self.running:
            self.root.after(self.get_speed_ms(), self._step_agent_model)

    def _update_agent_view(self, info: dict, done: bool):
        # update charts
        window = int(float(self.window_entry.get()))
        end = self.env.pointer
        start = max(0, end - window)
        for c in self.charts:
            plot_df = self.env.get_market_data_slice(c.ticker, start, end)
            c.plot_slice_from_df(plot_df)
        # HUD
        self.hud_value.configure(text=f"Value: ${info.get('portfolio_value', float('nan')):,.2f}")
        lam = info.get('lambda_t', None)
        if lam is not None:
            self.hud_lambda.configure(text=f"Risk (λ): {lam:.2f}")
        self.status_label.configure(text=f"Step {self.env.pointer}/{self.env.get_timeline_length()}")
        if done:
            self.stop()
            self.status_label.configure(text="Backtest finished.")

    def reset_dashboard(self):
        """Reset dashboard charts, controls, and HUD to the initial state."""
        # Stop any running loops
        self.running = False
        # Reset sliders and entries to defaults
        try:
            self.window_slider.set(120)
            self.sync_entry(self.window_entry, 120)
            self.speed_slider.set(0.2)
            self.sync_entry(self.speed_entry, 0.2)
            self.preview_slider.set(300)
            self.sync_entry(self.preview_entry, 300)
        except Exception:
            pass
        # Clear charts
        for c in list(self.charts):
            try:
                c.frame.destroy()
            except Exception:
                pass
        self.charts = []
        # Reset selected symbol to first ticker if available
        try:
            if hasattr(self, "tickers") and self.tickers:
                self.add_symbol.set(self.tickers[0])
        except Exception:
            pass
        # Re-add initial chart
        try:
            self.add_chart()
        except Exception:
            pass
        # Reset environment observation and HUD
        if self.env is not None:
            try:
                self.obs = self.env.reset()
            except Exception:
                pass
        self.hud_value.configure(text="Value: N/A")
        self.hud_lambda.configure(text="Risk (λ): N/A")
        self.status_label.configure(text="Reset to initial state")
        # Rebuild timeline and preview
        try:
            self.rebuild_timeline()
            self.update_preview_all()
        except Exception:
            pass

    # Alignment helper: ensure per-chart data follows the common timeline order
    def align_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if "time" not in df.columns:
            return df
        tl = pd.DataFrame({"time": self.timeline})
        aligned = tl.merge(df, on="time", how="inner")
        return aligned.reset_index(drop=True)


# === All-in-one GUI additions ===
class TrainingCallback(BaseCallback):
    """SB3 callback that streams portfolio value to a queue for live plotting."""
    def __init__(self, info_queue: queue.Queue, env_ref: PortfolioEnv, verbose=0):
        super().__init__(verbose)
        self.info_queue = info_queue
        self.env_ref = env_ref

    def _on_step(self) -> bool:
        try:
            info = {
                "step": int(getattr(self.env_ref, "pointer", 0)),
                "value": float(getattr(self.env_ref, "portfolio_value", np.nan)),
            }
            self.info_queue.put(info)
        except Exception:
            pass
        return True


class TrainingController:
    def __init__(self, tab: ctk.CTkFrame):
        self.tab = tab
        self.info_queue: queue.Queue = queue.Queue()
        self.thread: threading.Thread | None = None
        self.running = False
        self.env: PortfolioEnv | None = None
        self.model = None

        # UI controls
        self.config_frame = ctk.CTkFrame(self.tab)
        self.config_frame.pack(side="left", fill="y", padx=10, pady=10)

        ctk.CTkLabel(self.config_frame, text="Data directory").pack(anchor="w")
        self.data_entry = ctk.CTkEntry(self.config_frame)
        self.data_entry.insert(0, os.path.dirname(os.path.abspath(__file__)))
        self.data_entry.pack(fill="x")

        ctk.CTkLabel(self.config_frame, text="Assets (space-separated)").pack(anchor="w")
        self.assets_entry = ctk.CTkEntry(self.config_frame)
        self.assets_entry.insert(0, "AAPL AMZN TSLA")
        self.assets_entry.pack(fill="x")

        self.adr_var = tk.BooleanVar(value=True)
        self.adr_check = ctk.CTkCheckBox(self.config_frame, text="Use ADRL (λ & CVaR)", variable=self.adr_var)
        self.adr_check.pack(anchor="w", pady=(4,4))

        ctk.CTkLabel(self.config_frame, text="Timesteps").pack(anchor="w")
        self.steps_entry = ctk.CTkEntry(self.config_frame)
        self.steps_entry.insert(0, "20000")
        self.steps_entry.pack(fill="x")

        ctk.CTkLabel(self.config_frame, text="Model name").pack(anchor="w")
        self.model_entry = ctk.CTkEntry(self.config_frame)
        self.model_entry.insert(0, "sac_baseline_agent")
        self.model_entry.pack(fill="x")

        self.start_btn = ctk.CTkButton(self.config_frame, text="Start Training", command=self.start)
        self.start_btn.pack(fill="x", pady=(6,2))
        self.stop_btn = ctk.CTkButton(self.config_frame, text="Stop", command=self.stop)
        self.stop_btn.pack(fill="x")

        self.log_box = ctk.CTkTextbox(self.config_frame, height=120)
        self.log_box.pack(fill="both", expand=False, pady=(6,6))
        self.status_label = ctk.CTkLabel(self.config_frame, text="Idle")
        self.status_label.pack(fill="x")

        # Plot area
        self.plot_frame = ctk.CTkFrame(self.tab)
        self.plot_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        self.fig_train, self.ax_val = plt.subplots(1, 1, figsize=(8, 4), dpi=100)
        self.canvas_train = FigureCanvasTkAgg(self.fig_train, master=self.plot_frame)
        self.canvas_train.get_tk_widget().pack(fill="both", expand=True)

        # Poll queue to update plots
        self.tab.after(200, self._poll)

    def _build_env(self):
        data_dir = self.data_entry.get().strip()
        assets = self.assets_entry.get().strip().split()
        master_df = create_master_dataframe(data_dir, assets, [])
        self.env = PortfolioEnv(master_df, assets_to_trade=assets, external_data_cols=[], lookback_window=60, initial_capital=10000.0, use_adrl=self.adr_var.get())

    def start(self):
        if SAC is None:
            self.status_label.configure(text="SB3 not installed")
            return
        try:
            self._build_env()
            timesteps = int(float(self.steps_entry.get()))
            model_name = self.model_entry.get().strip() or "sac_model"
        except Exception as e:
            self.status_label.configure(text=f"Config error: {e}")
            return
        self.running = True
        self.status_label.configure(text="Training…")
        self.thread = threading.Thread(target=self._train_worker, args=(timesteps, model_name), daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.status_label.configure(text="Stopped")

    def _train_worker(self, timesteps: int, model_name: str):
        try:
            callback = TrainingCallback(self.info_queue, self.env)
            self.model = SAC("MultiInputPolicy", self.env, verbose=1)
            self.model.learn(total_timesteps=timesteps, callback=callback)
            Path("models").mkdir(exist_ok=True)
            out_path = Path("models") / model_name
            self.model.save(str(out_path))
            self.log_box.insert("end", f"Saved model: {out_path}.zip\n")
            self.status_label.configure(text="Training finished")
        except Exception as e:
            self.status_label.configure(text=f"Error: {e}")

    def _poll(self):
        updated = False
        while True:
            try:
                msg = self.info_queue.get_nowait()
            except queue.Empty:
                break
            self.ax_val.plot(msg.get("step", 0), msg.get("value", np.nan), marker=".", color="#1e88e5")
            updated = True
        if updated:
            self.ax_val.set_title("Portfolio value (training)")
            self.ax_val.set_xlabel("Step")
            self.ax_val.set_ylabel("Value")
            self.fig_train.tight_layout()
            self.canvas_train.draw()
        self.tab.after(300, self._poll)


class EvaluationController:
    def __init__(self, tab: ctk.CTkFrame):
        self.tab = tab
        self.config_frame = ctk.CTkFrame(self.tab)
        self.config_frame.pack(side="left", fill="y", padx=10, pady=10)
        ctk.CTkLabel(self.config_frame, text="Model name").pack(anchor="w")
        self.model_entry = ctk.CTkEntry(self.config_frame)
        self.model_entry.insert(0, "sac_baseline_agent")
        self.model_entry.pack(fill="x")
        self.run_btn = ctk.CTkButton(self.config_frame, text="Run Evaluation", command=self.run_eval)
        self.run_btn.pack(fill="x", pady=(6,2))
        self.export_btn = ctk.CTkButton(self.config_frame, text="Export Results", command=self.export_results)
        self.export_btn.pack(fill="x")
        self.log_box = ctk.CTkTextbox(self.config_frame, height=120)
        self.log_box.pack(fill="both", expand=False, pady=(6,6))

        self.plot_frame = ctk.CTkFrame(self.tab)
        self.plot_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        self.fig_eval, (self.ax_value, self.ax_hist) = plt.subplots(2, 1, figsize=(8, 6), dpi=100)
        self.canvas_eval = FigureCanvasTkAgg(self.fig_eval, master=self.plot_frame)
        self.canvas_eval.get_tk_widget().pack(fill="both", expand=True)

        self.results = None

    def _build_env(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        assets = ["AAPL", "AMZN", "TSLA"]
        master_df = create_master_dataframe(base_dir, assets, [])
        env = PortfolioEnv(master_df, assets_to_trade=assets, external_data_cols=[], lookback_window=60, initial_capital=10000.0)
        return env

    def run_eval(self):
        env = self._build_env()
        obs = env.reset()
        done = False
        values_passive = []
        while not done:
            n = env.n_assets + 1
            action = np.array([1/n] * n)
            obs, reward, done, info = env.step(action)
            values_passive.append(info["portfolio_value"])
        model_path = Path("models") / (self.model_entry.get().strip() + ".zip")
        values_model = None
        if SAC is not None and model_path.exists():
            model = SAC.load(str(model_path), env=env)
            obs = env.reset()
            done = False
            values_model = []
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                values_model.append(info["portfolio_value"])
            self.log_box.insert("end", f"Model evaluation finished: {model_path.name}\n")
        else:
            self.log_box.insert("end", "No model available; showing passive only.\n")
        self.ax_value.clear()
        self.ax_value.plot(values_passive, label="Passive", color="gray")
        if values_model:
            self.ax_value.plot(values_model, label="Model", color="#2e7d32")
        self.ax_value.legend()
        self.ax_value.set_title("Portfolio value")
        pv = np.array(values_model or values_passive)
        returns = np.diff(pv) / (pv[:-1] + 1e-12)
        self.ax_hist.clear()
        self.ax_hist.hist(returns, bins=50, color="#1e88e5")
        self.ax_hist.set_title("Return distribution")
        self.fig_eval.tight_layout()
        self.canvas_eval.draw()
        self.results = {"values_passive": values_passive, "values_model": values_model}

    def export_results(self):
        if not self.results:
            self.log_box.insert("end", "No results to export. Run evaluation first.\n")
            return
        out_dir = Path("results")
        out_dir.mkdir(exist_ok=True)
        with open(out_dir / "evaluation.json", "w") as f:
            json.dump(self.results, f)
        self.fig_eval.savefig(out_dir / "evaluation_plot.png")
        self.log_box.insert("end", f"Exported to {out_dir}\n")


class Application:
    def __init__(self, root: ctk.CTk):
        self.root = root
        self.root.title("A-DRL All-in-One GUI")
        ctk.set_appearance_mode("system")
        ctk.set_default_color_theme("blue")

        self.tabview = ctk.CTkTabview(root)
        self.tabview.pack(fill="both", expand=True)
        tab_dashboard = self.tabview.add("Dashboard")
        tab_train = self.tabview.add("Train")
        tab_eval = self.tabview.add("Evaluate")
        tab_help = self.tabview.add("Help")

        self.dashboard = MultiChartSimulatorApp(tab_dashboard)
        self.training = TrainingController(tab_train)
        self.evaluation = EvaluationController(tab_eval)
        help_text = (
            "Welcome to the A-DRL All-in-One GUI.\n\n"
            "Dashboard: synchronized multi-chart visualization and agent playback.\n"
            "Train: configure assets and timesteps; live portfolio value plot.\n"
            "Evaluate: run passive/model backtests; export results.\n\n"
            "Install torch + stable-baselines3 for training features."
        )
        tb = ctk.CTkTextbox(tab_help)
        tb.pack(fill="both", expand=True, padx=10, pady=10)
        tb.insert("end", help_text)


def main():
    root = ctk.CTk()
    Application(root)
    root.mainloop()


if __name__ == "__main__":
    main()