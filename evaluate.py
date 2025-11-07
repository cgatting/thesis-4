import os
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from portfolio_env import PortfolioEnv, create_master_dataframe

try:
    from stable_baselines3 import SAC
except Exception:
    SAC = None  # allow passive-only evaluation if SB3 not installed


DATA_DIR = "."
MODELS_DIR = "models"
BASELINE_MODEL = "sac_baseline_agent"
ADRL_MODEL = "sac_ADRL_agent"  # optional, if you train later

ASSETS_TO_TRADE: List[str] = ["AAPL", "AMZN", "TSLA"]
EXTERNAL_FEATURES: List[str] = []  # e.g., ['VIX_close'] if present
LOOKBACK_WINDOW = 60


def calculate_metrics(portfolio_values: np.ndarray):
    returns = pd.Series(portfolio_values).pct_change().dropna()
    sharpe_ratio = (np.mean(returns) / (np.std(returns) + 1e-10)) * np.sqrt(252)
    total_return = (portfolio_values[-1] / portfolio_values[0]) - 1
    cumulative_max = pd.Series(portfolio_values).cummax()
    drawdown = (portfolio_values / cumulative_max) - 1
    mdd = np.min(drawdown)
    return {
        "Total Return (%)": total_return * 100,
        "Sharpe Ratio": float(sharpe_ratio),
        "Max Drawdown (%)": mdd * 100,
    }


def run_evaluation(env: PortfolioEnv, model: Optional[object] = None, strategy: str = "model") -> pd.DataFrame:
    print(f"--- Running evaluation: {strategy} ---")
    obs = env.reset()
    done = False
    history = []
    while not done:
        if strategy == "model" and model is not None:
            action, _ = model.predict(obs, deterministic=True)
        elif strategy == "passive":
            n = env.n_assets + 1
            action = np.array([1 / n] * n)
        else:
            # fallback to random
            action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        if obs is None:
            break
        info["time"] = env.master_df.index[env.pointer]
        history.append(info)
    df = pd.DataFrame(history)
    if not df.empty:
        df = df.set_index("time")
    return df


def main():
    print("Loading data for evaluation...")
    master_df = create_master_dataframe(DATA_DIR, ASSETS_TO_TRADE, EXTERNAL_FEATURES)

    env = PortfolioEnv(
        master_df=master_df,
        assets_to_trade=ASSETS_TO_TRADE,
        external_data_cols=EXTERNAL_FEATURES,
        lookback_window=LOOKBACK_WINDOW,
        initial_capital=10000.0,
    )

    results_passive = run_evaluation(env, strategy="passive")

    results_baseline = None
    results_adrl = None
    if SAC is not None:
        baseline_path = os.path.join(MODELS_DIR, BASELINE_MODEL)
        adrl_path = os.path.join(MODELS_DIR, ADRL_MODEL)
        try:
            model_baseline = SAC.load(baseline_path, env=env)
            results_baseline = run_evaluation(env, model=model_baseline, strategy="model")
        except Exception:
            print("Baseline model not found or failed to load; skipping.")
        try:
            model_adrl = SAC.load(adrl_path, env=env)
            results_adrl = run_evaluation(env, model=model_adrl, strategy="model")
        except Exception:
            print("A-DRL model not found or failed to load; skipping.")

    print("\n--- PERFORMANCE METRICS ---")
    print("Passive:")
    print(pd.Series(calculate_metrics(results_passive["portfolio_value"].values)))
    if results_baseline is not None and not results_baseline.empty:
        print("\nBaseline DRL:")
        print(pd.Series(calculate_metrics(results_baseline["portfolio_value"].values)))
    if results_adrl is not None and not results_adrl.empty:
        print("\nA-DRL Agent:")
        print(pd.Series(calculate_metrics(results_adrl["portfolio_value"].values)))

    print("\nGenerating plots...")
    plt.style.use("ggplot")
    fig, ax = plt.subplots(figsize=(14, 7))
    if not results_passive.empty:
        results_passive["portfolio_value"].plot(ax=ax, label="Passive (1/N)", color="gray", linestyle="--")
    if results_baseline is not None and not results_baseline.empty:
        results_baseline["portfolio_value"].plot(ax=ax, label="Baseline DRL", color="blue")
    if results_adrl is not None and not results_adrl.empty:
        results_adrl["portfolio_value"].plot(ax=ax, label="A-DRL (Ours)", color="green")
    ax.set_title("Portfolio Value Over Time")
    ax.set_ylabel("Value ($)")
    ax.legend()
    fig.savefig("results_portfolio_value.png")
    print("Saved results_portfolio_value.png")


if __name__ == "__main__":
    main()