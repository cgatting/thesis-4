import os
import time
from typing import List

from portfolio_env import PortfolioEnv, create_master_dataframe

try:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
except Exception:
    raise RuntimeError("stable-baselines3 is required. Install with: pip install stable-baselines3 torch")


# --- CONFIGURATION ---
DATA_DIR = "."  # use current folder containing live_*.csv
MODELS_DIR = "models"
LOGS_DIR = "logs"
MODEL_NAME = "sac_baseline_agent"

# Assets available in this workspace
ASSETS_TO_TRADE: List[str] = ["AAPL", "AMZN", "TSLA"]
EXTERNAL_FEATURES: List[str] = []  # add e.g. ['VIX_close'] if present

TIMESTEPS = 10000  # increase for real training (e.g., 200000)
CHECKPOINT_FREQ = 5000


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(os.path.join(MODELS_DIR, "checkpoints"), exist_ok=True)

    print("--- Baseline Agent Training ---")
    start_time = time.time()

    print("Loading and preparing data...")
    master_df = create_master_dataframe(DATA_DIR, ASSETS_TO_TRADE, EXTERNAL_FEATURES)

    print("Creating PortfolioEnv...")
    env = PortfolioEnv(
        master_df=master_df,
        assets_to_trade=ASSETS_TO_TRADE,
        external_data_cols=EXTERNAL_FEATURES,
        lookback_window=60,
        initial_capital=10000.0,
        transaction_cost_pct=0.001,
    )
    print("Environment created.")

    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=os.path.join(MODELS_DIR, "checkpoints", MODEL_NAME),
        name_prefix=MODEL_NAME,
    )

    print("Initializing SAC Agent (MultiInputPolicy)...")
    model = SAC(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log=LOGS_DIR,
    )

    print(f"Starting training for {TIMESTEPS} timesteps...")
    model.learn(total_timesteps=TIMESTEPS, callback=checkpoint_callback, tb_log_name=MODEL_NAME)
    print("Training complete.")

    final_model_path = os.path.join(MODELS_DIR, MODEL_NAME)
    model.save(final_model_path)

    end_time = time.time()
    print("--- Finished ---")
    print(f"Total time: {(end_time - start_time) / 60:.2f} minutes")
    print(f"Model saved to {final_model_path}.zip")
    print(f"Run `tensorboard --logdir={LOGS_DIR}` to view training.")


if __name__ == "__main__":
    main()