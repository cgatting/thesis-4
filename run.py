import os
import sys
import argparse
from typing import List

import numpy as np

from portfolio_env import PortfolioEnv, create_master_dataframe

def discover_assets(data_dir: str) -> List[str]:
    # Scan for live_*.csv files and return tickers
    assets = []
    for name in os.listdir(data_dir):
        if name.startswith("live_") and name.endswith(".csv"):
            parts = name.replace(".csv", "").split("_")
            if len(parts) >= 2:
                assets.append(parts[1])
    # Deduplicate and sort
    return sorted(list(dict.fromkeys(assets)))


def do_train(args):
    try:
        from stable_baselines3 import SAC
        from stable_baselines3.common.callbacks import CheckpointCallback
    except Exception:
        print("stable-baselines3/torch required. Install with: pip install stable-baselines3 torch")
        sys.exit(1)

    assets = args.assets or discover_assets(args.data_dir)
    externals = args.external or []
    print(f"Training on assets: {assets}")
    master_df = create_master_dataframe(args.data_dir, assets, externals)

    env = PortfolioEnv(
        master_df=master_df,
        assets_to_trade=assets,
        external_data_cols=externals,
        lookback_window=args.lookback,
        initial_capital=args.initial_capital,
        transaction_cost_pct=args.tx_cost,
        use_adrl=args.adr,
    )

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)
    os.makedirs(os.path.join(args.models_dir, "checkpoints"), exist_ok=True)

    model_name = args.model_name
    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=os.path.join(args.models_dir, "checkpoints", model_name),
        name_prefix=model_name,
    )

    print("Initializing SAC (MultiInputPolicy)…")
    model = SAC("MultiInputPolicy", env, verbose=1, tensorboard_log=args.logs_dir)
    print(f"Learning for {args.timesteps} timesteps…")
    model.learn(total_timesteps=args.timesteps, callback=checkpoint_callback, tb_log_name=model_name)
    out_path = os.path.join(args.models_dir, model_name)
    model.save(out_path)
    print(f"Saved model to {out_path}.zip")


def do_eval(args):
    try:
        from stable_baselines3 import SAC
    except Exception:
        SAC = None
        print("stable-baselines3 not found; will run passive-only evaluation.")

    assets = args.assets or discover_assets(args.data_dir)
    externals = args.external or []
    master_df = create_master_dataframe(args.data_dir, assets, externals)
    env = PortfolioEnv(master_df, assets_to_trade=assets, external_data_cols=externals, lookback_window=args.lookback, initial_capital=args.initial_capital, transaction_cost_pct=args.tx_cost, use_adrl=args.adr)

    # Passive run
    obs = env.reset()
    done = False
    values = []
    while not done:
        n = env.n_assets + 1
        action = np.array([1/n] * n)
        obs, reward, done, info = env.step(action)
        values.append(info["portfolio_value"])
    print(f"Passive final value: {values[-1]:.2f}")

    # Model run (if available)
    if SAC is not None and args.model_name:
        model_path = os.path.join(args.models_dir, args.model_name + ".zip")
        if os.path.exists(model_path):
            print(f"Loading model {model_path}…")
            model = SAC.load(model_path, env=env)
            obs = env.reset()
            done = False
            values_model = []
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                values_model.append(info["portfolio_value"])
            print(f"Model final value: {values_model[-1]:.2f}")
        else:
            print(f"Model {model_path} not found; skipping model eval.")


def do_gui(args):
    # Launch the existing GUI
    import app as app_module
    app_module.main()


def parse_args():
    p = argparse.ArgumentParser(description="All-in-one runner: train, evaluate, or launch GUI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Common defaults
    default_assets = []

    # Train
    pt = sub.add_parser("train", help="Train an agent (baseline or ADRL)")
    pt.add_argument("--data_dir", default=".", help="Folder containing live_*.csv")
    pt.add_argument("--assets", nargs="*", default=default_assets, help="List of tickers to trade (default: discovered)")
    pt.add_argument("--external", nargs="*", default=[], help="External feature columns (e.g., VIX_close)")
    pt.add_argument("--lookback", type=int, default=60)
    pt.add_argument("--initial_capital", type=float, default=10000.0)
    pt.add_argument("--tx_cost", type=float, default=0.001)
    pt.add_argument("--adr", action="store_true", help="Use ADRL reward (lambda & CVaR)")
    pt.add_argument("--timesteps", type=int, default=10000)
    pt.add_argument("--checkpoint_freq", type=int, default=5000)
    pt.add_argument("--models_dir", default="models")
    pt.add_argument("--logs_dir", default="logs")
    pt.add_argument("--model_name", default="sac_baseline_agent")

    # Eval
    pe = sub.add_parser("eval", help="Evaluate passive and (optionally) a saved model")
    pe.add_argument("--data_dir", default=".", help="Folder containing live_*.csv")
    pe.add_argument("--assets", nargs="*", default=default_assets)
    pe.add_argument("--external", nargs="*", default=[])
    pe.add_argument("--lookback", type=int, default=60)
    pe.add_argument("--initial_capital", type=float, default=10000.0)
    pe.add_argument("--tx_cost", type=float, default=0.001)
    pe.add_argument("--adr", action="store_true")
    pe.add_argument("--models_dir", default="models")
    pe.add_argument("--model_name", default="sac_baseline_agent")

    # GUI
    pg = sub.add_parser("gui", help="Launch the visualization app")

    return p.parse_args()


def main():
    args = parse_args()
    if args.cmd == "train":
        do_train(args)
    elif args.cmd == "eval":
        do_eval(args)
    elif args.cmd == "gui":
        do_gui(args)


if __name__ == "__main__":
    main()