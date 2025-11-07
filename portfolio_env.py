import os
import glob
from typing import Dict, List, Set

import pandas as pd
import numpy as np
try:
    import gym
    from gym import spaces
except Exception:  # fallback for environments using gymnasium
    import gymnasium as gym
    from gymnasium import spaces

#
# --- MODULE 1: DATA PREPARATION ---
# (Re-using your utility functions)
#

def discover_markets(base_dir: str) -> Dict[str, str]:
    """Finds all 'live_*.csv' files in the given directory."""
    pattern = os.path.join(base_dir, "live_*.csv")
    files = glob.glob(pattern)
    markets: Dict[str, str] = {}
    for fp in files:
        name = os.path.basename(fp)
        try:
            parts = name.replace(".csv", "").split("_")
            # Ticker is the part after 'live_', e.g., 'live_TSLA.csv' -> 'TSLA'
            ticker = parts[1]
        except Exception:
            ticker = name
        markets[ticker] = fp
    return markets


def load_data(csv_path: str) -> pd.DataFrame:
    """Loads and standardizes a single CSV file."""
    df = pd.read_csv(csv_path)
    # Standardize column names
    df.columns = [c.strip().lower() for c in df.columns]
    
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
    elif "date" in df.columns:
        df = df.rename(columns={"date": "time"})
        df["time"] = pd.to_datetime(df["time"])
    else:
        # If no time, we can't align.
        raise ValueError(f"CSV {csv_path} has no 'time' or 'date' column.")

    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.sort_values("time")
    return df.reset_index(drop=True)


def create_master_dataframe(base_dir: str, assets_to_trade: List[str], external_data_tickers: List[str]) -> pd.DataFrame:
    """
    Loads all data, finds the common timeline, and merges everything
    into a single, aligned DataFrame.
    """
    print("Discovering markets...")
    market_files = discover_markets(base_dir)
    
    all_tickers = assets_to_trade + external_data_tickers
    markets_data: Dict[str, pd.DataFrame] = {}
    
    # 1. Load all required data
    for ticker in all_tickers:
        if ticker not in market_files:
            print(f"Warning: Ticker '{ticker}' not found in {base_dir}. Skipping.")
            continue
        print(f"Loading {ticker} from {market_files[ticker]}...")
        markets_data[ticker] = load_data(market_files[ticker])

    if not markets_data:
        raise FileNotFoundError("No valid market data was loaded. Check your 'live_*.csv' files.")

    # 2. Find common timeline (from your MultiChartSimulatorApp logic)
    print("Building common timeline...")
    sets: List[Set] = []
    for df in markets_data.values():
        if "time" in df.columns:
            sets.append(set(df["time"].astype("datetime64[ns]").tolist()))
    
    if not sets:
        raise ValueError("No time-based data found to align.")
        
    common_timeline = sorted(list(set.intersection(*sets)))
    print(f"Found {len(common_timeline)} common timestamps.")

    # 3. Build the master DataFrame
    master_df = pd.DataFrame(index=pd.to_datetime(common_timeline))
    
    all_feature_columns = []
    
    # 4. Join all data, renaming columns to be unique
    for ticker, df in markets_data.items():
        df_aligned = df.set_index("time").reindex(master_df.index)
        
        # Rename columns: "close" -> "TSLA_close"
        rename_map = {}
        for col in df_aligned.columns:
            new_col_name = f"{ticker}_{col}"
            rename_map[col] = new_col_name
            all_feature_columns.append(new_col_name)
            
        master_df = master_df.join(df_aligned.rename(columns=rename_map))

    # 5. Add any derived features (e.g., indicators)
    # --- TODO: Add RSI, MACD, etc. to the master_df here ---
    # Example: master_df['TSLA_RSI'] = ...
    
    # 6. Handle NaNs created by misaligned joins (e.g., weekends)
    # ffill() is crucial for training
    master_df = master_df.ffill().dropna()
    
    print(f"Master DataFrame created with {len(master_df)} rows and {len(master_df.columns)} columns.")
    return master_df

#
# --- MODULE 2: THE PORTFOLIO ENVIRONMENT ---
#

class PortfolioEnv(gym.Env):
    """
    A Gym environment for training a DRL agent on multi-asset portfolio rebalancing.

    State (Observation): A dictionary {"history", "weights"}
        - "history": (lookback_window, n_features) matrix of normalized market data
        - "weights": (n_assets + 1,) vector of current portfolio weights [cash, asset1, ...]

    Action: (n_assets + 1,) vector of *target* portfolio weights [cash, asset1, ...]
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, 
                 master_df: pd.DataFrame, 
                 assets_to_trade: List[str],
                 external_data_cols: List[str], # e.g., ['VIX_close', 'TSLA_sentiment']
                 lookback_window: int = 60,
                 initial_capital: float = 10000.0,
                 transaction_cost_pct: float = 0.001,
                 use_adrl: bool = True
                ):
        
        super().__init__()

        self.master_df = master_df
        self.assets_to_trade = assets_to_trade
        self.n_assets = len(assets_to_trade)
        
        self.lookback_window = lookback_window
        self.initial_capital = initial_capital
        self.transaction_cost_pct = transaction_cost_pct

        # --- Define Feature Columns ---
        self.price_cols = [f"{asset}_close" for asset in self.assets_to_trade]
        # Define all columns that will be fed to the agent
        self.feature_cols = [col for col in master_df.columns if col.startswith(tuple(assets_to_trade + external_data_cols))]
        self.n_features = len(self.feature_cols)

        # --- Define Action Space ---
        # Action: target weights [cash, asset1, asset2, ...]
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.n_assets + 1,), dtype=np.float32
        )

        # --- Define Observation Space ---
        self.observation_space = spaces.Dict({
            "history": spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.lookback_window, self.n_features), dtype=np.float32
            ),
            "weights": spaces.Box(
                low=0.0, high=1.0, shape=(self.n_assets + 1,), dtype=np.float32
            )
        })

        # --- Episode State Variables ---
        self.pointer = 0
        self.portfolio_value = self.initial_capital
        # [cash, asset1, asset2, ...]
        self.current_weights = np.zeros(self.n_assets + 1, dtype=np.float32)
        self.current_weights[0] = 1.0 # Start 100% in cash
        
        self.history_log = [] # for logging values/rewards
        self.return_history = [] # for CVaR calculation
        self.cvar_lookback = 20
        self.use_adrl = use_adrl
        # Risk aversion config (can be tuned)
        self.lambda_config = {
            "base": 1.0,
            "vix_threshold_1": 20.0,
            "lambda_multiplier_1": 1.5,
            "vix_threshold_2": 30.0,
            "lambda_multiplier_2": 2.0,
        }
        self.vix_col = "VIX_close"  # optional external feature

    def reset(self):
        """Resets the environment to the starting point."""
        # Start at the first valid point after the lookback window
        self.pointer = self.lookback_window
        self.portfolio_value = self.initial_capital
        self.current_weights.fill(0.0)
        self.current_weights[0] = 1.0
        self.history_log = []
        self.return_history = []
        
        return self._get_state()

    def _get_state(self):
        """
        Constructs the state dictionary from the current time step.
        """
        # 1. Get history
        # (pointer - lookback) up to (pointer - 1)
        history_slice = self.master_df.iloc[self.pointer - self.lookback_window : self.pointer]
        history_data = history_slice[self.feature_cols]
        
        # 2. Normalize history
        # Simple % change from the start of the window
        normalized_history = (history_data / history_data.iloc[0]) - 1.0
        
        return {
            "history": normalized_history.values.astype(np.float32),
            "weights": self.current_weights
        }

    def step(self, action: np.ndarray):
        """
        Executes one time step of the simulation.
        1. Applies transaction costs for rebalancing.
        2. Calculates market-driven portfolio value change.
        3. Calculates reward.
        4. Returns next state, reward, done, info.
        """
        
        # --- 1. Get Current State Info ---
        value_pre_trade = self.portfolio_value
        weights_pre_trade = self.current_weights
        
        # Get asset prices at the current time step (t)
        # These are the prices we trade at
        prices_t = self.master_df.iloc[self.pointer][self.price_cols].values
        
        # --- 2. Normalize Target Weights (Action) ---
        # Ensure action sums to 1 (Dirichlet distribution)
        target_weights = action / (np.sum(action) + 1e-10)

        # --- 3. Calculate Rebalancing (Transaction Costs) ---
        
        # Value of each holding before the trade
        # [cash_value, asset1_value, asset2_value, ...]
        values_pre_trade = weights_pre_trade * value_pre_trade
        
        # Target value of each holding
        values_target = target_weights * value_pre_trade
        
        # Calculate the delta (how much we need to buy/sell)
        # We only care about the assets, not the cash component
        trade_delta_values = values_target[1:] - values_pre_trade[1:]
        
        # Calculate total transaction cost
        total_trade_volume = np.sum(np.abs(trade_delta_values))
        transaction_cost = total_trade_volume * self.transaction_cost_pct
        
        # --- 4. Settle Trades & Advance Time ---
        # New portfolio value after paying costs
        value_post_trade = value_pre_trade - transaction_cost

        # Update portfolio weights to the new target
        self.current_weights = target_weights

        # Compute next index and check bounds before accessing t+1
        next_idx = self.pointer + 1
        if next_idx >= len(self.master_df):
            # Episode ends; no future prices to apply
            self.pointer = next_idx
            self.portfolio_value = value_post_trade
            reward = np.log(self.portfolio_value / value_pre_trade)
            self.history_log.append({
                "value": self.portfolio_value,
                "reward": reward
            })
            done = True
            info = {
                "portfolio_value": self.portfolio_value,
                "weights": self.current_weights,
                "transaction_cost": transaction_cost
            }
            return None, reward, done, info

        # Advance time to t+1 (safe)
        self.pointer = next_idx

        # --- 5. Calculate Market-Driven Value Change ---
        # Get asset prices at the *next* time step (t+1)
        prices_t_plus_1 = self.master_df.iloc[self.pointer][self.price_cols].values
        
        # Calculate price returns (how much each asset changed)
        # Add a '1.0' for the cash return (it doesn't change)
        price_returns = prices_t_plus_1 / prices_t
        market_returns = np.concatenate(([1.0], price_returns))
        
        # Apply market returns to our new holdings
        # (value_post_trade * self.current_weights) gives values at t
        # We multiply by returns to get values at t+1
        values_t_plus_1 = (value_post_trade * self.current_weights) * market_returns
        
        # Total portfolio value is the sum of all holdings
        self.portfolio_value = np.sum(values_t_plus_1)
        
        # --- 6. Calculate Reward (A-DRL ready) ---
        log_return = np.log(self.portfolio_value / value_pre_trade + 1e-12)
        self.return_history.append(log_return)
        if self.use_adrl:
            cvar_penalty = self._calculate_cvar(alpha=0.05)
            lambda_t = self._calculate_dynamic_lambda()
            reward = float(log_return - (lambda_t * cvar_penalty))
        else:
            cvar_penalty = 0.0
            lambda_t = 0.0
            reward = float(log_return)

        self.history_log.append({"value": self.portfolio_value, "reward": reward})

        # --- 7. Get Next State and Done Flag ---
        done = self.pointer >= len(self.master_df) - 1
        next_state = self._get_state() if not done else None

        info = {
            "portfolio_value": self.portfolio_value,
            "weights": self.current_weights,
            "transaction_cost": transaction_cost,
            "lambda_t": lambda_t,
        }
        
        return next_state, reward, done, info

    # --- Risk helpers ---
    def _calculate_cvar(self, alpha: float = 0.05) -> float:
        if len(self.return_history) < self.cvar_lookback:
            return 0.0
        recent = np.array(self.return_history[-self.cvar_lookback:])
        var = np.percentile(recent, alpha * 100)
        tail = recent[recent < var]
        if len(tail) == 0:
            return 0.0
        cvar = np.mean(tail)
        return -float(cvar)  # positive penalty

    def _calculate_dynamic_lambda(self) -> float:
        try:
            vix_val = float(self.master_df.iloc[self.pointer][self.vix_col])
        except Exception:
            return self.lambda_config["base"]
        if vix_val > self.lambda_config["vix_threshold_2"]:
            return self.lambda_config["base"] * self.lambda_config["lambda_multiplier_2"]
        if vix_val > self.lambda_config["vix_threshold_1"]:
            return self.lambda_config["base"] * self.lambda_config["lambda_multiplier_1"]
        return self.lambda_config["base"]

    def render(self, mode='human'):
        # For now, just print the current step's info
        print(f"Step: {self.pointer}")
        print(f"Portfolio Value: {self.portfolio_value:.2f}")
        print(f"Weights: {self.current_weights}")

    def close(self):
        pass

    # --- GUI helper methods ---
    def get_market_data_slice(self, ticker: str, start_idx: int, end_idx: int) -> pd.DataFrame:
        cols = [f"{ticker}_open", f"{ticker}_high", f"{ticker}_low", f"{ticker}_close", f"{ticker}_volume"]
        available = [c for c in cols if c in self.master_df.columns]
        if not available:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        slice_df = self.master_df[available].iloc[start_idx:end_idx].copy()
        rename_map = {f"{ticker}_open": "open", f"{ticker}_high": "high", f"{ticker}_low": "low", f"{ticker}_close": "close", f"{ticker}_volume": "volume"}
        slice_df.rename(columns=rename_map, inplace=True)
        # add time index for plotting alignment
        slice_df["time"] = self.master_df.index[start_idx:end_idx]
        return slice_df

    def get_timeline_length(self) -> int:
        return len(self.master_df)


if __name__ == "__main__":
    # Minimal demo to verify the environment works
    base_dir = os.path.dirname(os.path.abspath(__file__))
    assets_to_trade = ["AAPL", "AMZN", "TSLA"]
    external_data_tickers: List[str] = []

    print("Creating master dataframe...")
    master_df = create_master_dataframe(base_dir, assets_to_trade, external_data_tickers)

    env = PortfolioEnv(
        master_df=master_df,
        assets_to_trade=assets_to_trade,
        external_data_cols=[],
        lookback_window=60,
        initial_capital=1000.0,
        transaction_cost_pct=0.001,
    )

    state = env.reset()
    print("Environment reset. Starting demo episode...")
    steps = 0
    total_reward = 0.0
    done = False
    while not done and steps < 200:
        action = env.action_space.sample()  # random target weights
        next_state, reward, done, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        if steps % 20 == 0:
            print(f"Step {steps}: value={info['portfolio_value']:.2f} reward={float(reward):.6f}")
    print(f"Demo finished: steps={steps}, total_reward={total_reward:.6f}, final_value={env.portfolio_value:.2f}")