import numpy as np
import pandas as pd


class Backtesting:
    """Periodic momentum portfolio rebalancing backtester (long-only)."""

    def pflio(self, df_returns, m, x, period="monthly"):
        """Return periodic portfolio returns by holding top `m` assets and rotating out `x` worst each step.

        Args:
            df_returns: DataFrame with periodic return columns per asset.
            m: Target number of assets in the portfolio.
            x: Number of worst-performing assets to remove each period.
            period: Prefix for output return column name.
        """
        df = df_returns.copy()
        if df.empty or m <= 0:
            return pd.DataFrame(columns=[f"{period}_ret"])

        portfolio = []
        periodic_ret = [0.0]

        for i in range(len(df)):
            if portfolio:
                periodic_ret.append(float(df[portfolio].iloc[i, :].mean()))
                if x > 0:
                    bad_stocks = (
                        df[portfolio].iloc[i, :].sort_values(ascending=True)[:x].index.tolist()
                    )
                    portfolio = [t for t in portfolio if t not in bad_stocks]

            fill = max(0, m - len(portfolio))
            if fill > 0:
                available = [c for c in df.columns if c not in portfolio]
                new_picks = (
                    df[available].iloc[i, :].sort_values(ascending=False)[:fill].index.tolist()
                )
                portfolio = portfolio + new_picks

        return pd.DataFrame(np.array(periodic_ret, dtype=float), columns=[f"{period}_ret"])