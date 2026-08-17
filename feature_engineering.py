"""
Feature engineering: turns raw SIPRI year-by-year spending into
model-ready features per country.
"""

import numpy as np
import pandas as pd


def _engineer_row(row: pd.Series, recent_cols: list) -> pd.Series:
    vals = row[recent_cols].astype(float)
    vals_valid = vals.dropna()

    if len(vals_valid) < 3:
        return pd.Series({
            'latest_spend': np.nan, 'spend_cagr_5y': np.nan,
            'spend_volatility': np.nan, 'spend_yoy_latest': np.nan,
            'spend_trend_slope': np.nan,
        })

    latest = vals_valid.iloc[-1]
    first = vals_valid.iloc[0]
    n_periods = len(vals_valid) - 1
    cagr = (latest / first) ** (1 / n_periods) - 1 if first > 0 and n_periods > 0 else np.nan
    yoy = (vals_valid.iloc[-1] / vals_valid.iloc[-2] - 1) if len(vals_valid) >= 2 and vals_valid.iloc[-2] > 0 else np.nan
    vol = vals_valid.pct_change().dropna().std()
    x = np.arange(len(vals_valid))
    slope = np.polyfit(x, vals_valid.values, 1)[0] / (vals_valid.mean() + 1e-9)

    return pd.Series({
        'latest_spend': latest, 'spend_cagr_5y': cagr,
        'spend_volatility': vol, 'spend_yoy_latest': yoy,
        'spend_trend_slope': slope,
    })


def engineer_features(sipri: pd.DataFrame, recent_years_back: int = 10) -> pd.DataFrame:
    """Build spending-behaviour features from the wide SIPRI table.

    Uses only the most recent `recent_years_back` years so the model reflects
    current spending behaviour rather than the full 1960-2025 history.
    """
    year_cols_int = sorted(int(y) for y in sipri.columns if y != 'Country')
    cutoff = year_cols_int[-1] - recent_years_back + 1
    recent_cols = [y for y in sipri.columns if y != 'Country' and int(y) >= cutoff]

    feat = sipri.apply(lambda r: _engineer_row(r, recent_cols), axis=1)
    feat['Country'] = sipri['Country']

    feat['spend_share_global'] = feat['latest_spend'] / feat['latest_spend'].sum()
    feat['spend_rank_global'] = feat['latest_spend'].rank(ascending=False, method='min')
    feat['spend_rank_percentile'] = feat['latest_spend'].rank(pct=True, ascending=True)
    feat['cagr_rank_global'] = feat['spend_cagr_5y'].rank(ascending=False, method='min')

    return feat


FEATURE_COLUMNS = [
    'latest_spend', 'spend_cagr_5y', 'spend_volatility',
    'spend_yoy_latest', 'spend_trend_slope', 'spend_share_global',
    'spend_rank_global', 'spend_rank_percentile', 'cagr_rank_global',
]
