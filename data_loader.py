"""
Data loading utilities for the Conflict Risk Model.

Reads:
  - SIPRI military expenditure workbook (country x year, 1949-2025)
  - ACLED Conflict Index workbook (country risk snapshot, Dec 2024-Nov 2025)

Both files are expected in the `data/raw/` folder. See README for source links.
"""

import numpy as np
import openpyxl
import pandas as pd

# Rows in the SIPRI sheet that are region/sub-region subtotal labels, not countries.
REGION_LABELS = [
    'East Asia', 'European Union', 'USSR', 'Yugoslavia', 'Czechoslovakia',
    'German Democratic Republic', 'Yemen, South', 'North America',
    'South America', 'Central America', 'Caribbean', 'Oceania',
    'Europe', 'Middle East', 'Asia & Oceania', 'Africa',
    'North Africa', 'sub-Saharan Africa', 'Central Africa',
    'East Africa', 'Southern Africa', 'West Africa',
    'South Asia', 'South East Asia', 'Central Asia',
    'World', 'World total',
]

# SIPRI country names -> ACLED country names, where they differ.
COUNTRY_NAME_MAP = {
    'Congo, DR': 'Democratic Republic of Congo',
    'Congo, Republic': 'Republic of Congo',
    "Cote d'Ivoire": 'Ivory Coast',
    'Czechia': 'Czech Republic',
    'Eswatini': 'eSwatini',
    'Gambia, The': 'Gambia',
    'Korea, North': 'North Korea',
    'Korea, South': 'South Korea',
    'Timor Leste': 'East Timor',
    'Türkiye': 'Turkey',
    'United States of America': 'United States',
    'Viet Nam': 'Vietnam',
    'Yemen, North': 'Yemen',
}


def load_sipri(path: str, min_year: int = 1960) -> pd.DataFrame:
    """Load and clean the SIPRI military expenditure workbook.

    Returns a wide DataFrame: one row per country, one column per year.
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb['Sheet1']
    rows = list(ws.iter_rows(min_row=6, max_row=ws.max_row, values_only=True))

    header = rows[0]
    years = [c for c in header[2:] if isinstance(c, int) and c >= min_year]
    year_start_idx = 2

    records = []
    for r in rows[1:]:
        country = r[0]
        if country is None or country == '' or country in REGION_LABELS:
            continue
        year_vals = r[year_start_idx:year_start_idx + len(years)]
        if all(v is None for v in year_vals):
            continue  # region/subregion label row with no data
        records.append([country] + list(year_vals))

    df = pd.DataFrame(records, columns=['Country'] + years)

    def clean(v):
        return float(v) if isinstance(v, (int, float)) else np.nan

    for y in years:
        df[y] = df[y].apply(clean)

    return df


def load_acled(path: str) -> pd.DataFrame:
    """Load the ACLED Conflict Index 'Results' sheet."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb['Results']
    rows = list(ws.iter_rows(min_row=1, max_row=ws.max_row, values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


def merge_datasets(sipri_features: pd.DataFrame, acled: pd.DataFrame) -> pd.DataFrame:
    """Merge engineered SIPRI features with ACLED risk labels on country name."""
    sipri_features = sipri_features.copy()
    sipri_features['Country_matched'] = sipri_features['Country'].replace(COUNTRY_NAME_MAP)
    merged = sipri_features.merge(
        acled, left_on='Country_matched', right_on='Country',
        how='inner', suffixes=('', '_acled')
    )
    return merged
