"""Loading, cleaning and splitting freMTPL2 (frequency + severity)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CATS = ["Area", "VehBrand", "VehGas", "Region"]


def fetch_raw():
    """Download from OpenML once; cache as parquet."""
    DATA_DIR.mkdir(exist_ok=True)
    fp, sp = DATA_DIR / "freq.parquet", DATA_DIR / "sev.parquet"
    if not (fp.exists() and sp.exists()):
        from sklearn.datasets import fetch_openml
        freq = fetch_openml(data_id=41214, as_frame=True, data_home=str(DATA_DIR / "openml")).frame
        sev = fetch_openml(data_id=41215, as_frame=True, data_home=str(DATA_DIR / "openml")).frame
        freq.to_parquet(fp); sev.to_parquet(sp)
    return pd.read_parquet(fp), pd.read_parquet(sp)


def build(freq, sev):
    """Join, check and clean. Returns (frame, notes dict)."""
    notes = {}
    freq = freq.copy(); sev = sev.copy()
    freq["IDpol"] = freq["IDpol"].astype(float).astype(int)
    sev["IDpol"] = sev["IDpol"].astype(float).astype(int)
    amt = sev.groupby("IDpol")["ClaimAmount"].sum()
    df = freq.merge(amt, how="left", left_on="IDpol", right_index=True)
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0)
    df["ClaimNb"] = df["ClaimNb"].astype(float)
    notes["rows"] = len(df)
    notes["sev_rows_not_in_freq"] = int((~sev.IDpol.isin(freq.IDpol)).sum())
    # claims reported but no amount
    mask = (df.ClaimNb > 0) & (df.ClaimAmount <= 0)
    notes["claims_without_amount"] = int(mask.sum())
    df.loc[mask, "ClaimNb"] = 0.0       # documented choice: treat as no claim
    # amounts but zero count
    notes["amount_without_claimnb"] = int(((df.ClaimNb == 0) & (df.ClaimAmount > 0)).sum())
    notes["exposure_gt1"] = int((df.Exposure > 1).sum())
    df["Exposure"] = df["Exposure"].clip(upper=1.0)
    notes["max_ClaimNb"] = int(df.ClaimNb.max())
    notes["ClaimNb_gt4"] = int((df.ClaimNb > 4).sum())
    for c in CATS:
        df[c] = df[c].astype(str).str.strip("'\" ").astype("category")
    for c in ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]:
        df[c] = df[c].astype(float)
    return df.reset_index(drop=True), notes


def split(df, seed=SEED):
    tr, te = train_test_split(df, test_size=0.25, random_state=seed)
    return tr.reset_index(drop=True), te.reset_index(drop=True)
