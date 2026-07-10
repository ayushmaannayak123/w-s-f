"""
=============================================================
Walmart Sales Forecasting -- Data Preparation
Merges train.csv + features.csv + stores.csv into one clean,
feature-engineered dataframe ready for modeling.
=============================================================
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
FEATURES_PATH = os.path.join(DATA_DIR, "features.csv")
STORES_PATH = os.path.join(DATA_DIR, "stores.csv")
CLEANED_PATH = os.path.join(DATA_DIR, "cleaned_data.parquet")

MARKDOWN_COLS = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three raw Kaggle CSVs. Raises a clear error if they're missing."""
    for path, name in [(TRAIN_PATH, "train.csv"), (FEATURES_PATH, "features.csv"), (STORES_PATH, "stores.csv")]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {name} at {path}. Download the Kaggle dataset "
                f"'Walmart Recruiting - Store Sales Forecasting' and place "
                f"train.csv, features.csv, and stores.csv into the data/ folder."
            )
    train = pd.read_csv(TRAIN_PATH, parse_dates=["Date"])
    features = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    stores = pd.read_csv(STORES_PATH)
    return train, features, stores


def merge_data(train: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Merge train + stores (on Store) + features (on Store, Date).

    Both `train` and `features` carry an IsHoliday column -- they agree on
    historical dates, so we keep train's version and drop the duplicate from
    the features merge to avoid an _x/_y column collision.
    """
    df = train.merge(stores, on="Store", how="left")
    df = df.merge(
        features.drop(columns=["IsHoliday"]),
        on=["Store", "Date"],
        how="left",
    )
    return df


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing markdowns, derive date-based features, sort chronologically."""
    df = df.copy()

    # Missing markdowns mean "no markdown ran that week", not "unknown" -- fill with 0.
    for col in MARKDOWN_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # A few CPI/Unemployment rows can be missing at the edges of the date range
    # (features.csv extends a bit past train.csv). Forward/back-fill per store
    # since these are slow-moving macro indicators, not noisy day-to-day values.
    for col in ["CPI", "Unemployment", "Temperature", "Fuel_Price"]:
        if col in df.columns:
            df[col] = df.groupby("Store")[col].transform(lambda s: s.ffill().bfill())

    # Date-derived features -- help the model learn seasonality.
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

    # Encode store Type (A/B/C) as a numeric category for tree models.
    df["Type"] = df["Type"].astype("category")
    df["Type_Code"] = df["Type"].cat.codes

    # IsHoliday as int (0/1) is easier for most model APIs than bool.
    df["IsHoliday"] = df["IsHoliday"].astype(int)

    df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    return df


def load_and_prepare_data(force_rebuild: bool = False) -> pd.DataFrame:
    """Main entry point. Returns the clean, merged dataframe -- loads from
    the cached parquet file if it already exists, unless force_rebuild=True."""
    if os.path.exists(CLEANED_PATH) and not force_rebuild:
        return pd.read_parquet(CLEANED_PATH)

    train, features, stores = load_raw_data()
    df = merge_data(train, features, stores)
    df = clean_and_engineer(df)

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_parquet(CLEANED_PATH, index=False)
    return df


if __name__ == "__main__":
    data = load_and_prepare_data(force_rebuild=True)
    print(f"Cleaned dataset shape: {data.shape}")
    print(data.head())
    print(f"\nSaved to: {CLEANED_PATH}")
