from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "heart_disease.csv"

def load_heart_data(path=DATA_PATH):
    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
    else:
        try:
            from ucimlrepo import fetch_ucirepo
            ds = fetch_ucirepo(id=45)
            X = ds.data.features.copy()
            y = ds.data.targets.copy()
            df = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
        except Exception as e:
            raise FileNotFoundError(
                f"Place heart_disease.csv at {path}. Automatic UCI download failed: {e}"
            )
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    target_candidates = ["num", "target", "heartdisease", "heart_disease", "diagnosis"]
    target = next((c for c in target_candidates if c in df.columns), None)
    if target is None:
        # UCI ucimlrepo target may have a different original name; common CSV fallback.
        raise ValueError(f"Target column not found. Expected one of {target_candidates}; got {list(df.columns)}")
    df = df.rename(columns={target: "target"})
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df = df.dropna(subset=["target"]).copy()
    df["target"] = (df["target"] > 0).astype(int)
    # Convert '?' placeholders to missing values, then infer numeric columns.
    df = df.replace("?", np.nan)
    for c in df.columns:
        if c != "target":
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() > 0:
                df[c] = converted
    return df

def split_features_target(df):
    X = df.drop(columns="target")
    y = df["target"].astype(int)
    # Treat numeric-looking categorical UCI fields as categorical.
    categorical_names = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    categorical = [c for c in categorical_names if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    return X, y, numeric, categorical
