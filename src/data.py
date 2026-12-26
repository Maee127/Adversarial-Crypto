from pathlib import Path

import pandas as pd


PUBLISHED_COUNTS = {
    "transactions": 203_769,
    "edges": 234_355,
    "licit": 42_019,
    "illicit": 4_545,
    "unknown": 157_205,
}


def _read_csv(path, expected_columns):
    raw = pd.read_csv(path, header=None)
    if raw.empty:
        raise ValueError(f"{path} is empty")

    first = [str(value).strip().lower() for value in raw.iloc[0].tolist()]
    if any(value in {"txid", "txid1", "txid2", "class", "time_step"} for value in first):
        raw.columns = [str(value).strip() for value in raw.iloc[0].tolist()]
        return raw.iloc[1:].reset_index(drop=True)

    if len(expected_columns) != raw.shape[1]:
        raise ValueError(
            f"Unexpected number of columns in {path}: "
            f"expected {len(expected_columns)}, found {raw.shape[1]}"
        )
    raw.columns = expected_columns
    return raw


def _find_file(folder, name):
    matches = list(Path(folder).rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {folder}")
    return matches[0]


def _canonical_column(frame, candidates, description):
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    raise ValueError(f"Could not identify the {description} column in {list(frame.columns)}")


def load_elliptic(data_path):
    """Load Elliptic feature, label, and edge CSVs from a directory."""
    folder = Path(data_path)
    feature_path = _find_file(folder, "elliptic_txs_features.csv")
    labels_path = _find_file(folder, "elliptic_txs_classes.csv")
    edges_path = _find_file(folder, "elliptic_txs_edgelist.csv")

    features = _read_csv(feature_path, ["txId", "time_step"] + [f"feature_{i}" for i in range(1, 167)])
    labels = _read_csv(labels_path, ["txId", "class"])
    edges = _read_csv(edges_path, ["txId1", "txId2"])

    feature_id = _canonical_column(features, ["txid"], "transaction ID")
    step_col = _canonical_column(features, ["time_step", "timestep"], "time step")
    label_id = _canonical_column(labels, ["txid"], "label transaction ID")
    label_col = _canonical_column(labels, ["class", "label"], "class label")
    edge_from = _canonical_column(edges, ["txid1", "source"], "edge source")
    edge_to = _canonical_column(edges, ["txid2", "target"], "edge target")

    features = features.rename(columns={feature_id: "txId", step_col: "time_step"})
    labels = labels.rename(columns={label_id: "txId", label_col: "class"})
    edges = edges.rename(columns={edge_from: "txId1", edge_to: "txId2"})

    features["txId"] = pd.to_numeric(features["txId"], errors="raise").astype("int64")
    features["time_step"] = pd.to_numeric(features["time_step"], errors="raise").astype("int64")
    labels["txId"] = pd.to_numeric(labels["txId"], errors="raise").astype("int64")
    edges["txId1"] = pd.to_numeric(edges["txId1"], errors="raise").astype("int64")
    edges["txId2"] = pd.to_numeric(edges["txId2"], errors="raise").astype("int64")

    class_values = labels["class"].astype(str).str.strip().str.lower()
    mapped = class_values.map({"1": 1, "2": 0, "illicit": 1, "licit": 0})
    labels["class"] = mapped.astype("Int64")
    df = features.merge(labels[["txId", "class"]], on="txId", how="left", validate="one_to_one")
    df["class"] = df["class"].astype("Int64")

    numeric_features = [column for column in features.columns if column not in {"txId", "time_step"}]
    df[numeric_features] = df[numeric_features].apply(pd.to_numeric, errors="coerce")
    edges = edges.drop_duplicates().reset_index(drop=True)
    return df, edges


def validate_against_published(df, edges, strict=True):
    labels = df["class"].astype("string").str.lower()
    found = {
        "transactions": int(len(df)),
        "edges": int(len(edges)),
        "licit": int((labels == "0").sum()),
        "illicit": int((labels == "1").sum()),
        "unknown": int(labels.isna().sum()),
    }
    differences = {
        key: {"found": found[key], "published": expected}
        for key, expected in PUBLISHED_COUNTS.items()
        if found[key] != expected
    }
    found["matches_published"] = not differences
    if differences and strict:
        details = "; ".join(
            f"{key}: found {values['found']}, expected {values['published']}"
            for key, values in differences.items()
        )
        raise ValueError(f"Dataset counts differ from the published Elliptic counts ({details})")
    if differences:
        found["differences"] = differences
    return found


def feature_columns(df):
    excluded = {"txId", "time_step", "class", "label"}
    return [
        column
        for column in df.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(df[column])
    ]


def make_splits(df, train_steps, calib_steps, test_windows):
    def select_steps(bounds):
        low, high = bounds
        return df[df["time_step"].between(low, high)].copy()

    train = select_steps(train_steps)
    calib = select_steps(calib_steps)
    tests = {name: select_steps(bounds) for name, bounds in test_windows.items()}

    def labeled(frame):
        return frame[frame["class"].notna()].copy()

    return {
        "train": labeled(train),
        "calib": labeled(calib),
        "tests": {name: labeled(frame) for name, frame in tests.items()},
        "all_tests": tests,
        "feature_columns": feature_columns(df),
    }


def describe_splits(splits):
    rows = []
    for name in ("train", "calib"):
        frame = splits[name]
        rows.append({
            "split": name,
            "transactions": len(frame),
            "illicit": int((frame["class"] == 1).sum()),
            "licit": int((frame["class"] == 0).sum()),
        })
    for name, frame in splits["tests"].items():
        rows.append({
            "split": name,
            "transactions": len(frame),
            "illicit": int((frame["class"] == 1).sum()),
            "licit": int((frame["class"] == 0).sum()),
        })
    return pd.DataFrame(rows).set_index("split")
