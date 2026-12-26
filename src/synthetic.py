from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_elliptic(output_dir, n_per_step=500, seed=0):
    """Create a small Elliptic-shaped CSV dataset for notebook smoke tests."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, labels, edges = [], [], []
    tx_id = 1
    for step in range(1, 50):
        illicit_probability = 0.12 if step < 43 else 0.08
        for _ in range(n_per_step):
            illicit = int(rng.random() < illicit_probability)
            feature_values = rng.normal(size=166)
            feature_values[0] += 1.5 * illicit
            rows.append([tx_id, step, *feature_values])
            labels.append([tx_id, "1" if illicit else "2"])
            if tx_id > 1 and rng.random() < 0.4:
                edges.append([tx_id, int(rng.integers(1, tx_id))])
            tx_id += 1
    pd.DataFrame(rows).to_csv(output_dir / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame(labels, columns=["txId", "class"]).to_csv(
        output_dir / "elliptic_txs_classes.csv", index=False
    )
    pd.DataFrame(edges, columns=["txId1", "txId2"]).to_csv(
        output_dir / "elliptic_txs_edgelist.csv", index=False
    )
    return output_dir
