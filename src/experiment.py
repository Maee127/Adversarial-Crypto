import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SWEEP_BUDGETS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def _make_model(model_name, seed):
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def _probabilities(model, x):
    return model.predict_proba(x)[:, 1]


def _decision_threshold(y, probability):
    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], probability)))
    scores = [f1_score(y, probability >= threshold, zero_division=0) for threshold in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def _signals(model, x, probability, model_name):
    margin_uncertainty = 1.0 - 2.0 * np.abs(probability - 0.5)
    if model_name == "rf":
        tree_probabilities = np.vstack([tree.predict_proba(x)[:, 1] for tree in model.estimators_])
        disagreement = tree_probabilities.std(axis=0)
    else:
        disagreement = margin_uncertainty
    return {"margin": margin_uncertainty, "tree_disagreement": disagreement}


def _metrics(y, pred, defer, score=None):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    defer = np.asarray(defer, dtype=bool)
    answered = ~defer
    illicit = y == 1
    return {
        "precision": float(precision_score(y[answered], pred[answered], zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "pr_auc": (
            float(average_precision_score(y, pred if score is None else score))
            if len(np.unique(y)) > 1 else float("nan")
        ),
        "deferral_rate": float(defer.mean()),
        "risk_on_answered": float(np.mean(y[answered] != pred[answered])) if answered.any() else 0.0,
        "wrong_and_undeferred": int(np.sum((y != pred) & answered)),
        "silent_miss_rate": float(np.sum(illicit & (pred == 0) & answered) / max(np.sum(illicit), 1)),
        "review_precision_errors": float(np.mean(y[defer] != pred[defer])) if defer.any() else 0.0,
        "review_precision_illicit": float(np.mean(y[defer] == 1)) if defer.any() else 0.0,
        "n": int(len(y)),
        "n_illicit": int(np.sum(illicit)),
    }


def _budget_mask(scores, budget, largest_is_uncertain):
    count = min(int(np.floor(len(scores) * budget)), len(scores))
    defer = np.zeros(len(scores), dtype=bool)
    if count:
        order = np.argsort(scores)
        if largest_is_uncertain:
            order = order[::-1]
        defer[order[:count]] = True
    return defer


def run_experiment(splits, seed=0, budget=0.10, model_name="rf", keep_arrays=False):
    train, calib = splits["train"], splits["calib"]
    columns = splits["feature_columns"]
    if train.empty or calib.empty:
        raise ValueError("Training and calibration splits must both contain labeled transactions")
    x_train = train[columns].fillna(0).to_numpy()
    y_train = train["class"].astype(int).to_numpy()
    x_calib = calib[columns].fillna(0).to_numpy()
    y_calib = calib["class"].astype(int).to_numpy()
    model = _make_model(model_name, seed)
    model.fit(x_train, y_train)
    calibration_probability = _probabilities(model, x_calib)
    threshold = _decision_threshold(y_calib, calibration_probability)
    calibration_signals = _signals(model, x_calib, calibration_probability, model_name)
    gate_thresholds = {
        name: float(np.quantile(scores, 1.0 - budget)) if budget > 0 else float("inf")
        for name, scores in calibration_signals.items()
    }

    window_rows, step_rows, sweep_rows, arrays = [], [], [], {}
    for window, frame in splits["tests"].items():
        if frame.empty:
            continue
        x_test = frame[columns].fillna(0).to_numpy()
        y = frame["class"].astype(int).to_numpy()
        pred_probability = _probabilities(model, x_test)
        pred = (pred_probability >= threshold).astype(int)
        signals = _signals(model, x_test, pred_probability, model_name)

        defer_masks = {"no_gate": np.zeros(len(frame), dtype=bool)}
        for name, scores in signals.items():
            defer_masks[name] = _budget_mask(scores, budget, largest_is_uncertain=True)
        for signal, defer in defer_masks.items():
            window_rows.append({
                "window": window,
                "signal": signal,
                **_metrics(y, pred, defer, score=pred_probability),
            })
            arrays[(window, signal)] = (y, pred, defer)

        for step, indices in frame.groupby("time_step").indices.items():
            idx = np.asarray(indices)
            step_result = {"time_step": int(step), "n_illicit": int(np.sum(y[idx] == 1))}
            step_result["recall_no_gate"] = _metrics(
                y[idx], pred[idx], np.zeros(len(idx), dtype=bool),
                score=pred_probability[idx],
            )["recall"]
            for signal, defer in defer_masks.items():
                if signal == "no_gate":
                    continue
                metric = _metrics(y[idx], pred[idx], defer[idx], score=pred_probability[idx])
                step_result[f"deferral_{signal}"] = metric["deferral_rate"]
                step_result[f"silent_miss_{signal}"] = metric["silent_miss_rate"]
                step_result[f"wrong_undeferred_{signal}"] = metric["wrong_and_undeferred"]
            step_rows.append(step_result)

        for sweep_budget in SWEEP_BUDGETS:
            no_defer = np.zeros(len(frame), dtype=bool)
            sweep_rows.append({"window": window, "signal": "no_gate", "budget": sweep_budget,
                               **_metrics(y, pred, no_defer, score=pred_probability)})
            for signal, scores in signals.items():
                defer = _budget_mask(scores, sweep_budget, largest_is_uncertain=True)
                sweep_rows.append({"window": window, "signal": signal, "budget": sweep_budget,
                                   **_metrics(y, pred, defer, score=pred_probability)})

    return {
        "windows": pd.DataFrame(window_rows),
        "steps": pd.DataFrame(step_rows),
        "sweep": pd.DataFrame(sweep_rows),
        "meta": {
            "decision_threshold": threshold,
            "calib_f1": float(f1_score(y_calib, calibration_probability >= threshold, zero_division=0)),
            "gate_thresholds": gate_thresholds,
        },
        "arrays": arrays if keep_arrays else {},
    }
