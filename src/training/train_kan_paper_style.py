#!/usr/bin/env python3
"""Patient-grouped grid search for the paper-style single-layer KAN."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (
    ROOT
    / "data/catboost_saved_data/training/mimic_cohort_NF_30_days/concatenate/minority/"
    / "feature_selection_True/feat_type_VMD/agg_interval_24h"
)
OUTPUT_PATH = ROOT / "experiments/kan_paper_style"
RANDOM_OVERSAMPLING_OUTPUT_PATH = ROOT / "experiments/kan_paper_style_random_oversampling"
sys.path.insert(0, str(ROOT / "src" / "models"))
from kan_paper_style import PaperStyleKAN  # noqa: E402


GRID_VALUES = (3, 5, 7, 10)
LEARNING_RATES = (3e-5, 1e-4, 3e-4, 1e-3)
WEIGHT_DECAYS = (0.0, 1e-5, 1e-4, 1e-3)
BATCH_SIZES = (64, 128, 256)
K_VALUE = 3
METRIC_NAMES = (
    "ROC_AUC",
    "PR_AUC",
    "Accuracy",
    "F1",
    "Precision",
    "Recall",
    "Specificity",
    "Prevalence",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_frame(value, name: str) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.reset_index(drop=True).copy()
    if isinstance(value, pd.Series):
        return value.reset_index(drop=True).to_frame(name=name)
    return pd.DataFrame(value)


def as_vector(value, name: str) -> np.ndarray:
    if isinstance(value, pd.DataFrame):
        if value.shape[1] > 1:
            matching = [
                column
                for column in value.columns
                if str(column).lower() in {name.lower(), "label", "subject_id"}
            ]
            if len(matching) != 1:
                raise ValueError(f"{name} should contain one column; found {list(value.columns)}")
            value = value[matching[0]]
        else:
            value = value.iloc[:, 0]
    if isinstance(value, pd.Series):
        value = value.to_numpy()
    return np.asarray(value).reshape(-1)


def random_oversample_minority(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate minority training rows at random until both classes are equal."""
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    groups = np.asarray(groups).reshape(-1)
    if len(x) != len(y) or len(y) != len(groups):
        raise ValueError("Oversampling inputs have misaligned rows, labels, and patient IDs")
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) != 2:
        raise ValueError("Random minority oversampling requires both binary classes")

    minority_label = labels[int(np.argmin(counts))]
    majority_count = int(np.max(counts))
    minority_indices = np.flatnonzero(y == minority_label)
    rows_to_add = majority_count - len(minority_indices)
    if rows_to_add <= 0:
        return x.astype(np.float32, copy=False), y.astype(np.float32)

    rng = np.random.RandomState(seed)
    duplicated_indices = rng.choice(minority_indices, size=rows_to_add, replace=True)
    x_balanced = np.concatenate([x, x[duplicated_indices]], axis=0)
    y_balanced = np.concatenate([y, y[duplicated_indices]], axis=0)
    order = rng.permutation(len(y_balanced))
    return x_balanced[order].astype(np.float32), y_balanced[order].astype(np.float32)


def output_path_for(oversample_random: bool) -> Path:
    return RANDOM_OVERSAMPLING_OUTPUT_PATH if oversample_random else OUTPUT_PATH


def load_fold(fold: int):
    def load(name: str):
        path = DATA_PATH / f"{name}__fold_{fold}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"Required prepared fold file was not found: {path}")
        return pd.read_pickle(path)

    x_train = as_frame(load("X_train"), "feature")
    x_val = as_frame(load("X_val"), "feature")
    x_test = as_frame(load("X_test"), "feature")
    for split, features in (("validation", x_val), ("test", x_test)):
        if list(features.columns) != list(x_train.columns):
            raise ValueError(f"{split} feature columns do not match training columns in fold {fold}")

    y_train = as_vector(load("Y_train"), "label").astype(np.int64)
    y_val = as_vector(load("Y_val"), "label").astype(np.int64)
    y_test = as_vector(load("Y_test"), "label").astype(np.int64)
    groups_train = as_vector(load("Sub_train"), "subject_id")
    if not (len(x_train) == len(y_train) == len(groups_train)):
        raise ValueError(f"Fold {fold}: training features, labels, and patient IDs differ in length")
    if len(x_val) != len(y_val) or len(x_test) != len(y_test):
        raise ValueError(f"Fold {fold}: validation or test feature/label counts differ")
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError(f"Fold {fold}: training labels must include both classes")
    if pd.isna(groups_train).any():
        raise ValueError(f"Fold {fold}: missing patient IDs in Sub_train")

    arrays = (x_train.to_numpy(), x_val.to_numpy(), x_test.to_numpy())
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError(f"Fold {fold}: features contain missing or non-finite values")
    return x_train, y_train, groups_train, x_val, y_val, x_test, y_test


def build_param_grid() -> list[dict]:
    return [
        {
            "grid": grid,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
        }
        for grid, learning_rate, weight_decay, batch_size in product(
            GRID_VALUES, LEARNING_RATES, WEIGHT_DECAYS, BATCH_SIZES
        )
    ]


def make_model(input_dim: int, params: dict, seed: int) -> PaperStyleKAN:
    # Initialize and adapt the spline grid on CPU, then move the model to its training device.
    return PaperStyleKAN(
        input_dim=input_dim,
        grid=int(params["grid"]),
        k=K_VALUE,
        seed=seed,
        device="cpu",
    )


def train_with_validation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    params: dict,
    epochs: int,
    patience: int,
    seed: int,
    device: str,
    verbose: bool = False,
):
    set_seed(seed)
    train_loader = DataLoader(
        TensorDataset(
            torch.as_tensor(x_train, dtype=torch.float32),
            torch.as_tensor(y_train, dtype=torch.float32),
        ),
        batch_size=int(params["batch_size"]),
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )
    val_x = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    val_y = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    model = make_model(x_train.shape[1], params, seed)
    sample_count = min(256, len(x_train))
    sample_indices = np.random.choice(len(x_train), size=sample_count, replace=False)
    model.update_grid(torch.as_tensor(x_train[sample_indices], dtype=torch.float32))
    model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    best_auc = -np.inf
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x).reshape(-1)
            loss = criterion(logits, batch_y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_y)
            seen += len(batch_y)

        model.eval()
        with torch.no_grad():
            val_logits = []
            for start in range(0, len(val_x), 512):
                val_logits.append(model(val_x[start : start + 512]).reshape(-1))
            logits = torch.cat(val_logits)
            val_loss = float(criterion(logits, val_y).item())
            val_probabilities = torch.sigmoid(logits).cpu().numpy()
        val_auc = float(roc_auc_score(y_val, val_probabilities))
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(seen, 1),
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
            }
        )

        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(
                f"Epoch {epoch:03d}/{epochs} | train_loss={running_loss / max(seen, 1):.5f} "
                f"val_loss={val_loss:.5f} val_ROC_AUC={val_auc:.5f}"
            )
        if stale_epochs >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    return model, float(best_auc), int(best_epoch), history, best_state


def predict_probabilities(model: PaperStyleKAN, x: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(x), 512):
            batch = torch.as_tensor(x[start : start + 512], dtype=torch.float32, device=device)
            logits = model(batch).reshape(-1)
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(probabilities, dtype=np.float64)


def calculate_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "ROC_AUC": float(roc_auc_score(y_true, probabilities)),
        "PR_AUC": float(average_precision_score(y_true, probabilities)),
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "F1": float(f1_score(y_true, predictions, zero_division=0)),
        "Precision": float(precision_score(y_true, predictions, zero_division=0)),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "Specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "Prevalence": float(np.mean(y_true)),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Threshold": 0.5,
    }


def run_fold(args) -> None:
    fold = args.fold
    output_path = output_path_for(args.oversample_random)
    fold_output = output_path / f"fold_{fold}"
    if fold_output.exists():
        raise FileExistsError(f"Refusing to overwrite existing fold output: {fold_output}")

    x_train_df, y_train, groups_train, x_val_df, y_val, x_test_df, y_test = load_fold(fold)
    x_train = x_train_df.to_numpy(dtype=np.float32)
    x_val = x_val_df.to_numpy(dtype=np.float32)
    x_test = x_test_df.to_numpy(dtype=np.float32)
    print(
        f"Fold {fold}: train rows={len(y_train)}, patients={len(pd.unique(groups_train))}, "
        f"positives={int(y_train.sum())}, validation rows={len(y_val)}, test rows={len(y_test)}"
    )

    splitter = StratifiedGroupKFold(
        n_splits=args.inner_splits,
        shuffle=True,
        random_state=args.seed,
    )
    inner_splits = list(splitter.split(x_train, y_train, groups=groups_train))
    param_grid = build_param_grid()
    sampling_label = "random minority oversampling to 1:1" if args.oversample_random else "no oversampling"
    print(
        f"Fold {fold}: {len(param_grid)} candidates, {args.inner_splits} patient-grouped inner splits; "
        f"one KAN layer, k={K_VALUE}, {sampling_label}"
    )

    candidate_rows = []
    for candidate_index, params in enumerate(param_grid):
        fold_scores = []
        fold_epochs = []
        for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(inner_splits):
            x_inner_train = x_train[inner_train_idx]
            y_inner_train = y_train[inner_train_idx]
            x_inner_val = x_train[inner_val_idx]
            y_inner_val = y_train[inner_val_idx]
            if len(np.unique(y_inner_val)) != 2:
                raise ValueError(f"Fold {fold}, inner fold {inner_fold}: validation split lacks a class")

            scaler = StandardScaler().fit(x_inner_train)
            x_inner_train_scaled = scaler.transform(x_inner_train).astype(np.float32)
            x_inner_val_scaled = scaler.transform(x_inner_val).astype(np.float32)
            run_seed = args.seed + fold * 1000 + candidate_index * 10 + inner_fold
            if args.oversample_random:
                x_fit, y_fit = random_oversample_minority(
                    x_inner_train_scaled,
                    y_inner_train,
                    groups_train[inner_train_idx],
                    seed=run_seed,
                )
            else:
                x_fit = x_inner_train_scaled
                y_fit = y_inner_train.astype(np.float32)
            _, best_auc, best_epoch, _, _ = train_with_validation(
                x_fit,
                y_fit,
                x_inner_val_scaled,
                y_inner_val.astype(np.float32),
                params=params,
                epochs=args.cv_epochs,
                patience=args.cv_patience,
                seed=run_seed,
                device=args.device,
            )
            fold_scores.append(best_auc)
            fold_epochs.append(best_epoch)

        row = {
            **params,
            "k": K_VALUE,
            "mean_inner_ROC_AUC": float(np.mean(fold_scores)),
            "std_inner_ROC_AUC": float(np.std(fold_scores, ddof=0)),
            "mean_best_epoch": float(np.mean(fold_epochs)),
        }
        row.update({f"inner_fold_{i}_ROC_AUC": score for i, score in enumerate(fold_scores)})
        candidate_rows.append(row)
        if (candidate_index + 1) % 12 == 0 or candidate_index + 1 == len(param_grid):
            print(
                f"Fold {fold}: completed {candidate_index + 1}/{len(param_grid)} candidates; "
                f"latest mean inner ROC-AUC={row['mean_inner_ROC_AUC']:.5f}"
            )

    best_row = max(candidate_rows, key=lambda row: row["mean_inner_ROC_AUC"])
    best_params = {
        "grid": int(best_row["grid"]),
        "k": K_VALUE,
        "learning_rate": float(best_row["learning_rate"]),
        "weight_decay": float(best_row["weight_decay"]),
        "batch_size": int(best_row["batch_size"]),
        "selection_metric": f"mean {args.inner_splits}-fold patient-grouped validation ROC-AUC",
        "oversampling": (
            "RandomOverSampler-style random duplication of minority rows to the majority count"
            if args.oversample_random
            else "none"
        ),
        "search_candidates": len(param_grid),
    }

    output_path.mkdir(parents=True, exist_ok=True)
    fold_output.mkdir(parents=False, exist_ok=False)
    pd.DataFrame(candidate_rows).to_csv(fold_output / "grid_search_results.csv", index=False)
    (fold_output / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")

    scaler = StandardScaler().fit(x_train)
    x_train_scaled = scaler.transform(x_train).astype(np.float32)
    x_val_scaled = scaler.transform(x_val).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)
    if args.oversample_random:
        x_fit, y_fit = random_oversample_minority(
            x_train_scaled, y_train, groups_train, seed=args.seed + fold
        )
        print(
            f"Fold {fold}: final training rows {len(y_train)} -> {len(y_fit)} after random oversampling; "
            "validation/test unchanged"
        )
    else:
        x_fit = x_train_scaled
        y_fit = y_train.astype(np.float32)
    model, best_val_auc, best_epoch, history, best_state = train_with_validation(
        x_fit,
        y_fit,
        x_val_scaled,
        y_val.astype(np.float32),
        params=best_params,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed + fold,
        device=args.device,
        verbose=True,
    )
    torch.save(best_state, fold_output / "best_model.pt")
    joblib.dump(scaler, fold_output / "scaler.joblib")
    pd.DataFrame(history).to_csv(fold_output / "training_history.csv", index=False)

    val_prob = predict_probabilities(model, x_val_scaled, args.device)
    test_prob = predict_probabilities(model, x_test_scaled, args.device)
    val_metrics = calculate_metrics(y_val, val_prob)
    test_metrics = calculate_metrics(y_test, test_prob)
    val_metrics["Best_Validation_ROC_AUC"] = best_val_auc
    val_metrics["Best_Epoch"] = best_epoch
    test_metrics["Best_Epoch"] = best_epoch
    test_metrics["Best_Validation_ROC_AUC"] = best_val_auc
    (fold_output / "validation_metrics.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    (fold_output / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"Labels": y_val, "Prob": val_prob}).to_csv(
        fold_output / "validation_predictions.csv", index=False
    )
    pd.DataFrame({"Labels": y_test, "Prob": test_prob}).to_csv(
        fold_output / "test_predictions.csv", index=False
    )
    metadata = {
        "fold": fold,
        "architecture": "single KAN layer followed by trainable scale and bias",
        "input_features": int(x_train.shape[1]),
        "train_rows": int(len(y_train)),
        "train_rows_after_oversampling": int(len(y_fit)),
        "oversampling": best_params["oversampling"],
        "train_unique_patients": int(len(pd.unique(groups_train))),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "inner_cv_splits": int(args.inner_splits),
        "search_candidates": len(param_grid),
        "selected_params": best_params,
        "device": args.device,
        "threshold": 0.5,
    }
    (fold_output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Fold {fold} test metrics at threshold 0.50: {json.dumps(test_metrics)}")
    print(f"Saved outputs to: {fold_output}")


def summarize_folds(oversample_random: bool) -> None:
    output_path = output_path_for(oversample_random)
    rows = []
    for fold in range(5):
        path = output_path / f"fold_{fold}" / "test_metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Fold {fold} results are not available yet: {path}")
        rows.append(json.loads(path.read_text(encoding="utf-8")))

    summary = {
        metric: {
            "mean": float(statistics.mean(row[metric] for row in rows)),
            "population_sd": float(statistics.pstdev(row[metric] for row in rows)),
        }
        for metric in METRIC_NAMES
    }
    (output_path / "five_fold_test_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Five-fold test metrics, mean ± population SD (threshold 0.50):")
    for metric, values in summary.items():
        print(f"{metric}: {values['mean']:.6f} ± {values['population_sd']:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Patient-grouped grid search for the paper-style single-layer KAN."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=range(5))
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--cv-epochs", type=int, default=30)
    parser.add_argument("--cv-patience", type=int, default=7)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--oversample-random",
        action="store_true",
        help="Randomly duplicate minority training rows to the majority count (1:1).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
    )
    args = parser.parse_args()
    if args.inner_splits < 2:
        parser.error("--inner-splits must be at least 2")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    torch.set_num_threads(3)
    return args


def main() -> None:
    args = parse_args()
    if args.summarize:
        summarize_folds(args.oversample_random)
    else:
        run_fold(args)


if __name__ == "__main__":
    main()
