#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def seconds_since(start):
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(
        description="Train and benchmark LightGBM on the Kaggle credit card fraud dataset."
    )
    parser.add_argument("--data", default="creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument(
        "--output",
        default="benchmark_result.json",
        help="Path to write benchmark metrics as JSON",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} was not found. Download the dataset into this directory first."
        )

    total_start = time.perf_counter()

    load_start = time.perf_counter()
    df = pd.read_csv(data_path)
    load_time = seconds_since(load_start)

    if "Class" not in df.columns:
        raise ValueError("Expected target column 'Class' in the dataset.")

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.random_state,
        verbosity=-1,
    )

    train_start = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    training_time = seconds_since(train_start)

    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)

    # Warm up before measuring inference latency.
    one_row = X_test.iloc[[0]]
    model.predict_proba(one_row)

    one_row_start = time.perf_counter()
    model.predict_proba(one_row)
    inference_latency_ms = seconds_since(one_row_start) * 1000

    batch = X_test.head(min(1000, len(X_test)))
    batch_start = time.perf_counter()
    model.predict_proba(batch)
    batch_time = seconds_since(batch_start)
    inference_throughput_rows_per_sec = len(batch) / batch_time if batch_time else 0

    results = {
        "dataset_rows": int(len(df)),
        "dataset_features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "load_time_seconds": load_time,
        "training_time_seconds": training_time,
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "auc_roc": float(roc_auc_score(y_test, probability)),
        "accuracy": float(accuracy_score(y_test, prediction)),
        "f1_score": float(f1_score(y_test, prediction, zero_division=0)),
        "precision": float(precision_score(y_test, prediction, zero_division=0)),
        "recall": float(recall_score(y_test, prediction, zero_division=0)),
        "inference_latency_ms_1_row": inference_latency_ms,
        "inference_throughput_rows_per_sec_1000_rows": inference_throughput_rows_per_sec,
        "total_runtime_seconds": seconds_since(total_start),
    }

    output_path = Path(args.output)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("LightGBM benchmark complete")
    print(f"Dataset rows: {results['dataset_rows']}")
    print(f"Features: {results['dataset_features']}")
    print(f"Load time: {results['load_time_seconds']:.3f}s")
    print(f"Training time: {results['training_time_seconds']:.3f}s")
    print(f"Best iteration: {results['best_iteration']}")
    print(f"AUC-ROC: {results['auc_roc']:.6f}")
    print(f"Accuracy: {results['accuracy']:.6f}")
    print(f"F1-score: {results['f1_score']:.6f}")
    print(f"Precision: {results['precision']:.6f}")
    print(f"Recall: {results['recall']:.6f}")
    print(f"Inference latency, 1 row: {results['inference_latency_ms_1_row']:.3f} ms")
    print(
        "Inference throughput, 1000 rows: "
        f"{results['inference_throughput_rows_per_sec_1000_rows']:.2f} rows/s"
    )
    print(f"Wrote metrics to {output_path}")


if __name__ == "__main__":
    main()
