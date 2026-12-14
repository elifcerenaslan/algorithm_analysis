import os
import json
import time
import platform
import subprocess
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

try:
    from codecarbon import EmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    HAS_CODECARBON = False

warnings.filterwarnings("ignore")

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed_splits.npz"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Experimental protocol constants
SEEDS = [42, 100, 2026, 7, 99]
TRAIN_FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]


def save_environment_specs():
    """Logs exact CPU, RAM, OS, and Python package specifications."""
    try:
        pip_freeze = subprocess.check_output(["pip", "freeze"], text=True)
    except Exception:
        pip_freeze = "pip freeze unavailable"

    mem = psutil.virtual_memory()
    specs = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(mem.total / (1024 ** 3), 2),
        "gpu": "No GPU used / CPU-only execution",
        "scikit_learn_version": sklearn.__version__,
        "codecarbon_available": HAS_CODECARBON,
    }

    json_path = RESULTS_DIR / "environment_specs.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=4)

    txt_path = RESULTS_DIR / "system_info.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=== HARDWARE & SOFTWARE ENVIRONMENT ===\n")
        for k, v in specs.items():
            f.write(f"{k}: {v}\n")
        f.write("\n=== INSTALLED PACKAGES (pip freeze) ===\n")
        f.write(pip_freeze)

    print(f"[INFO] Environment specs saved to {txt_path} and {json_path}")


def load_or_generate_dataset():
    """
    Loads Aleyna's preprocessed splits if available at data/processed_splits.npz.
    Falls back to a deterministic synthetic classification dataset for pipeline testing.
    """
    if DATA_PATH.exists():
        print(f"[INFO] Loading preprocessed dataset from {DATA_PATH}")
        data = np.load(DATA_PATH)
        return data["X_train"], data["X_test"], data["y_train"], data["y_test"]

    print("[WARN] data/processed_splits.npz not found. Generating fallback dataset (30,000 rows, 20 features) for testing...")
    X, y = make_classification(
        n_samples=30000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test


def get_models(seed: int):
    """Returns the 4 candidate classification models initialized with the given random seed."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
    }


def profile_step(func, *args, **kwargs):
    """
    Profiles wall-clock duration (seconds), peak Python/process RAM (MB),
    and energy consumption (Joules & kWh) for a single execution phase.
    """
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss

    tracker = None
    if HAS_CODECARBON:
        tracker = EmissionsTracker(
            save_to_file=False,
            log_level="error",
            tracking_mode="process",
        )
        tracker.start()

    tracemalloc.start()
    t_start = time.perf_counter()

    result = func(*args, **kwargs)

    duration_sec = time.perf_counter() - t_start
    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_after = process.memory_info().rss
    rss_delta_mb = max(0.0, (rss_after - rss_before) / (1024 ** 2))
    py_peak_mb = py_peak_bytes / (1024 ** 2)
    peak_ram_mb = max(rss_delta_mb, py_peak_mb)

    energy_kwh = 0.0
    co2_kg = 0.0
    if tracker is not None:
        co2_kg = tracker.stop() or 0.0
        energy_kwh = getattr(tracker.final_emissions_data, "energy_consumed", 0.0) or 0.0

    # 1 kWh = 3,600,000 Joules
    energy_joules = energy_kwh * 3_600_000.0

    metrics = {
        "time_sec": duration_sec,
        "peak_ram_mb": peak_ram_mb,
        "energy_kwh": energy_kwh,
        "energy_joules": energy_joules,
        "co2_kg": co2_kg,
    }
    return result, metrics


def run_benchmarks():
    save_environment_specs()
    X_train_full, X_test, y_train_full, y_test = load_or_generate_dataset()

    records = []
    total_runs = len(SEEDS) * len(TRAIN_FRACTIONS) * 4
    current_run = 0

    for frac in TRAIN_FRACTIONS:
        n_subset = int(len(X_train_full) * frac)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(X_train_full), size=n_subset, replace=False)
            X_sub = X_train_full[indices]
            y_sub = y_train_full[indices]

            models = get_models(seed)
            for model_name, model in models.items():
                current_run += 1
                print(
                    f"[{current_run}/{total_runs}] Size={int(frac*100)}% (n={n_subset}) | "
                    f"Seed={seed} | Model={model_name}"
                )

                # 1. Profile Training Phase (fit)
                _, train_metrics = profile_step(model.fit, X_sub, y_sub)

                # 2. Profile Inference Phase (predict)
                y_pred, infer_metrics = profile_step(model.predict, X_test)

                # 3. Predictive Performance Metrics
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
                rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
                f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

                records.append({
                    "Model": model_name,
                    "Train_Size_Pct": int(frac * 100),
                    "Train_Samples": n_subset,
                    "Seed": seed,
                    "Train_Time_s": train_metrics["time_sec"],
                    "Infer_Time_s": infer_metrics["time_sec"],
                    "Train_Peak_RAM_MB": train_metrics["peak_ram_mb"],
                    "Infer_Peak_RAM_MB": infer_metrics["peak_ram_mb"],
                    "Train_Energy_J": train_metrics["energy_joules"],
                    "Infer_Energy_J": infer_metrics["energy_joules"],
                    "Total_Energy_J": train_metrics["energy_joules"] + infer_metrics["energy_joules"],
                    "Accuracy": acc,
                    "Precision": prec,
                    "Recall": rec,
                    "F1_Score": f1,
                })

    raw_df = pd.DataFrame(records)
    raw_csv_path = RESULTS_DIR / "raw_results.csv"
    raw_df.to_csv(raw_csv_path, index=False)
    print(f"\n[SUCCESS] Raw results saved to {raw_csv_path}")

    # Aggregate Mean ± Std grouped by Model and Train_Size_Pct
    metric_cols = [
        "Train_Time_s",
        "Infer_Time_s",
        "Train_Peak_RAM_MB",
        "Infer_Peak_RAM_MB",
        "Train_Energy_J",
        "Infer_Energy_J",
        "Total_Energy_J",
        "Accuracy",
        "F1_Score",
    ]

    summary_rows = []
    for (model_name, pct, n_samples), group in raw_df.groupby(
        ["Model", "Train_Size_Pct", "Train_Samples"], sort=False
    ):
        row = {
            "Model": model_name,
            "Train_Size_Pct": pct,
            "Train_Samples": n_samples,
        }
        for col in metric_cols:
            mean_val = group[col].mean()
            std_val = group[col].std(ddof=1)
            row[f"{col}_Mean"] = round(mean_val, 6)
            row[f"{col}_Std"] = round(std_val, 6)
            row[f"{col}_Formatted"] = f"{mean_val:.4f} ± {std_val:.4f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = RESULTS_DIR / "summary_results.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"[SUCCESS] Aggregated summary saved to {summary_csv_path}")


if __name__ == "__main__":
    run_benchmarks()