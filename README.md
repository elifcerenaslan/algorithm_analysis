# Empirical & Theoretical Complexity Analysis of Machine Learning Algorithms

A reproducible single-host, CPU-only (`n_jobs=1`) benchmarking framework evaluating **Time**, **Space (Peak RAM)**, **Energy (Joules)**, and **Predictive Performance** across four core classification models: **Logistic Regression**, **Decision Tree (CART)**, **Random Forest**, and **k-Nearest Neighbors (k-NN)**.

## Team Members
- **Elif Ceren Aslan** — Benchmarking Pipeline, Profiling Instrumentation & Experimental Protocol
- **Aleyna Hilal Kurt** — Dataset Preprocessing, Visualization & Empirical Results Analysis
- **Sümeyye Pulat** — Theoretical Big-O Derivations, Literature Review & Paper Synthesis

## Project Structure
    algorithm_analysis/
    ├── data/                        # Stratified train/test splits (processed_splits.npz)
    ├── figures/                     # High-resolution (300 DPI) scaling and trade-off plots
    ├── results/
    │   ├── raw_results.csv          # Raw metrics for all 100 experimental runs
    │   ├── summary_results.csv      # Aggregated Mean ± Std metrics across 100 runs
    │   ├── system_info.txt          # Hardware/OS specifications and pip freeze
    │   └── environment_specs.json   # Machine-readable environment metadata
    ├── src/
    │   ├── preprocess.py            # Deterministic data cleaning, encoding, and scaling
    │   ├── benchmark_runner.py      # 100-run profiling loop (4 models x 5 fractions x 5 seeds)
    │   └── generate_plots.py        # Publication-ready Matplotlib figures
    ├── requirements.txt
    └── README.md

## Setup & Execution
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python src/preprocess.py
    python src/benchmark_runner.py
    python src/generate_plots.py

## Summary Results (100% Training Scale, N = 36,177)
| Model | Train Time (s) | Infer Time (ms) | Train RAM (MB) | Total Energy (J) | Accuracy (%) | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.847 ± 0.010 | 4.22 ± 0.53 | 1.18 ± 0.05 | 21.14 ± 0.48 | 84.60 ± 0.00 | 0.841 ± 0.000 |
| **Decision Tree** | 0.680 ± 0.125 | 8.30 ± 0.79 | 16.33 ± 0.00 | 18.93 ± 5.15 | 80.72 ± 0.07 | 0.809 ± 0.001 |
| **Random Forest** | 6.906 ± 0.022 | 521.03 ± 80.8 | 138.70 ± 0.73 | 130.58 ± 22.6 | 84.68 ± 0.07 | 0.842 ± 0.001 |
| **k-NN (k=5)** | 0.016 ± 0.001 | 749.83 ± 13.0 | 1.69 ± 0.00 | 23.67 ± 0.99 | 82.48 ± 0.01 | 0.821 ± 0.000 |

## Key Takeaways
- **Accuracy vs. Efficiency Frontier:** Logistic Regression achieves virtually identical predictive performance to Random Forest (84.60% vs. 84.68%) while requiring 117× less peak RAM, 123× lower inference latency, and 6.1× less total energy.
- **Lazy Learner Bottleneck:** k-NN exhibits near-instant training (0.016 s) but incurs the highest inference latency (749.83 ms) and inference energy (23.55 J, accounting for 99.5% of its total energy budget).

## Citation & License
This project was developed for academic research and coursework evaluation under the **CSE303 Algorithm Analysis** curriculum.
