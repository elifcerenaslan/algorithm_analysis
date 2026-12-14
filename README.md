Experimental Analysis of Time, Space, Energy, and Performance Complexity in Machine Learning AlgorithmsCourse: CSE303 — Algorithm AnalysisInstitution: Department of Software Engineering, Istanbul Health and Technology UniversityTeam Members:Elif Ceren Aslan — Benchmarking Pipeline, Telemetry & Environment ProfilingAleyna Hilal Kurt — Data Preprocessing, Visualization & Empirical AnalysisSümeyye Pulat — Theoretical Asymptotic Complexity, Literature Review & Paper Synthesis📌 OverviewTraditional machine learning benchmarks focus predominantly on predictive metrics such as accuracy and F1-score, often overlooking hardware resource utilization and sustainability costs. This repository provides an end-to-end, deterministic benchmarking framework that empirically evaluates four foundational classification algorithms across time, peak memory (RAM), electrical energy (Joules), and predictive performance:Logistic Regression (Parametric linear classifier)Decision Tree (CART) (Non-parametric recursive tree partitioner)Random Forest (Bootstrap-aggregated ensemble of 100 trees)$k$-Nearest Neighbors ($k=5$) (Lazy instance-based distance learner)🗂️ Repository Structurealgorithm_analysis/
├── data/
│   └── processed_splits.npz      # Deterministic 80/20 stratified train-test splits (generated locally)
├── figures/
│   └── *.png                     # High-resolution (300 DPI) scaling and Pareto trade-off plots
├── results/
│   ├── summary_results.csv       # Aggregated Mean ± Std metrics across 100 runs
│   ├── system_info.txt           # Host hardware & software environment specification
│   └── environment_specs.json    # Machine-readable environment metadata
├── src/
│   ├── preprocess.py             # Data cleaning, encoding, scaling, and split serialization
│   ├── benchmark_runner.py       # 100-run single-threaded profiling pipeline (Time, RAM, Energy)
│   └── generate_plots.py         # Publication-grade figure generator
├── requirements.txt              # Pinned Python dependencies
└── README.md                     # Project documentation
⚙️ Experimental Protocol & EnvironmentTo eliminate multi-threaded scheduling variance and cross-machine hardware noise, all experiments are executed on a single physical host under strict CPU-only, single-threaded isolation (n_jobs=1):Operating System: Windows 11 (Build 10.0.26300)Processor (CPU): AMD64 Family 25 Model 68 (8 Physical / 16 Logical Cores)System Memory (RAM): 15.26 GBPython Runtime: Python 3.14.6Core Libraries: scikit-learn 1.10.0, NumPy 2.5.5, SciPy 1.18.1, CodeCarbon 3.3.3, psutil 7.2.2Scaling & Reproducibility DesignDataset Split: 45,221 total samples partitioned into a stratified 80% training set ($N = 36,177$) and 20% test set ($M = 9,044$).Subset Scaling: Models are evaluated across 5 training fractions: 20% ($7,235$), 40% ($14,470$), 60% ($21,706$), 80% ($28,941$), and 100% ($36,177$).Statistical Robustness: Each configuration is repeated across 5 deterministic seeds ($\mathcal{S} = \{42, 100, 2026, 7, 99\}$), totaling 100 independent runs ($4 \text{ models} \times 5 \text{ fractions} \times 5 \text{ seeds}$).🚀 Quickstart & Reproduction1. Clone the Repository & Create Virtual Environmentgit clone https://github.com/<your-username>/algorithm_analysis.git
cd algorithm_analysis

python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
2. Install Dependenciespip install -r requirements.txt
3. Run Preprocessing, Benchmarking & Visualization# Step 1: Prepare deterministic train/test splits (saves to data/processed_splits.npz)
python src/preprocess.py

# Step 2: Execute the 100-run profiling pipeline (outputs results/summary_results.csv)
python src/benchmark_runner.py

# Step 3: Generate 300 DPI figures (outputs to figures/)
python src/generate_plots.py
📊 Summary of Key Empirical Results (100% Training Scale, $N = 36,177$)All values represent $\mu \pm \sigma$ across 5 random seeds:ModelTrain Time (s)Infer Time (ms)Train Peak RAM (MB)Total Energy (J)Accuracy (%)Macro F1-ScoreLogistic Regression$0.847 \pm 0.010$$4.22 \pm 0.53$$1.18 \pm 0.05$$21.14 \pm 0.48$$84.60 \pm 0.00$$0.8405 \pm 0.0000$Decision Tree$0.680 \pm 0.125$$8.30 \pm 0.79$$16.33 \pm 0.00$$18.93 \pm 5.15$$80.72 \pm 0.07$$0.8087 \pm 0.0008$Random Forest$6.906 \pm 0.022$$521.03 \pm 80.81$$138.70 \pm 0.73$$130.58 \pm 22.57$$84.68 \pm 0.07$$0.8424 \pm 0.0009$$k$-NN ($k=5$)$0.016 \pm 0.001$$749.83 \pm 12.97$$1.69 \pm 0.00$$23.67 \pm 0.99$$82.48 \pm 0.01$$0.8211 \pm 0.0001$Key TakeawaysAccuracy vs. Efficiency Frontier: Logistic Regression achieves virtually identical predictive performance to Random Forest ($84.60\%$ vs. $84.68\%$) while requiring $117\times$ less peak RAM, $123\times$ lower inference latency, and $6.1\times$ less total energy.Lazy Learner Bottleneck: $k$-NN exhibits near-instant training ($0.016\text{ s}$) but incurs the highest inference latency ($749.83\text{ ms}$) and inference energy ($23.55\text{ J}$, accounting for $99.5\%$ of its total energy budget).📄 Citation & LicenseThis project was developed for academic research and coursework evaluation under the CSE303 Algorithm Analysis curriculum.