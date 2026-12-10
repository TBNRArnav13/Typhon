<div align="center">

# 🌪️ Typhon IDS
### Real-Time Neuromorphic-Tensor Hybrid Intrusion Detection System for Adaptive DoS/DDoS Mitigation

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-18534F?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=for-the-badge)](LICENSE)
[![CI Status](https://img.shields.io/badge/build-passing-success?style=for-the-badge&logo=githubactions)](.github/workflows/ci.yml)

<p align="center">
  <b>Typhon</b> is an edge-optimized, hybrid Deep Flow Inspection (DFI) intrusion detection framework designed to detect signature-based volumetric DDoS attacks and evasive, zero-day protocol shifts at microsecond latencies.
</p>

[Product Overview](#-product-overview) •
[Architecture](#-system-architecture) •
[Performance Benchmarks](#-performance-benchmarks) •
[Quick Start](#-quick-start) •
[CLI Usage](#-cli-usage-guide) •
[Directory Layout](#-directory-layout) •
[License](#-license)

</div>

---

## 🛡️ Product Overview

Traditional network intrusion detection systems (NIDS) face a fundamental trade-off:
- **Supervised classifiers** (e.g., Random Forest, XGBoost) offer exceptional speed and accuracy on known signatures, but suffer severe performance collapse (recall dropping to <65%) when facing novel attack vectors or out-of-distribution protocol shifts.
- **Unsupervised anomaly detectors** (e.g., AutoEncoders) can detect zero-day deviations, but struggle with high false positive rates and higher computational overhead.

**Typhon** bridges this gap by deploying an intelligent multi-stage pipeline:
1. **Lightweight Supervised Fast-Path**: Inspects high-confidence traffic with XGBoost in **$487.74\ \mu\text{s}$** mean latency (with C2E2 early exit at $p_{\text{xgb}} > 0.995$).
2. **Deep Neuromorphic & Tensor Analysis**: Dynamically routes suspicious, ambiguous, or drifted traffic through:
   - **Continuous-Time Dynamic Graph Neural Network (CT-DGNN)** using Liquid Time-Constant (LTC) ODE cells solved via an exact analytical exponential integrator to track bounded per-host interaction states across irregular packet arrivals.
   - **Spatio-Temporal Tensor-Transformer (ST3)** unifying Kolmogorov-Arnold Network (KAN) cubic B-splines, multi-scale dilational Temporal Convolutions (TCN) with Transformer attention, and Frobenius-normalized Matrix Product State (MPS) tensor contractions, calibrated via Generalized Pareto Distribution (GPD) Extreme Value Theory (EVT).
3. **7D Contextual Bandit (DQN) Fusion**: Continuously fuses signals using a 7-dimensional state vector `[p_xgb, e_st3, H, ln(1+V), L_sys, Δ_JS, ||z_e||_2]` ($\gamma = 0.0$), maximizing zero-day recall while suppressing false alarms.
4. **Confidence-Calibrated Early Exit (C2E2)**: Delivers an effective weighted per-flow latency of **$1,734.64\ \mu\text{s}$** (**576.5 flows/second**) within a **25.71 MB** peak GPU VRAM footprint and **112,541** total neural parameters.

---

## ⚡ System Architecture

```text
                                  TYPHON IDS PIPELINE
  
   Raw Packets (.pcap) / Extracted Flows (.csv)
                        │
                        ▼
   ┌────────────────────────────────────────────────────────────┐
   │    Input Handler & Feature Extractor (33 DFI Attributes)   │
   └─────────────────────────────┬──────────────────────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 │                               │
                 ▼                               ▼
      ┌───────────────────────┐       ┌────────────────────┐
      │ Supervised Fast-Path  │       │ Concept Drift Check│
      │       (XGBoost)       │       │   (JS Divergence)  │
      └──────────┬────────────┘       └─────────┬──────────┘
                 │ p_xgb                        │
      [C2E2 Gating: p > 0.995]                  │
         ├────────────► Early Exit (488 µs)     │
         │                                      │
         ▼ (Uncertain / Drift Detected)         ▼
   ┌────────────────────────────────────────────────────────────┐
   │            Deep Neuromorphic & Tensor Branch               │
   │                                                            │
   │  ┌────────────────────────────┐  ┌──────────────────────┐  │
   │  │ CT-DGNN (Exact Exp. LTC)   │  │  ST3 AutoEncoder     │  │
   │  │  Irregular Inter-Arrivals  │  │  • KAN B-Splines     │  │
   │  │  Host Interaction Energy   │  │  • TCN + Attention   │  │
   │  │                            │  │  • Norm-MPS + EVT    │  │
   │  └──────────────┬─────────────┘  └──────────┬───────────┘  │
   │                 │                           │              │
   │                 │ Energy ||z_e||_2          │ EVT Error    │
   └─────────────────┼───────────────────────────┼──────────────┘
                     │                           │
                     └─────────────┬─────────────┘
                                   ▼
                     ┌───────────────────────────┐
                     │ 7D Contextual Bandit DQN  │
                     │ [p, e, H, ln(1+V), L,Δ,z] │
                     └─────────────┬─────────────┘
                                   │
                                   ▼
                     ┌───────────────────────────┐
                     │ Final Decision & MITRE    │
                     │ (Benign/Malicious/Alert)  │
                     └───────────────────────────┘
```

---

## 📊 Performance Benchmarks

Evaluated across **1.90 million network flows** (including a canonical **500,000-flow benchmark**, multi-tier traffic regimes, and protocol-specific corpora) from CIC-DDoS2019 under strict zero-leakage controls (timestamps, MACs, and IP addresses stripped from statistical learning):

### Detection Performance Comparison (500K Canonical Benchmark)

| Model / Pipeline | Accuracy | Precision | Recall | F1-Score | MCC | FPR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kitsune (AE Ensemble) | 84.51% | 95.88% | 50.53% | 66.18% | 0.6230 | 0.93% | 0.9082 |
| LUCID (1D-CNN) | 95.69% | 89.00% | 97.72% | 93.16% | 0.9023 | 5.18% | 0.9965 |
| E-GraphSAGE | 96.82% | 90.47% | 99.91% | 94.96% | 0.9288 | 4.51% | 0.9975 |
| Chimera (Static Priority) | 97.01% | 91.00% | 99.93% | 95.25% | 0.9330 | 4.24% | 0.9983 |
| Standalone XGBoost | **97.66%** | 92.83% | **99.93%** | **96.25%** | **0.9469** | 3.31% | **0.9994** |
| Standalone ST3 (GPD-EVT) | 93.44% | **98.90%** | 79.01% | 87.84% | 0.8441 | **0.38%** | 0.9376 |
| Static OR Fusion | 97.40% | 92.08% | **99.93%** | 95.85% | 0.9413 | 3.68% | 0.9986 |
| **Typhon (7D Full Hybrid)** | 97.42% | 92.15% | **99.93%** | 95.88% | 0.9417 | 3.65% | 0.9986 |

> **Key Advantage**: In strict cross-protocol zero-day evaluation (trained solely on Benign + TCP SYN and evaluated on nine unseen protocols), LUCID and E-GraphSAGE drop to **0.0%** recall and XGBoost collapses to **3.5%** on `DrDoS_NTP`, whereas Typhon sustains **97.6%–100.0%** recall across eight unseen reflection protocols (**76.6%** on `DrDoS_NetBIOS`). Under heavy Gaussian evasion ($\sigma = 0.20$), Typhon sustains **89.63%** recall versus **82.45%** for XGBoost.

### Latency & Throughput Profile (RTX 4070 Laptop GPU, CUDA-Synchronized)

| Pipeline Stage | Mean Latency | P95 Latency | Parameter / Disk Budget |
| :--- | :---: | :---: | :---: |
| Feature Scaling (RobustScaler) | $0.70\ \mu\text{s}$ | $0.84\ \mu\text{s}$ | — |
| Supervised Fast-Path (XGBoost) | $487.04\ \mu\text{s}$ | $1,857.75\ \mu\text{s}$ | Tree Booster |
| ST3 Tensor-Transformer Inference | $152.40\ \mu\text{s}$ | $533.86\ \mu\text{s}$ | 103,633 params ($433.6\text{ KB}$) |
| CT-DGNN Dynamic Graph Update | $1,631.06\ \mu\text{s}$ | $3,520.62\ \mu\text{s}$ | 3,976 params ($19.2\text{ KB}$) |
| 7D Contextual Bandit Selection | $2.05\ \mu\text{s}$ | $2.40\ \mu\text{s}$ | 4,932 params ($22.5\text{ KB}$) |
| **C2E2 Weighted Effective Latency** | **$1,734.64\ \mu\text{s}$** | **576.5 Flows/Sec** | **112,541 params ($25.71\text{ MB}$ Peak VRAM)** |

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python**: 3.10+ (verified on 3.10, 3.11, and 3.13)
- **OS**: Windows, Linux, or macOS
- **Hardware**: CPU supported; NVIDIA CUDA GPU recommended for high batch throughput.
- **Pretrained Weights**: Pre-packaged in `models_saved/` (~1.3 MB total, plug-and-play).

### 2. One-Click Setup

#### Windows
Run `run.bat`:
```cmd
run.bat
```

#### Linux / macOS
Run `run.sh`:
```bash
chmod +x run.sh
./run.sh
```

The script automatically initializes a virtual environment, installs dependencies from `requirements.txt`, and runs a detection smoke test on `data/sample_flows.csv`.

### 3. Manual Installation

```bash
# 1. Clone repository
git clone https://github.com/TBNRArnav13/Typhon.git
cd Typhon

# 2. Create virtual environment
python -m venv venv

# On Windows:
venv\Scripts\activate
# On Linux / macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Install as local editable package
pip install -e .
```

---

## 💻 CLI Usage Guide

Typhon provides an intuitive CLI via `main.py`:

### 1. Real-Time Detection & Reporting
Analyze network traffic from PCAP captures or flow CSV files:
```bash
python main.py --mode detect --file data/sample_flows.csv
```
**What happens**:
- Flows are parsed and standardized to 33 DFI features.
- Drift status and flow velocity are evaluated.
- Predictions and risk scores are generated.
- A human-readable Markdown summary report (`outputs/run_*/report/Report.md`) and structured JSON alert metrics (`Report.json`) are generated automatically.

### 2. Full Pipeline Training
Train the complete model stack from scratch (Scaler $\to$ ST3 $\to$ EVT $\to$ CT-DGNN $\to$ XGBoost $\to$ DQN RL-Fusion):
```bash
python main.py --mode train --config config.yaml
```

### 3. Comprehensive Evaluation
Evaluate trained models on custom test datasets:
```bash
python main.py --mode evaluate --file "Dataset/Testing CIC/Standardized_500K_Test_Set.csv"
```

### 4. Component Ablation Studies
Run comparative ablation experiments (KAN vs MLP, RoPE vs Sinusoidal, MPS vs Dense):
```bash
python main.py --mode ablation
```

### 5. Retrain the DQN RL-Fusion Agent
Fine-tune or retrain only the fusion decision policy on new traffic characteristics:
```bash
python retrain_rl.py
```

### 6. Run Latency Profiling Suite
Benchmark processing latency and throughput across hardware components:
```bash
python benchmarks/eval_latency_benchmarks.py
```

---

## 📁 Directory Layout

```text
Typhon/
├── .github/
│   └── workflows/
│       └── ci.yml                     # Multi-OS automated CI workflow
├── .gitignore                         # Hardened git ignore rules
├── .gitattributes                     # Normalizes line endings
├── LICENSE                            # Apache 2.0 License
├── CONTRIBUTING.md                    # Contribution guidelines
├── README.md                          # Product documentation
├── pyproject.toml                     # Modern Python build config
├── setup.py                           # Package installer script
├── requirements.txt                   # Production dependencies
├── run.bat                            # Windows one-click runner
├── run.sh                             # Linux/macOS one-click runner
├── config.yaml                        # System configuration & hyperparameters
├── main.py                            # Primary execution entry point
├── retrain_rl.py                      # Standalone DQN Fusion retrainer
│
├── models/                            # Core Neural Architectures
│   ├── __init__.py
│   ├── ct_dgnn.py                     # Continuous-Time Dynamic GNN (LTC ODE Cells)
│   ├── st3.py                         # Spatio-Temporal Tensor-Transformer (KAN, RoPE, MPS)
│   └── fusion.py                      # XGBoost wrapper and DQN RL-Fusion Engine
│
├── models_saved/                      # Lightweight Pretrained Weights (~1.3 MB)
│   ├── ct_dgnn.pt                     # Pre-trained CT-DGNN weights
│   ├── st3.pt                         # Pre-trained ST3 AutoEncoder weights
│   ├── rl_qnet.pt                     # Pre-trained DQN Agent weights
│   └── typhon_objects.pkl             # RobustScaler & EVT threshold parameters
│
├── src/                               # Ingestion & Preprocessing Modules
│   ├── __init__.py
│   ├── input_handler.py               # PCAP and CSV unified ingestion handler
│   ├── feature_extractor.py           # Scapy-based 33-feature flow extractor
│   ├── data_loader.py                 # Out-of-core streaming CSV loader
│   ├── drift_detector.py              # Jensen-Shannon statistical drift engine
│   ├── mitre_mapper.py                # MITRE ATT&CK tactical threat mapper
│   ├── reporting.py                   # Automated Markdown & JSON audit reporting
│   ├── create_standardized_500k_dataset.py # Zero-leakage dataset builder
│   └── utils.py                       # Hardware telemetry and logger utilities
│
├── benchmarks/                        # Performance & Verification Harnesses
│   ├── __init__.py
│   ├── eval_comprehensive_500k.py     # 500k flow validation benchmark
│   ├── eval_latency_benchmarks.py     # Microsecond latency profiling tool
│   ├── eval_st3_zeroday.py            # Zero-day anomaly benchmark
│   ├── run_scenario.py                # Multi-scenario traffic tests
│   ├── train_baselines.py             # Classical baseline models (RF, SVM, XGB)
│   ├── check_labels.py                # Dataset label validator
│   └── results/
│       └── baseline_results.json      # Serialized baseline evaluation results
│
├── data/                              # Flow Datasets & Samples
│   ├── README.md                      # Guide on full dataset setup
│   ├── sample_flows.csv               # 200-flow sample dataset for instant smoke testing
│   ├── raw/                           # Raw input mount (.gitkeep)
│   └── processed/                     # Preprocessed data mount (.gitkeep)
│
├── docs/                              # Technical Documentation & Guides
│   ├── README.md
│   ├── 1_User_Manual.md               # User operational manual
│   ├── 2_Technical_Documentation.md   # Deep technical specification
│   ├── Unified_DoS_DDoS_XGBoost_Kitsune_PRD.txt # Product Requirements Document
│   └── Typhon_Pipeline_Architecture.drawio # Editable Draw.io architecture diagram
│
├── outputs/                           # Benchmark Traces & Reports
│   ├── README.md
│   ├── standardized_500k_results.json # Verified 500k benchmark results
│   ├── latency_benchmark_results.json # Latency benchmarks per component
│   └── fresh_evaluation_results.json  # Concept drift evaluation traces
│
└── reports/                           # Verification & System Audit Reports
    ├── Typhon_Complete_Verification_and_Benchmarking_Report.md
    └── Typhon_Implementation_Plan.md
```

---

## 🎯 MITRE ATT&CK Threat Mapping

Typhon maps detected anomalies directly to the **MITRE ATT&CK for Enterprise** framework:

| Technique ID | Attack Vector | Detected Flow Characteristics | Mitigation Action |
| :--- | :--- | :--- | :--- |
| **T1498.001** | Direct Volumetric Floods | High packet rate, collapsed window sizes | Rate-limiting, IP sinkholing |
| **T1498.002** | Reflection / Amplification | Extreme byte-to-packet ratios (DNS, NTP, SSDP) | Upstream BGP Flowspec filter |
| **T1499.001** | OS State Exhaustion | SYN floods, anomalous forward IAT distributions | SYN cookies, TCP state tracking |
| **T1499.003** | Application Resource Exhaustion | HTTP GET/POST floods, anomalous payload lengths | WAF challenge, connection concurrency caps |

---

## 📄 License

This software is released under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for complete details.
