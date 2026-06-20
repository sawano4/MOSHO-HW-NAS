<div align="center">

# MOSHO: Multi-Objective Shark Hunting Optimization for Hardware-Aware NAS

**A proposed discrete multi-objective search method for finding accurate, low-latency neural architectures across hardware platforms.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NAS-Bench-201](https://img.shields.io/badge/Search_space-NAS--Bench--201-6A5ACD)](https://arxiv.org/abs/2001.00326)
[![Objectives](https://img.shields.io/badge/Objectives-Accuracy_%E2%86%91_%7C_Latency_%E2%86%93-00897B)](#optimization-problem)

[MOSHO](#mosho-the-proposed-method) · [Quick start](#quick-start) · [Experiments](#running-experiments) · [Results](#included-results) · [Project structure](#project-structure)

</div>

This repository investigates **hardware-aware neural architecture search (HW-NAS)** as a multi-objective problem: maximize predictive accuracy while minimizing inference latency. It includes the proposed **MOSHO** algorithm, a reusable NAS experimentation framework, multiple comparison methods, a preprocessed benchmark of 15,625 NAS-Bench-201 architectures, and generated Pareto-front metrics and plots.

> [!IMPORTANT]
> **MOSHO is the proposed method in this project.** The other strategies are included as baselines or related search approaches for controlled evaluation.

## MOSHO: the proposed method

**MOSHO (Multi-Objective Shark Hunting Optimization)** adapts shark-hunting behavior to the discrete NAS-Bench-201 search space. Rather than moving continuous vectors and rounding them into architectures, MOSHO works directly on six categorical architecture genes.

Its search is built around four ideas:

- **Six complementary search operators:** patrol, scent tracking, circling, burst movement, crossover, and scouting balance local refinement with global exploration.
- **Online operator adaptation:** operator probabilities evolve with search progress, recent archive improvements, and a reward-based credit assigned to each operator.
- **Energy-aware population renewal:** successful sharks gain energy; unsuccessful sharks lose it. Low-energy sharks are replaced using archive-guided recombination or scouting.
- **Diversity-preserving Pareto archive:** non-dominated architectures are retained, sampled using crowding-based weights, and truncated without discarding valuable objective-space extremes.

```mermaid
flowchart LR
    A["Initialize discrete architectures"] --> B["Evaluate accuracy and latency"]
    B --> C["Update non-dominated archive"]
    C --> D["Adapt operator probabilities and credits"]
    D --> E["Apply shark search operator"]
    E --> F["Pareto-aware acceptance and energy update"]
    F --> G["Crowding-based archive maintenance"]
    G --> H{"Iteration limit reached?"}
    H -- No --> D
    H -- Yes --> I["Return diverse Pareto front"]
```

The implementation is in [`nas_framework/search_strategy.py`](nas_framework/search_strategy.py) as `MOSHOSearch`.

### Architecture encoding

Each candidate contains six genes—one operation for every edge in a NAS-Bench-201 cell:

| Gene value | Operation |
| ---: | --- |
| `0` | `none` |
| `1` | `skip_connect` |
| `2` | `nor_conv_1x1` |
| `3` | `nor_conv_3x3` |
| `4` | `avg_pool_3x3` |

## Optimization problem

For every architecture and deployment context, the evaluator returns:

| Objective | Direction | Source |
| --- | --- | --- |
| Test accuracy | Maximize ↑ | NAS-Bench-201 |
| Inference latency | Minimize ↓ | HW-NAS-Bench |

The bundled benchmark covers 18 deployment contexts formed by:

- **Datasets:** CIFAR-10, CIFAR-100, ImageNet16-120
- **Devices:** Edge GPU, Edge TPU, Eyeriss, FPGA, Pixel 3, Raspberry Pi 4

The framework uses Pareto dominance rather than collapsing accuracy and latency into a single fixed weighted score.

## Quick start

### Requirements

- Python 3.10 or newer
- A virtual environment is recommended

```bash
git clone https://github.com/sawano4/multiobjective-hw-nas-mosho.git
cd multiobjective-hw-nas-mosho

python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run a small MOSHO experiment:

```bash
python experiments/run_method_analysis.py \
  --method mosho \
  --runs 1 \
  --pop-size 20 \
  --budget 100 \
  --seed 42 \
  --results-root experiments/results_local
```

The bundled CSV is used by default, so no external benchmark download is required for this workflow.

> [!NOTE]
> For population-based methods such as MOSHO, `--budget` is converted into an iteration count using `budget // pop_size`. Initialization and energy-based replacements can make the recorded number of evaluations differ from the nominal budget. Consult the `evaluations` column in the generated Pareto CSV when reporting experiments.

## Running experiments

The main experiment runner evaluates one method repeatedly over every configured dataset × device context:

```bash
python experiments/run_method_analysis.py \
  --method mosho \
  --runs 20 \
  --pop-size 20 \
  --budget 5000 \
  --seed 42
```

### Available methods

Use one of the following values with `--method`:

| Method | Description |
| --- | --- |
| `mosho` | **Proposed Multi-Objective Shark Hunting Optimization** |
| `mowso` | Multi-Objective White Shark Optimizer |
| `nsga2` | NSGA-II-style evolutionary search |
| `pso` | Multi-objective particle swarm optimization |
| `apso_e` | Adaptive PSO with exploration mechanisms |
| `abc` | Artificial Bee Colony search |
| `abc_firefly` | Hybrid ABC–Firefly search |
| `firefly` | Firefly-based search |
| `hybrid_mbo` | Hybrid monarch butterfly optimization |
| `random` | Random/evolutionary baseline |
| `skyline` | Exhaustive skyline reference |
| `bruteforce` | Exact brute-force Pareto reference |

### CLI options

| Option | Default | Meaning |
| --- | ---: | --- |
| `--method` | `random` | Search strategy to evaluate |
| `--csv` | bundled benchmark CSV | Search space and benchmark data |
| `--runs` | `20` | Repetitions per context |
| `--pop-size` | `20` | Population/archive size |
| `--budget` | `60` | Nominal evaluation budget |
| `--seed` | `42` | Base random seed |
| `--results-root` | `experiments/results` | Output directory |

Each run produces:

- a combined Pareto-front CSV with architecture IDs, objectives, runtime, and evaluation count;
- per-run normalized hypervolume, IGD+, C-metric, and runtime values;
- context-level mean and standard deviation summaries;
- hypervolume and runtime boxplots, a context heatmap, and Pareto scatter plots.

## Using MOSHO from Python

```python
from nas_framework.benchmark_api import CSVBenchmarkAPI
from nas_framework.evaluator import Evaluator
from nas_framework.search_space import CSVSearchSpace
from nas_framework.search_strategy import MOSHOSearch

csv_path = "nas_benchmarks/datasets/nas_hw_search_space_bench.csv"
search_space = CSVSearchSpace(csv_path)
benchmark = CSVBenchmarkAPI(csv_path)
evaluator = Evaluator(benchmark, dataset="cifar100", device="edgegpu")

mosho = MOSHOSearch(
    search_space=search_space,
    evaluator=evaluator,
    pop_size=20,
    max_iterations=250,
    archive_size=20,
)
pareto_front = mosho.run()

for architecture in pareto_front:
    print(architecture.metadata["arch_id"], architecture.fitness)
```

## Included results

The repository includes ready-to-inspect outputs for MOSHO and the comparison methods. For example, the stored high-budget Edge GPU study contains 10 MOSHO runs for each of the three datasets and reports mean normalized hypervolumes of approximately `0.9993` (CIFAR-10), `0.9989` (CIFAR-100), and `0.9973` (ImageNet16-120).

![MOSHO hypervolume distributions across Edge GPU contexts](experiments/results_edgegpu_budget5000/mosho/hv_boxplot.png)

> [!CAUTION]
> The analysis runner constructs each method's reference front from the union of that method's runs. Its normalized hypervolume and IGD+ values are therefore useful for repeatability and within-method analysis, but should not be treated as a cross-method leaderboard unless all methods are recomputed against one shared reference front.

Useful MOSHO artifacts:

- [`experiments/results/mosho/`](experiments/results/mosho/) — all 18 dataset/device contexts
- [`experiments/results_edgegpu_budget5000/mosho/`](experiments/results_edgegpu_budget5000/mosho/) — higher-budget Edge GPU study
- [`mosho_context_metrics.csv`](experiments/results/mosho/mosho_context_metrics.csv) — aggregate context metrics
- [`mosho_pareto_front.csv`](experiments/results/mosho/mosho_pareto_front.csv) — discovered architectures and objective values

## Metrics

| Metric | Interpretation |
| --- | --- |
| Normalized hypervolume | Larger is better; measures dominated objective-space coverage relative to a reference front |
| IGD+ | Smaller is better; measures distance from the approximation to the reference front |
| C-metric | Larger means the candidate front dominates more points in the comparison front |
| Runtime | Wall-clock search time in seconds |

Metric implementations are available in [`utilities/metrics.py`](utilities/metrics.py).

## Benchmark data

The default file, [`nas_hw_search_space_bench.csv`](nas_benchmarks/datasets/nas_hw_search_space_bench.csv), contains all 15,625 NAS-Bench-201 cells with architecture metadata, six operation genes, test accuracies, and device-specific latencies. A typed Parquet variant and the source CSV containing missing latency values are also included.

> [!TIP]
> Use [`nas_benchmarks/impute_worst_case_latency.py`](nas_benchmarks/impute_worst_case_latency.py) when an experiment requires conservative replacement of missing latency measurements with each column's observed worst case.

## Project structure

```text
.
├── nas_framework/       # Search space, evaluators, Pareto utilities, and algorithms
├── nas_benchmarks/      # Bundled benchmark data and preprocessing utilities
├── experiments/         # Experiment runners, formal checks, results, and plots
├── utilities/           # Multi-objective metrics and plotting helpers
└── requirements.txt     # Python dependencies
```

The framework is modular: search strategies share common abstractions for selection, crossover, mutation, replacement, termination, population management, history tracking, and benchmark access. This makes MOSHO easier to evaluate against alternative optimizers under the same data and metric pipeline.
