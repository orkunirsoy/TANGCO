# TANGCO

TANGCO learns how to distribute a limited budget of spare capacity across a network to improve robustness against overload cascades triggered by random node failures. This repository accompanies *TANGCO: Learning Topology-Aware Capacity Allocation for Overload-Based Cascading Failures*.

## Reproduce the paper

Run these commands from the repository root with Python 3.10 or later. The repository includes the processed results, so you can reproduce the figures and tables without a GPU or additional data.

```sh
python3 -m pip install -r requirements.txt
python3 reproduction/all.py
```

The scripts write Tables 1–9 to `build/paper/` and Figures 1, 3 and 4 to `build/figure1/`, `build/figure3/` and `build/effectiveness/`. [Figure 2](reproduction/figures/figure_2.pdf) is the original schematic.

To fit the nonlinear models and compile the LaTeX previews, run `python3 reproduction/all.py --pdf`. This requires R with `mgcv` and pdfLaTeX with `standalone`, `graphicx` and `booktabs`. The combined tables appear in `build/paper/preview_paper.pdf`. Install Times New Roman to match the plots in the paper.

## Use TANGCOpre

The pretrained policies allocate capacity on a new network without further training. To try the six-node example, set up a Python environment from the repository root. We tested the examples with Python 3.12.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-train.txt
export PYTHONPATH="$PWD/src:$PWD"
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1
python3 examples/allocate.py
```

Open `build/allocation.csv` to see each node’s load, spare capacity and total capacity. To use your own network, provide an undirected edge list with two integer columns and a separate file with one positive load per line in node order. Number nodes from zero and omit self-loops and isolated nodes.

```sh
python3 examples/allocate.py --edges edges.txt --loads loads.txt --budget 12000 --output build/mine.csv
```

The budget is the total spare capacity in load units. It defaults to 75% of total load. Training covered budget ratios from 0.5 to 1.

By default, the script simulates both policies for seed 0 and selects the one with higher AUC. Use `--anchor uniform` (Equal) or `--anchor lrfsa` (LR-FSA) to run a single policy. Seeds 1 and 2 are also available through `--seed`.

## Experiments and data

The [experiment guide](experiments/README.md) covers training, evaluation and timing. The [data guide](data/README.md) explains how to obtain the real networks and load data.

- [Results](results/) contain the scores and measurements used in the paper.
- [Pretrained models and fitted PLA parameters](checkpoints/) are available for transfer experiments.
- The [allocation index](allocations/instance/index.csv) identifies the selected allocation for each of 495 conditions and five seeds. Use the archive and key listed in each row to read spare capacities in node order with `numpy.load`.

To verify the release, run `python3 scripts/check_release.py`. In the training environment, run `python3 examples/check_benchmark.py` to compare a held-out example with the published scores or `python3 -m unittest discover -s tests` to run the tests.
