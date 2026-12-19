# Run the experiments

Run commands from the repository root in the [training environment](../README.md#use-tangcopre). In a new shell, activate the environment and set `export PYTHONPATH="$PWD/src:$PWD"`. For real networks and domain-derived loads, follow the [data guide](../data/README.md). CUDA runs require a CUDA build of PyTorch.

The sections follow the paper. Some directory names retain earlier question numbers. In the code, `global` denotes TANGCOpre and `uniform` denotes the Equal anchor. For PLA, `uniform` starts with equal weights on normalized risk, degree and load.

## RQ1. Instance training

Try two iterations on one synthetic graph with reduced sampling.

```sh
python3 scripts/run_gnn_sweep.py --manifest configs/gnn_uniform_B075.json --only er:01 --train-seeds 0 --iters 2 --k-train 1 --batch-size 2 --k-eval 1 --device cpu --results-root build/smoke --quiet
python3 experiments/rq1_effectiveness/summarize.py build/smoke
```

<details>
<summary>Run the full sweep</summary>

The full sweep covers 55 graphs, three load distributions, three budgets, two anchors and five seeds. Add `--dry-run` to the training command to list jobs.

```sh
set -e
for file in configs/gnn_*.json; do
  out="build/training/$(basename "$file" .json)"
  python3 scripts/run_gnn_sweep.py --manifest "$file" --results-root "$out" --skip-existing
  python3 experiments/rq1_effectiveness/summarize.py "$out"
done
```

</details>

### Selection and reporting

The main runs start at the anchor. Only trained checkpoints determine early stopping. After training, we keep the best checkpoint if its validation AUC exceeds the anchor’s on the same grid (seed 456, 30 failure sets per fraction). Otherwise we use the anchor.

Within each training seed, we select the candidate with higher AUC on seed 20261004, breaking ties in favor of Equal. We report its AUC on seed 999 and average across training seeds. Each evaluation uses 100 failure sets at each of 101 fractions from 0 to 0.5.

Compare `choices.csv` and `means.csv` across runs. The released candidate scores precede the validation comparison, while fresh runs record the allocation returned after it.

We count a win or loss when the two-sided 95% confidence interval for the AUC difference lies above or below zero. Otherwise the result is inconclusive. We use a one-sample t interval against a fixed reference and Welch’s interval for independently trained methods. These intervals capture training variation with graphs, loads and failure sets held fixed. T-LR has one fit per target, so its comparison with a fixed heuristic has no training interval.

## RQ2. Transfer

Check training on the CPU and evaluate one released TANGCOpre model.

```sh
python3 scripts/smoke_global.py
python3 experiments/rq2_transferability/eval_grid.py --anchor uniform --seed 0 --only er_r09
```

<details>
<summary>Evaluate or retrain all six TANGCOpre policies</summary>

Run both reporting and selection for all six policies. Realizations 09 and 10 are held out for family transfer. Realization 01 matches the PLA experiments.

```sh
dir=experiments/rq2_transferability
for anchor in uniform lrfsa; do
  for seed in 0 1 2; do
    python3 "$dir/eval_grid.py" --anchor "$anchor" --seed "$seed" --realizations 1 9 10
    python3 "$dir/eval_grid.py" --anchor "$anchor" --seed "$seed" --realizations 1 9 10 --config "$dir/config_pilot_new_sel.json"
  done
done
```

To retrain TANGCOpre, run `python3 experiments/rq2_transferability/run_global_tangcopre.py --anchor uniform --seed 0` for each anchor and seed. Each run uses 80 training graphs and 80 validation graphs over 10,000 iterations. Pass the corresponding `--checkpoint build/global/uniform_seed0/checkpoint.pt` to the evaluation script and give each pass a distinct `--out-tag`.

</details>

<details>
<summary>Run family transfer</summary>

For family transfer, the first command trains policies on realizations 01–08. The second evaluates the released policies. To evaluate new policies, change `--source-root` to `"build/within/$tag"`.

```sh
for load in uniform pareto; do
  tag="transfer_${load}_B075"
  python3 scripts/run_within_family_transfer.py --manifest "configs/$tag.json" --results-root "build/within/$tag"
  python3 scripts/run_cross_family_eval.py --manifest "configs/$tag.json" --source-root "checkpoints/family/$tag" --results-root "build/cross/$tag"
done
```

For each output directory, rescore the candidates with `python3 experiments/SelectionSplit/run_selection.py --stored-root build/cross/transfer_uniform_B075 --results-root build/selection`. Select within each seed as in RQ1. Transferred policies require simulations for selection but no training on the target.

</details>

## RQ3. Ablations and sensitivity

```sh
python3 experiments/rq4_gain_attribution/run.py free
python3 experiments/rq4_gain_attribution/run.py depth
```

Use `--dry-run` to list jobs. The depth experiment fixes each anchor in turn and uses only node load and degree. The paper reports Equal. The repository includes both anchors.

<details>
<summary>Run the sensitivity checks</summary>

For the eight cascade settings and the two training checks, preview the jobs and then run the full suite. Add `--case degree` to run only degree-proportional redistribution.

```sh
python3 experiments/robustness/run.py --dry-run
python3 experiments/robustness/run.py
```

To evaluate policies trained on random failures under a maximum-load attack, first run the uniform-load RQ1 sweep at budget ratio 0.75.

```sh
python3 experiments/MaxLoad/run_sweep.py --mode eval-stored --manifest experiments/MaxLoad/configs/maxload_equal_B075.json --stored-root build/training/gnn_uniform_B075
```

Keep the original anchor choice for this comparison. When retraining under maximum-load attacks, the same deterministic failure sets apply at validation, selection and reporting.

</details>

## RQ4. Fitted rules

The Brent search fits T-LR. The loop fits PLA (`additive_power`) separately on each target with CMA-ES.

```sh
python3 gamma_brent/run.py --dry-run
python3 gamma_brent/run.py --skip-existing
for load in uniform pareto bimodal; do
  for b in 0.5 0.75 1.0; do
    for band in uniform lrfsa; do
      python3 experiments/rq5_rule_discovery/run.py --load "$load" --budget-ratio "$b" --formula additive_power --band "$band" --seed 0 1 2 3 4 --skip-existing
    done
  done
done
python3 experiments/rq5_rule_discovery/select_rule.py
```

For a short PLA run, use seed 0 and add `--only er:1 --max-fevals 10 --results-root build/pla_smoke`.

For the supplementary transfer experiment, run `python3 experiments/PretrainedRule/train.py --anchor uniform --seed 0` followed by `python3 experiments/PretrainedRule/eval_to_real.py --anchor uniform --seed 0` for both anchors and seeds 0–2.

## RQ5. Computation time

The timing runs used an idle Tesla T4 with 16 CPU threads. Add `--only us_power` to the timing command for a single network.

```sh
export NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
timer=experiments/rq3_computational_cost/run_all_timing.py
python3 "$timer" --seed 0
for seed in 1 2; do python3 "$timer" --seed "$seed" --methods global rule instance; done
for seed in 3 4; do python3 "$timer" --seed "$seed" --methods rule instance; done
python3 scalability/generate_size_graphs.py
python3 scalability/run_train_timing.py --threads 16
python3 scalability/prepare_real5_graphs.py
python3 scalability/run_train_timing.py --manifest scalability/real5_suite_manifest.json --threads 16
```

Figure 1(b) includes setup, both searches and selection for instance TANGCO and PLA. Search time ends retrospectively at the best validation allocation. The last column of `build/figure1/figure_1b.csv` gives full runtimes. TANGCOpre includes both checkpoints, feature extraction and selection. Figure 1(c) estimates the cost of 200 iterations for one training run.

## Comparing results

Fresh runs leave the [published results](../results/) unchanged. Match runs by graph, load, budget, seed and anchor. Record the device and package versions, since these can affect scores and timings. Some versions of `cma` randomize seed 0.

We tested the CPU examples with Python 3.12, PyTorch 2.12, NumPy 2.4.6, SciPy 1.18.1, Numba 0.65.1, NetworkX 3.6.1 and cma 4.6.0.
