# Run the experiments

Run the commands from the repository root with the [training environment](../README.md#use-tangcopre) active. Use `export PYTHONPATH="$PWD/src:$PWD"`. Only the real network runs and load variants need [external data](../data/README.md). For CUDA training, install a CUDA-enabled PyTorch build. Timings depend on the hardware and thread counts.

The CPU checks used Python 3.12, PyTorch 2.12, NumPy 2.4.6, SciPy 1.18.1, Numba 0.65.1, NetworkX 3.6.1 and cma 4.6.0. Fresh training can differ from the archived GPU runs. In particular, some cma versions randomize an input seed of zero. The stored scores and fitted coefficients are the reference for the paper.

The section numbers follow the final manuscript. Directory names retain their original numbering. RQ3 uses `rq4_gain_attribution` and the robustness scripts, RQ4 uses `rq5_rule_discovery`, and RQ5 uses `rq3_computational_cost`. Global denotes TANGCOpre.

## RQ1. Instance training and selection

Try two training iterations on one synthetic graph with reduced sampling.

```sh
python3 scripts/run_gnn_sweep.py --manifest configs/gnn_uniform_B075.json --only er:01 --train-seeds 0 --iters 2 --k-train 1 --batch-size 2 --k-eval 1 --device cpu --results-root build/smoke --quiet
python3 experiments/rq1_effectiveness/summarize.py build/smoke
```

Run all nine load and budget combinations with the full settings below. Add `--dry-run` to the training command to list jobs. Each manifest covers 55 graphs, two anchors and five training seeds. The complete sweep is expensive.

```sh
set -e
for file in configs/gnn_*.json; do
  out="build/training/$(basename "$file" .json)"
  python3 scripts/run_gnn_sweep.py --manifest "$file" --results-root "$out" --skip-existing
  python3 experiments/rq1_effectiveness/summarize.py "$out"
done
```

The main manifests set `post_training_anchor`. The output head starts at zero. Only trained checkpoints affect early stopping. The trainer then compares the best validation score with the exact anchor on the same band and falls back on ties or losses. Other training variants can retain the initial anchor during training. Validation uses 30 masks per point with seed 456. The standard training grid has 41 points and 32 masks per point refreshed every 50 iterations.

Each run writes a final allocation, scores and metadata. The summary command selects the higher selection AUC within each seed (20261004, Equal first on a tie) and uses its separate reporting AUC (999). Full evaluation uses 100 masks at 101 fractions. The output files are `choices.csv` and `means.csv`. Released main-grid candidate scores precede fallback. Fresh run scores describe the returned allocation after fallback. Compare the final choices and means.

## RQ2. Transfer

Run a two-step CPU training check and evaluate a released Global checkpoint on one target.

```sh
python3 scripts/smoke_global.py
python3 experiments/rq2_transferability/eval_grid.py --anchor uniform --seed 0 --only er_r09
```

For the full transfer grid, run both attacks for each released model. The second pass writes separate selection files. Realizations 09 and 10 are the family test cases. Realization 01 supplies the matched PLA comparison.

```sh
dir=experiments/rq2_transferability
for anchor in uniform lrfsa; do
  for seed in 0 1 2; do
    python3 "$dir/eval_grid.py" --anchor "$anchor" --seed "$seed" --realizations 1 9 10
    python3 "$dir/eval_grid.py" --anchor "$anchor" --seed "$seed" --realizations 1 9 10 --config "$dir/config_pilot_new_sel.json"
  done
done
```

To retrain, run `python3 experiments/rq2_transferability/run_global_tangcopre.py --anchor uniform --seed 0` for each of the six combinations. Use `--checkpoint build/global/uniform_seed0/checkpoint.pt` with the corresponding evaluation commands for fresh weights. Use a separate output tag for each pass. Global samples graph, load and budget tasks for 10,000 iterations. It uses 80 training and 80 validation graphs. The candidate models share the budget ratio as a context feature.

For family transfer, run both commands once per load. Use `--source er --target powerlaw_cm --anchors uniform --train-seeds 0` on the second command to test a single pair. The supplied source directory lets you skip training. To evaluate fresh weights, replace the source directory with the output of the first command.

```sh
for load in uniform pareto; do
  tag="transfer_${load}_B075"
  python3 scripts/run_within_family_transfer.py --manifest "configs/$tag.json" --results-root "build/within/$tag"
  python3 scripts/run_cross_family_eval.py --manifest "configs/$tag.json" --source-root "checkpoints/family/$tag" --results-root "build/cross/$tag"
done
```

Use `python3 experiments/SelectionSplit/run_selection.py --stored-root build/cross/transfer_uniform_B075 --results-root build/selection` on each transfer output directory to rescore the saved candidates. Select within a seed using the same independent selection protocol as RQ1. Use the released transfer CSVs for exact regeneration.

## RQ5. Computational cost

Use a dedicated CUDA host with 16 CPU threads. The original accelerator was a Tesla T4. Add `--only us_power` to time one network. The runner refuses busy hosts by default. Run each command on an idle machine.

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

The timing runner writes `timing.json` and `points.json` under `build/timing/`. Keep repeats separate. The published T-LR point uses the median-duration repeat on Oregon AS and AS1221 and retains both quality flags. For the published plot use `python3 reproduction/figures/figure_1.py`. The time to finish all targets differs from mean runtime. The weights-only checkpoint files in this release are smaller than the original training files, so cold load time can change.

## RQ3. Free vectors and depth

```sh
python3 experiments/rq4_gain_attribution/run.py free
python3 experiments/rq4_gain_attribution/run.py depth
```

Append `--dry-run` to list jobs. The depth experiment holds each anchor fixed and uses only own load and degree. Run just one cell by substituting `configs/featdrop_K0_uniform_B075.json` in the RQ1 example. For free vectors use `nognn_uniform_B075.json` or `cmaes_uniform_B075.json` under configs.

## RQ4. Local rules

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

The first sweep fits T-LR. To rerun only the ten synthetic fits for the appendix, use `python3 gamma_brent/run.py --threads 8 --only er:01 powerlaw_cm:01 clustered_powerlaw_cm:01 core_periphery_dcsbm:01 random_geometric:01`. The nested loop fits six-parameter PLA on each target. For a short PLA test, use one seed and add `--only er:1 --max-fevals 10 --results-root build/pla_smoke`. The additive_power identifier is the original configuration name for PLA.

For pretrained PLA, run `python3 experiments/PretrainedRule/train.py --anchor uniform --seed 0` and then `python3 experiments/PretrainedRule/eval_to_real.py --anchor uniform --seed 0` for each anchor and seeds 0–2. To evaluate supplied parameters without training, copy the six directories from `checkpoints/pretrained_pla/` into a fresh `build/pretrained_pla/` and pass `--results-root build/pretrained_pla` to the evaluation script. The original 64-graph inventories select a subset of the bundled graphs.

## Robustness and training sensitivity

```sh
python3 experiments/robustness/run.py --dry-run
python3 experiments/robustness/run.py --case degree
python3 experiments/robustness/run.py
```

The last command covers all eight cascade settings and the fixed-grid and one-round training checks. Each variant runs in a separate process. For the targeted evaluation of random-trained allocations, run the full RQ1 uniform 0.75 sweep first and then run the following command.

```sh
python3 experiments/MaxLoad/run_sweep.py --mode eval-stored --manifest experiments/MaxLoad/configs/maxload_equal_B075.json --stored-root build/training/gnn_uniform_B075
```

Freeze the RQ1 candidate choice before reading targeted scores. Identical deterministic masks apply at selection and reporting for highest-load attacks. The separate random-trained comparison uses the original random-failure choice. See `reproduction/robustness.py` for the aggregation.

## Comparing fresh results

The training runners write raw experiment outputs separately from the frozen CSVs. They never refresh the paper automatically. Use the target, load, budget, training seed and anchor as join keys. Record the actual device, library versions and seeds. Use the same targets for each comparison. Regenerate the reference results with `python3 reproduction/all.py`.
