# TANGCO

This repository accompanies *TANGCO: Learning Topology-Aware Capacity Allocation for Overload-Based Cascading Failures*. It includes the simulator, training code, pretrained models, selected instance allocations and processed results.

| Goal | Start here |
|---|---|
| Regenerate tables and figures offline | `python3 -m pip install -r requirements.txt` followed by `python3 reproduction/all.py` |
| Include nonlinear fits and six LaTeX previews | `python3 reproduction/all.py --pdf` with R, mgcv, pdflatex, standalone, graphicx and booktabs |
| Allocate on a new graph | [Use Global](#use-global) |
| Train models and rerun experiments | [Experiment guide](experiments/README.md) |
| Verify the release files | `python3 scripts/check_release.py` |
| Run tests | `python3 -m unittest discover -s tests` |

Run commands from the repository root. The training examples were tested on Python 3.12. Regenerating paper outputs uses local processed files and writes to `build/`.

## Use Global

Install the full dependencies in a virtual environment. Set the paths below in each new shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-train.txt
export PYTHONPATH="$PWD/src:$PWD"
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1
python3 examples/allocate.py
python3 examples/check_benchmark.py
```

The first example uses six nodes and writes node ID, load, spare capacity and total capacity to `build/allocation.csv`. The second runs selection and independent evaluation on a held-out synthetic graph. It checks Global and a saved instance allocation against the published scores.

For your own undirected graph, supply a whitespace-separated edge list with two integer columns and a file with one positive load per line. IDs start at zero and index the load vector. Remove self-loops and isolated nodes. The budget is total spare capacity in the same units as load. If omitted it defaults to 75% of total load.

```sh
python3 examples/allocate.py --edges edges.txt --loads loads.txt --budget 12000 --output build/mine.csv
```

By default the script runs both seed-0 policies and selects between them using the simulator. Pass `--anchor uniform` for the Equal anchor or `--anchor lrfsa` for the local-risk anchor to skip selection. Use `--seed 1` or `--seed 2` for the other models. The model was trained at budget ratios from 0.5 to 1.0. The example estimates allocations under the assumed cascade dynamics.

## Released artifacts

- `checkpoints/global/` holds the best validation weights from six 10,000-iteration runs. `checkpoints/family/` holds 100 family policies. `checkpoints/pretrained_pla/` holds six fitted parameter sets.
- `allocations/instance/index.csv` identifies the selected allocation for each of 495 conditions and five seeds. Open the named archive in the same directory with `numpy.load(path, allow_pickle=False)` and use the row's key. Entries are spare capacities in graph node order. The 22 selected fallback cases use the exact anchor. The release omits per-instance optimizer states, intermediate checkpoints and training logs.
- `data/synthetic/` includes the benchmark graphs and Global training and validation graphs. For external graphs and load sources see [data instructions](data/README.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
- `results/` contains processed data. Rerunning training writes separate outputs and can produce different scores across devices and software versions.

## How to read wins, inconclusive results and losses

Use the two-sided 95% confidence interval for the absolute AUC difference (first method minus reference). Count a win when the lower bound is positive, a loss when the upper bound is negative, and an inconclusive result when the interval includes zero. Inconclusive results do not establish equivalence.

Select within each training seed before computing the interval. Use a one-sample t interval against a fixed score and a Welch interval for independently trained methods. Treat the single T-LR fit as fixed. T-LR versus Heur.* has no training-seed interval, so mark it unavailable. These pointwise intervals measure training variation conditional on the graphs, loads and failure sets. They do not adjust for multiple comparisons or quantify uncertainty across failure sets.

The summary CSVs retain descriptive counts in mean_wins, mean_ties and mean_losses. Only those counts use a numerical tie tolerance of 1e-12. Each graph, load and budget counts once. For the family transfer matrix, average both held-out graphs within each source training seed before forming a single interval per matrix entry. A zero sample variance contributes zero to the estimated standard error.

## Reproduce Figure 1

Run these commands from the repository root in a Python 3.10+ environment.

```sh
python3 -m pip install -r requirements.txt
python3 reproduction/figures/figure_1.py
python3 -m unittest discover -s tests
```

The script reads the processed measurements in `results/figure1/`. It requires no GPU, private files or training runs. It writes the table, two plots, unrounded CSVs and per-seed choices to `build/figure1/`. For a combined PDF, use a LaTeX installation with standalone, graphicx and booktabs.

```sh
cd build/figure1
pdflatex -halt-on-error ../../reproduction/figures/preview.tex
```

### (a) Robustness

The five networks each have uniform and Pareto loads at budget ratio 0.75. In `scores.csv`, each row is one candidate. Blank seeds denote deterministic methods. Blank validation columns mean that no additional anchor comparison applies.

1. For instance TANGCO and No-GNN, retain the learned allocation only if its validation AUC exceeds the anchor's on the training band (attack seed 456, 30 samples per point). Otherwise substitute the anchor's selection and reporting scores.
2. Within each training seed choose the higher selection AUC of the Uniform and LR-FSA candidates. For Parametric Local Allocation (PLA, stored as `rule` in the CSV files), fitted by CMA-ES, these labels identify search bands. For Heur.* choose among Uniform, Degree, Load and LR-FSA. Exact ties follow the order listed.
3. Report the selected candidate's AUC on a separate set of failures. Selection uses attack seed 20261004 and reporting uses 999, each with 100 samples at each of 101 fractions from 0 to 0.5. Average the selected scores across three global seeds or five instance, PLA and No-GNN seeds. Bold marks the highest unrounded mean AUC. It does not indicate a confidence interval result.

### (b) AUC over time

The plot uses uniform loads and a budget ratio of 0.75. Each row of `trajectories.csv` records the reporting AUC available after a measured number of seconds on one network. The timing runs are separate from panel (a). The earlier endpoint timings in `seconds.csv` are retained for comparison.

For each time budget, take the latest completed allocation on each network. Carry the last allocation forward when a search ends. Start a curve once all five networks and all seeds have a result. Average the five networks within each seed, then average seeds. The bands for TANGCO and PLA (five seeds) and error bar for Global (three seeds) show pointwise 95% t intervals across those seed averages. Global and Heur.* appear at the time by which all their runs finished.

The Global dot marks the common deadline of 3.567 seconds. Across the 15 runs, the mean total is 2.049 seconds including 1.349 seconds for selection. A single anchor averages 0.164 seconds for features, context, forward pass and allocation with graph wiring prepared. See `global_timing.csv`.

Times include setup, optimization and independent candidate selection where applicable. Global includes both checkpoint loads. The reporting pass is offline. TANGCO and PLA divide each optimization budget equally between the two searches. Each uses the best validation checkpoint available by its deadline. TANGCO starts at the exact anchors. PLA starts from a balanced rule and uses the two anchor bands. T-LR reports the incumbent after each search start and at completion.

† T-LR is provisional on Oregon AS and AS1221. All three repeats on each network exceeded the timer's 15% variation threshold for individual objective evaluations. They reproduced every reported AUC. The plot uses the complete trajectory of the repeat with the median total time on each network. `tlr_repeats.csv` lists all six totals. The flags remain in the inputs and output.

### (c) Scaling

`scaling.csv` contains median seconds per iteration for 15 synthetic and five real graphs. The size sweep timed 50 iterations and discarded the first three. We estimate minutes for 200 iterations as 200 times the median divided by 60. These are single training estimates. Panel (b) measures a full two-candidate procedure. The script prints the slope of log time against log node count for each synthetic family.

## Table 1 and Figure 4

Run `python3 reproduction/effectiveness.py`. The inputs in `results/effectiveness/scores.csv` cover 495 graph/load/budget cases. Each case contains four heuristics and two candidate allocations for each of five training seeds. The instance scores precede the validation fallback. The script uses the same per-seed selection as Figure 1.

Files in `build/effectiveness/` include the following.

- `cells.csv` gives absolute AUC, the absolute and percentage gain, and the two-sided 95% Student t interval for the absolute gain. This interval reflects training-seed variation conditional on the graph and fixed failure samples. It does not measure graph or attack uncertainty. The load-proportional baseline is called `load_rule` here.
- `choices.csv` identifies the selected anchor and any fallback for each seed.
- `table_1.csv` and `table_1.tex` average per-graph percentage gains over ten synthetic realizations or one real graph. The CSV includes mean absolute gains.
- `figure_4.pdf` and `figure_4.csv` show four heuristics and both anchored policies after validation fallback, before selecting between anchors. Error bars use the population standard deviation across realizations after averaging over seeds. Both panels use budget divided by total load as the budget ratio.

## RQ2. Transfer

Run `python3 reproduction/transfer.py` from the repository root. The script writes tables, individual target scores and per-seed choices to `build/transfer/`.

- `results/transfer/global.csv` contains the 10,000-iteration model's two anchors for three training seeds. Training sampled uniform and Pareto loads. The bimodal rows test a load distribution unseen during training.
- `results/transfer/family.csv` contains five training seeds per anchor for each source family under uniform and Pareto loads at budget ratio 0.75. Each policy trained on realizations 1–8 of one family. The matrices average the AUC difference from Heur.* on realizations 9 and 10 of each target family. The diagonal measures within-family transfer.
- For each target and training seed, select the higher AUC anchor on attack seed 20261004 and report its AUC on 999. Transferred policies use no target-side training or validation fallback. They still require target simulations for selection. Heur.* and Instance use the same targets and scores as RQ1.
- `global_summary.csv` gives each graph, load and budget combination equal weight. It covers five real graphs and ten synthetic graphs at three loads and three budgets. See `family_intervals.csv` and `family_summary.csv` for the matrix comparisons against Heur.*. The synthetic subset matches the family comparison.

## RQ4. Message-passing depth

Run `python3 reproduction/depth.py`. The paper preview uses the Uniform anchor. The repository reports Uniform and LR-FSA separately at every depth. Each node starts with its own load and degree. At K = 0 the model is a shared MLP.

- `results/depth/scores.csv` contains 1,200 runs across ten networks, two loads, six depths, two fixed anchors and five training seeds. The budget ratio is 0.75. Synthetic graphs use realization 1.
- Compare validation AUC with the fixed anchor on the same training band (seed 456, 30 samples per point). For Oregon AS with LR-FSA, the depth runs used a different band from the main benchmark. The anchor was rescored on that band for both loads. The other 38 anchor comparisons use matching benchmark bands.
- If validation AUC does not improve, use the anchor's reporting AUC from `results/effectiveness/scores.csv`. Otherwise keep the learned reporting AUC, even if it falls below the anchor on seed 999. Average over five seeds without selecting between anchors or depths.
- `build/depth/decisions.csv` records each fallback. `summary.csv`, `uniform.tex` and `lrfsa.tex` report absolute AUC.

## RQ5. From learned allocations to fitted rules

Run `python3 reproduction/rules.py`. Outputs go to `build/rules/`. All inputs are processed results. This command requires no training.

### What explains the allocation?

Local risk is the sum of each neighbor's load divided by that neighbor's degree. Fit a linear model with an intercept to the log of each node's spare space divided by mean spare space. Clamp that ratio to at least 0.0001 before taking logs. Regress on log risk first, then add log(1 + degree), log load and core number in sequence. A straight line with slope g in the first model corresponds to an allocation proportional to risk raised to g.

`results/rules/moments.csv` stores the centered cross products for these five variables in the order above, starting with the response at index 0. Entry gij is the sum of products of centered columns i and j. The script checks each allocation against the RQ1 selection for the same target and seed. At budget ratio 0.75, 548 of 550 selections returned a learned allocation. Two used the anchor (Chicago and Oregon AS under uniform loads). Only the learned allocations enter the fits. All selections enter the AUC comparisons.

`fits.csv` reports mean in-sample R² over seeds within a graph, then graphs within a family. These fits describe how allocations vary across nodes. A high R² alone cannot establish which features caused an AUC gain.

For the nonlinear analysis, run `Rscript --vanilla reproduction/nonlinear.R` after the Python command. This step uses R with mgcv. The compressed files in `results/rules/nodes/` contain log risk, log(1 + degree) and the transformed allocation for each retained seed on the US grid, Oregon AS and AS1221. The script checks the linear fits against Python and compares them with additive smooths and a joint tensor product smooth using REML. It writes `nonlinear_seeds.csv` and `nonlinear.csv`.

### How well do the rules perform?

- T-LR fits a single exponent per target by bounded Brent searches on five equal subintervals of [0.25, 1.25]. The search uses training failures. `tlr.csv` records the exponent and reporting AUC. It covers uniform and Pareto loads at budget ratio 0.75 on real networks and synthetic realizations 01, 09 and 10.
- PLA (Parametric Local Allocation) raises risk, degree and load to powers a, b and c. It normalizes each vector separately and mixes the shares with nonnegative weights alpha, beta and gamma that sum to one. Multiplying by the budget gives the final allocation. T-LR is the special case with all weight on risk. CMA-ES fits PLA directly on each target. The rules use simulator rewards, not regression coefficients from TANGCO.
- `pla.csv` contains parameters and scores for two training bands and five seeds in each of 90 conditions. Choose the band separately per seed on 20261004 and average the selected AUCs on 999. `selected_pla.csv` lists the winning parameters. See `src/tangco/rules.py` for both allocation functions.
- `comparison.csv` joins these scores to RQ1 and RQ2 by graph, realization, load and budget. `global_r01.csv` adds the global scores for synthetic realization 1 used by PLA. Both fitted rules cover the same ten real and ten synthetic conditions at budget ratio 0.75 under uniform and Pareto loads. For T-LR, the synthetic summary keeps realizations 09 and 10 together and reports realization 01 separately as `synthetic_r01`. A blank indicates that the rule has no matching result in this evaluation. `summary.csv` compares each rule to the reference methods on its own grid. The per-condition bounds and classifications are in `intervals.csv`.

- `build/rules/table_anchors.tex` is the appendix table for the 20 matched conditions. It reports all four heuristics, T-LR and the mean for each initialization before choosing between candidates. PLA starts with equal weights on normalized risk, degree and load or with LR-FSA.

## Robustness checks

Run `python3 reproduction/robustness.py`. The script writes per-network results, summary statistics and LaTeX to `build/robustness/`. The eight settings include betweenness loads, degree and residual-capacity redistribution, TNTP and ACTIVSg load pools, Chicago traffic at two budgets and highest-load initial failures. Ten-network rows cover one graph per synthetic family and five real networks. The two matched Chicago rows use one graph each.

- `results/robustness/global.csv` contains the four heuristics and three seeds of each global anchor. The script selects between candidates using independent failures as in Figure 1. For deterministic highest-load attacks the same masks apply to both passes (one mask per fraction).
- `instance.csv` contains five training seeds per anchor. All eight settings include validation and selection scores. Compare each learned allocation to its exact anchor on the original training band (seed 456, 30 samples per fraction). Select between the surviving candidates within each seed on 20261004 and average their scores on 999. Under the deterministic highest-load attack, all three stages use the same load-ranked masks for a given fraction. There is no independent attack draw in this case.
- We reran both anchors for betweenness loads, degree-proportional redistribution and residual-capacity redistribution to recover the allocations. All 300 records for these settings come from the reruns. We reproduced their validation and reporting AUCs from the saved allocations before using the independent selection scores.
- `build/robustness/choices.csv` records the selected candidate, fallback status and reporting AUC. Per-network results and method summaries keep raw anchored policies separate from the selected instance policies.
- `random_trained_maxload.csv` scores the original random-failure allocations on targeted masks. The script freezes the main benchmark's validation fallback and per-seed anchor selection before changing the attack. It compares against the strongest heuristic on those deterministic masks. This differs from retraining for targeted failures.

For standalone previews, run these commands from the repository root after generating the results.

```sh
(cd build/effectiveness && pdflatex -halt-on-error ../../reproduction/preview_effectiveness.tex)
(cd build/transfer && pdflatex -halt-on-error ../../reproduction/preview_transfer.tex)
(cd build/depth && pdflatex -halt-on-error ../../reproduction/preview_depth.tex)
(cd build/rules && pdflatex -halt-on-error ../../reproduction/preview_rules.tex)
(cd build/robustness && pdflatex -halt-on-error ../../reproduction/preview_robustness.tex)
```

## Anchor and training comparisons

Run `python3 reproduction/comparisons.py`. The script writes per-seed choices, cell comparisons and summaries by graph type to `build/comparisons/`. The two single-anchor rows use the same validation fallback as the selected version. Each selected row chooses between candidates separately for every seed. Comparisons against instance TANGCO use the same anchor setting on both sides.

- Instance TANGCO covers all 495 cases. The reference is the independently selected heuristic.
- `results/comparisons/free_vector.csv` contains free-vector REINFORCE (nognn) and free-vector CMA-ES (cmaes). Both optimize one value per node. Each has five seeds per anchor on ten networks with uniform and Pareto loads at budget ratio 0.75. Synthetic cases use realization 01.
- `pretrained_pla.csv` contains three seeds per band and the six fitted coefficients for all 45 real cases. The comparisons include Global and PLA fitted on the target. For PLA, uniform and lrfsa denote training bands.
- `sensitivity.csv` is a repository supplement. Both checks use uniform loads at budget ratio 0.75 on the same ten networks. Fixed grid uses 41 evenly spaced fractions from 0 to 0.5. One round uses first-round survival for training and validation. Both use the full cascade for independent selection and reporting.

Validation ties revert to the anchor for the free-vector and training checks. Neither PLA variant nor Global uses this fallback. All differences are absolute AUC differences. See the interval convention above.
