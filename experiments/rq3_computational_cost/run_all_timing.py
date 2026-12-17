#!/usr/bin/env python3
"""Record setup, optimization, candidate selection and offline reporting.
Run each training seed separately. See experiments/README.md for commands.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import _env  # noqa: F401

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results_all"
ANCHORS = ("uniform", "lrfsa")
NETS = ("us_power", "oregon_as", "chicago_road", "openflights", "rocketfuel_as1221")
# Synthetic graphs the tables report (realization 1, as compare_main / compare_anchors); load seed 1000 + 1.
SYNTH = {"random_geometric": "data/synthetic/common_config/random_geometric/"
                             "random_geometric_n5000_k12_realization_01.edgelist"}
GLOBAL_CKPT = "checkpoints/global/{anchor}_seed0/checkpoint.pt"
N_REPS, N_EVAL_REPS, SEL_SEED, BUDGET = 30, 3, 20261004, 0.75


def pin(n):
    for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(NETS))
    ap.add_argument("--loads", nargs="*", default=["uniform"])
    ap.add_argument("--methods", nargs="*", default=["heur", "global", "tlr", "rule", "instance"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-load", type=float, default=2.0)
    ap.add_argument("--seed", type=int, choices=range(5), default=0)
    a = ap.parse_args()
    global OUT, GLOBAL_CKPT
    OUT = ROOT / "build/timing" / f"seed{a.seed}"
    GLOBAL_CKPT = "checkpoints/global/{anchor}_seed" + str(a.seed) + "/checkpoint.pt"
    if a.seed > 2 and "global" in a.methods:
        ap.error("Global uses seeds 0 to 2")
    pin(a.threads)

    import torch
    import run_selection_timing as R
    from tangco.engine import gnn_sweep, training
    from tangco.engine.allocation import make_base_logits
    from tangco.engine.attacks import precompute_attacks
    from tangco.engine.cascade import _simulate_cascade_csr
    from tangco.engine.csr import neighbors_to_csr
    from tangco.engine.evaluation import auto_p_grid_train, estimate_auc
    from tangco.engine.gnn_sweep import GnnJob, load_graph_for_job, load_seed_for_job
    from tangco.engine.graphs import sample_loads

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available (instance TANGCO / No-GNN were trained on a T4).")
    base_load = os.getloadavg()[0]
    if base_load > a.max_load:
        raise SystemExit(f"load average {base_load:.2f} > {a.max_load}: host busy, not timing")

    import importlib.util

    def load_mod(name, path):  # registered in sys.modules (dataclasses need it)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    gpol = R._load_module("all_global_policy", ROOT / "experiments/rq2_transferability/policy.py")
    gctx = R._load_module("all_global_context", ROOT / "experiments/rq2_transferability/context.py")
    pcma = load_mod("all_pcma_run", ROOT / "experiments/rq5_rule_discovery/run.py")
    gbr = load_mod("all_gamma_run", ROOT / "gamma_brent/run.py")
    pcma_cfg = pcma.load_config(ROOT / "experiments/rq5_rule_discovery/config.json")
    gbr_cfg = gbr.load_manifest(ROOT / "gamma_brent/suite_manifest.json")
    spec = {e["family"]: e for e in pcma_cfg["real_world"]}

    # Timestamps of validation calls inside the REINFORCE loop (validation attacks have K = 30,
    # training attacks K = 32), to find when the returned (best-validation) allocation was reached.
    val_log: list[tuple[float, float]] = []
    snapshots = []
    _est = training.estimate_auc

    def est_logged(neighbors, L0, S, p_grid, attacks_by_p=None, **kw):
        out = _est(neighbors, L0, S, p_grid, attacks_by_p=attacks_by_p, **kw)
        if attacks_by_p is not None and next(iter(attacks_by_p.values())).shape[0] == 30:
            val_log.append((time.perf_counter(), float(out[0])))
            if not snapshots or out[0] > snapshots[-1][1]:
                snapshots.append((val_log[-1][0]-enter["t"],float(out[0]),S.copy()))
        return out

    training.estimate_auc = est_logged
    enter: dict[str, float] = {}
    for name in ("train_gnn_reinforce", "train_nognn_reinforce"):
        fn = getattr(gnn_sweep, name)

        def wrapped(*args, _fn=fn, **kw):
            val_log.clear()
            snapshots.clear()
            enter["t"] = time.perf_counter()
            return _fn(*args, **kw)

        setattr(gnn_sweep, name, wrapped)

    dev = "cuda"
    for net in a.only:
        if net in SYNTH:
            e = None
            gjob = GnnJob(family=net, anchor="uniform", train_seed=a.seed, realization_id=1, edgelist_path=ROOT / SYNTH[net],
                          graph_type=None, graph_path=None)
        else:
            e = spec[net]
            gjob = GnnJob(family=net, anchor="uniform", train_seed=a.seed, realization_id=None, edgelist_path=None,
                          graph_type=e["graph_type"], graph_path=ROOT / e["path"])
        neighbors, n, edges = load_graph_for_job(gjob, ROOT, ROOT / "data")
        indptr, indices = neighbors_to_csr(neighbors)
        _simulate_cascade_csr(indptr, indices, np.ones(n), np.zeros(n), np.zeros(n, dtype=np.bool_))
        for load in a.loads:
            out_path = OUT / net / load / "timing.json"
            if a.skip_existing and out_path.is_file():
                print(f"[skip] {net} {load}"); continue
            gman = json.loads((ROOT / f"configs/gnn_{load}_B075.json").read_text())
            nman = json.loads((ROOT / f"configs/nognn_{load}_B075.json").read_text())
            # configs/gnn_*_B075.json lists only two real networks' load seeds; the stored runs used these.
            for man in (gman, nman):
                man["real_world_load_seeds"] = dict(pcma_cfg["real_world_load_seeds"])
            lseed = load_seed_for_job(gman, gjob)
            l0 = sample_loads(n, load, mean=250.0, seed=lseed)
            B = BUDGET * float(l0.sum())
            p_grid = np.linspace(0.0, 0.5, 101)
            att999 = precompute_attacks(n, p_grid, 100, seed=999)
            auc999 = lambda S: float(estimate_auc(neighbors, l0, S, p_grid, attacks_by_p=att999)[0])
            t0 = time.perf_counter()
            att_sel = precompute_attacks(n, p_grid, 100, seed=SEL_SEED)
            pre_s = time.perf_counter() - t0

            def select(cands):
                rows, win, cmp_s = R.time_evaluations(neighbors, l0, cands, att_sel, p_grid, N_EVAL_REPS)
                blk = R._selection_block(pre_s, rows, win, cmp_s)
                blk["auc999"] = {k: auc999(S) for k, S in cands.items()}
                return blk

            rec = dict(seed=a.seed, network=net, load=load, n_nodes=n, n_edges=len(edges), load_seed=lseed, budget=B,
                       host=socket.gethostname(), cpu=R._cpu_model(), gpu=R._gpu_name(), threads=a.threads,
                       loadavg_start=os.getloadavg()[0], started=datetime.now(timezone.utc).isoformat())
            print(f"[run] {net} {load}", flush=True)

            base, ftime, formula_s = R.time_heuristics(neighbors, l0, B, N_REPS)
            # Setup the runners do before their own timers start: the anchor formulas (formula_s) and the
            # training-band probe auto_p_grid_train (41 x 20 cascades) per anchor/band. Median of 3.
            probe_s = {}
            for anc in ANCHORS:
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    auto_p_grid_train(neighbors, l0, base[anc], K=20, seed=0)
                    ts.append(time.perf_counter() - t0)
                probe_s[anc] = float(np.median(ts))
            setup_two = formula_s + probe_s["uniform"] + probe_s["lrfsa"]
            rec["setup"] = dict(formula_seconds=formula_s, band_probe_seconds=probe_s)
            if "heur" in a.methods:
                sel = select({k: base[k] for k in ("uniform", "degree", "load", "lrfsa")})
                rec["heur"] = dict(produce_seconds=formula_s, formula=ftime, selection=sel,
                                   total_seconds=formula_s + sel["selection_seconds"])

            if "global" in a.methods:
                runs, cands = {}, {}
                for anc in ANCHORS:
                    def build(ck, mod=gpol):
                        c = ck["model_config"]
                        return mod.MessagePassingPolicy(in_dim=c["in_dim"], hidden=c["hidden"], layers=c["mp_layers"],
                                                        context_dim=c["context_dim"], context_hidden=c["context_hidden"])
                    pol, load_s = R._load_policy_state(ROOT / GLOBAL_CKPT.format(anchor=anc), build, dev)
                    bl = make_base_logits(base[anc], B, 1.0, torch.device(dev))
                    S, inf_s, inf_all = R.time_global_forward(pol, gpol, gctx, neighbors, l0, bl, B, dev, N_REPS)
                    cands[anc] = np.asarray(S, dtype=float)
                    runs[anc] = dict(checkpoint=GLOBAL_CKPT.format(anchor=anc), load_seconds=load_s,
                                     infer_median_seconds=inf_s, cold_seconds=load_s + inf_s)
                sel = select(cands)
                prod = formula_s + sum(r["cold_seconds"] for r in runs.values())
                rec["global"] = dict(anchors=runs, produce_seconds=prod, selection=sel,
                                     total_seconds=prod + sel["selection_seconds"])

            traces = {"rule":{}, "instance":{}, "tlr":{}}
            if "tlr" in a.methods:
                if e is None:
                    job = dict(job_id=f"{load}__{net}_r01", load_dist=load, family=net, realization_id=1, is_real_world=False,
                               edgelist_path=SYNTH[net], graph_type=None, graph_path=None)
                else:
                    job = dict(job_id=f"{load}__{net}", load_dist=load, family=net, realization_id=None, is_real_world=True,
                               edgelist_path=None, graph_type=e["graph_type"], graph_path=e["path"])  # as gamma_brent expand_jobs
                d = gbr.run_one(job, gbr_cfg, ROOT, OUT / "_runs/tlr", skip_existing=False, verbose=True)
                traces["tlr"]["brent"] = [(t,v,gbr.risk_gamma_allocation(neighbors,l0,B,g)) for t,v,g in gbr.trajectory]
                m = json.loads((d / "run_meta.json").read_text())
                rec["tlr"] = dict(rejected=m["rejected"], search_seconds=m["wall_seconds_search"], setup_seconds=formula_s,
                                  total_seconds=formula_s + m["wall_seconds_search"],
                                  auc999=json.loads((d / "result.json").read_text()).get("auc_gamma", m.get("auc_gamma")),
                                  run_dir=str(d.relative_to(ROOT)))

            if "rule" in a.methods:
                bands, cands = {}, {}
                for band in ANCHORS:
                    (job,) = pcma.expand_jobs(pcma_cfg, ROOT, load, BUDGET, "additive_power", band, [a.seed],
                                              [f"{net}:1" if net in SYNTH else net])
                    pcma.run_job(job, pcma_cfg, ROOT, OUT / "_runs/rule", None)
                    d = job.output_dir(OUT / "_runs/rule")
                    r = json.loads((d / "result.json").read_text())
                    cands[band] = np.load(d / "best_S.npy")
                    traces["rule"][band] = list(sys.modules["search"].trajectory)
                    bands[band] = dict(train_seconds=r["train_seconds"], best_at_seconds=r["best_at"]["seconds"],
                                       fevals=r["n_reward_evals"], eval_auc=r["eval_auc"], run_dir=str(d.relative_to(ROOT)))
                sel = select(cands)
                full = sum(b["train_seconds"] for b in bands.values())
                best = sum(b["best_at_seconds"] for b in bands.values())
                rec["rule"] = dict(bands=bands, selection=sel, setup_seconds=setup_two, train_seconds=full,
                                   to_best_seconds=best, total_seconds=setup_two + full + sel["selection_seconds"],
                                   total_to_best_seconds=setup_two + best + sel["selection_seconds"])

            for meth, man in (("instance", gman), ("nognn", nman)):
                if meth not in a.methods:
                    continue
                anchors, cands = {}, {}
                for anc in ANCHORS:
                    job = replace(gjob, anchor=anc, train_seed=a.seed)
                    root = OUT / "_runs" / meth / load
                    res = gnn_sweep.run_single_job(job, man, ROOT, root, verbose=True)
                    meta = json.loads(gnn_sweep.run_meta_path(root, job).read_text())
                    traces[meth][anc] = list(snapshots)
                    best_auc = max(v for _, v in val_log)
                    t_best = next(t for t, v in val_log if v == best_auc) - enter["t"]
                    if best_auc <= val_log[0][1]:
                        t_best = val_log[0][0] - enter["t"]  # anchor kept: nothing beyond the first check
                    cands[anc] = np.load(gnn_sweep.allocation_path(root, job))
                    key = gnn_sweep.learned_method_key(gnn_sweep.manifest_policy(man))
                    anchors[anc] = dict(train_seconds=meta["train_seconds"], to_best_seconds=t_best,
                                        final_iter=meta["final_train_iter"], n_val_checks=len(val_log),
                                        learned_auc999=res[key]["auc"], anchor_auc999=res[anc]["auc"],
                                        best_val_auc=best_auc, anchor_val_auc=val_log[0][1])
                sel = select(cands)
                full = sum(x["train_seconds"] for x in anchors.values())
                best = sum(x["to_best_seconds"] for x in anchors.values())
                rec[meth] = dict(anchors=anchors, selection=sel, setup_seconds=setup_two, train_seconds=full,
                                 to_best_seconds=best, total_seconds=setup_two + full + sel["selection_seconds"],
                                 total_to_best_seconds=setup_two + best + sel["selection_seconds"])

            rec["loadavg_end"] = os.getloadavg()[0]
            rec["finished"] = datetime.now(timezone.utc).isoformat()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(rec, indent=1, default=float))
            from curves import build
            build(rec,traces,select,auc999,out_path.parent,B)
            print(f"[ok] {net} {load}: " + "  ".join(f"{k}={rec[k]['total_seconds']:.1f}s" for k in a.methods if k in rec),
                  flush=True)
    print("ALL_TIMING_DONE")


if __name__ == "__main__":
    main()
