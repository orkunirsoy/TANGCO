# Experiment inputs

The 50 common graphs cover five synthetic families and ten realizations per family. The curated set has 80 training and 80 validation graphs. The pretrained PLA manifests select the original 64 graphs per split from this set. Their edge lists were verified against the training inputs.

Run these commands from the repository root in the training environment for the five real topologies and the empirical load experiments.

```sh
python3 scripts/fetch_real_networks.py
python3 scripts/fetch_loads.py
```

The first command caches the upstream files in `data/real/.cache` and checks graph sizes. Power and Oregon use their original input formats. The other graphs use cleaned undirected edge lists. Use the same node ordering for released allocations. The second command uses [Chicago Regional](https://github.com/bstabler/TransportationNetworks/tree/master/chicago-regional) equilibrium flows and the synthetic [ACTIVSg10k MATPOWER case](https://github.com/MATPOWER/matpower/blob/master/data/case_ACTIVSg10k.m). It builds positive demand distributions and maps Chicago node IDs using the downloaded road graph. The sampler creates the clipped and normalized pools on first use.

These external datasets remain subject to the original terms. See [sources and notices](../THIRD_PARTY_NOTICES.md). Keep downloaded inputs and local training outputs outside commits.
