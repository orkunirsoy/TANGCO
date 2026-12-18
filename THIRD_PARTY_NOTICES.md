# Third-party notices

The MIT license in `LICENSE` covers **this repository’s code, configs, synthetic
graphs we generated, and our experiment artifacts** only. It does **not** cover
third-party network datasets.

Real-world graphs are **not shipped**. Obtain them with:

```bash
python scripts/fetch_real_networks.py
```

That script downloads from the sources below and writes the filenames expected
by `configs/paper/*.json`. Processing matches `data/NetworkDescriptions.md`
(undirected simple graph, drop self-loops, largest connected component, relabel
`0 … N−1` for the `*.edgelist` files; Power and Oregon keep upstream format and
apply LCC at load time in `tangco.experiment.build_graph`).

| Local id | Exact upstream dataset | Source URL | Citation / notes | License / redistribution |
|---|---|---|---|---|
| `us_power` | Western US power grid (`power.gml`) | https://networkdata.ics.uci.edu/data/power/power.gml (Newman netdata collection) | Watts & Strogatz, *Nature* 393:440–442, 1998 | No explicit redistributable license stated by upstream; fetch only |
| `oregon_as` | SNAP Oregon-1, `oregon1_010331.txt` (31 Mar 2001) | https://snap.stanford.edu/data/oregon1.html | Leskovec et al.; cite SNAP + Oregon route-views paper on the SNAP page | SNAP **software** is BSD; **datasets** have no stated license — do not redistribute; fetch only |
| `chicago_road` | Netzschleuder `chicago_road` | https://networks.skewed.de/net/chicago_road | Transportation Network Test Problems / Netzschleuder | Upstream terms via Netzschleuder / ICON; fetch only |
| `openflights` | Netzschleuder `openflights` (from OpenFlights.org) | https://networks.skewed.de/net/openflights | OpenFlights data; Opsahl et al. where applicable | OpenFlights / Netzschleuder terms; fetch only |
| `rocketfuel_as1221` | Rocketfuel maps `1221.cch` (Telstra AS1221) | https://research.cs.washington.edu/networking/rocketfuel/ | Spring et al., *IEEE/ACM ToN* 12(1), 2004 | Research release; no clear redistributable license — fetch only |

Synthetic graphs under `data/synthetic/` were generated for this project and are
covered by the repository MIT license.

The experiment scripts and simulator adapt the authors' earlier anonymous TANGCO implementation. The original MIT notice is retained. Configuration files now refer to this repository's data paths.

## Domain-derived loads

The [data preparation scripts](data/README.md) retrieve these inputs separately. Their original terms apply. The repository contains the processing code and experiment scores.

- **Chicago Regional (TNTP).** The Chicago Area Transportation Study provided the [network and demand data](https://github.com/bstabler/TransportationNetworks/tree/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d/chicago-regional). We sum incoming equilibrium flows at each node, sample from the positive loads, and also match the loads to Chicago road nodes for the location-specific tests. The [TNTP terms](https://github.com/bstabler/TransportationNetworks#license) limit use to academic research and require source acknowledgment. Cite Transportation Networks for Research Core Team, *Transportation Networks for Research*, https://github.com/bstabler/TransportationNetworks, accessed December 18, 2026.
- **ACTIVSg10k.** We sample positive real-power demands from the [synthetic MATPOWER case](https://github.com/MATPOWER/matpower/blob/a3a6d8241ef594244c93c14ea49e825c171c2e1b/data/case_ACTIVSg10k.m). Copyright 2017 A. B. Birchfield, T. Xu, K. M. Gegner, K. S. Shetye and T. J. Overbye. The case uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite Birchfield et al., [Grid Structural Characteristics as Validation Criteria for Synthetic Networks](https://doi.org/10.1109/TPWRS.2016.2616385), IEEE Transactions on Power Systems 32(4), 3258–3265, 2017.

For both sampled distributions we normalize positive values to mean 250, apply a floor of 1 and rescale. The Chicago mapping uses the road archive listed above.
