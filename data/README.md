# Experiment data

The repository includes 50 synthetic benchmark graphs from five families, with ten realizations per family. TANGCOpre uses 80 additional graphs for training and 80 for validation. Pretrained PLA uses 64 graphs from each split.

For experiments on the five real networks, run the first command from the repository root in the [training environment](../README.md#use-tangcopre). Run the second only if you also need domain-derived loads.

```sh
python3 scripts/fetch_real_networks.py
python3 scripts/fetch_loads.py
```

The first script checks graph sizes. Preserve the node order when using the released allocations. The second verifies the input checksums and prepares loads from [Chicago Regional traffic flows](https://github.com/bstabler/TransportationNetworks/tree/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d/chicago-regional) and the [ACTIVSg10k power grid](https://github.com/MATPOWER/matpower/blob/a3a6d8241ef594244c93c14ea49e825c171c2e1b/data/case_ACTIVSg10k.m). It uses the Chicago road graph to match node IDs.

See the [sources and terms of use](../THIRD_PARTY_NOTICES.md) before redistributing external data.
