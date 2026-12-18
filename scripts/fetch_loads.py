"""Build the domain-derived load pools and Chicago mapping from upstream inputs."""
from pathlib import Path
import shutil
import subprocess
import sys
from download import download, verify

root = Path(__file__).resolve().parents[1]
folder = root / "experiments/DataDerivedLoads"
raw = folder / "data/raw"
sources = {
    "tntp/ChicagoRegional_flow.tntp": (
        "https://raw.githubusercontent.com/bstabler/TransportationNetworks/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d/chicago-regional/ChicagoRegional_flow.tntp",
        "b4cbc629a5796fdb93af7ff59c8bf06abd6dea256ae82cfc0e96a277c5f6e15e",
    ),
    "tntp/ChicagoRegional_node.tntp": (
        "https://raw.githubusercontent.com/bstabler/TransportationNetworks/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d/chicago-regional/ChicagoRegional_node.tntp",
        "b993d56798822d3efe81db302d5b424274f63ac796c5a5ece0b445e5af13bbfe",
    ),
    "activsg/case_ACTIVSg10k.m": (
        "https://raw.githubusercontent.com/MATPOWER/matpower/a3a6d8241ef594244c93c14ea49e825c171c2e1b/data/case_ACTIVSg10k.m",
        "ead10b25fecc4dcc02f88bacdfb3526fe8b8985b81f7e539c95abddb32575590",
    ),
}
CHICAGO_SHA256 = "5008bbbf447770dcba69a9ac1bf2afcc6a20d5504b27ad68da1a6fd50c575135"

if __name__ == "__main__":
    archive = root / "data/real/.cache/chicago_road.csv.zip"
    if not archive.is_file():
        raise SystemExit("Run scripts/fetch_real_networks.py first")
    verify(archive.read_bytes(), archive, CHICAGO_SHA256)
    (raw / "netzschleuder").mkdir(exist_ok=True, parents=True)
    shutil.copyfile(archive, raw / "netzschleuder" / archive.name)
    for rel, (url, digest) in sources.items():
        dest = raw / rel
        download(url, dest, expected=digest)
    subprocess.run([sys.executable, str(folder / "analyze_loads.py")], check=True)
    target = root / "experiments/ChicagoRealLoads/data"
    target.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(folder / "results/chicago_node_map.csv", target / "chicago_node_map.csv")
