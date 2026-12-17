"""Build the empirical load pools and Chicago mapping from upstream inputs."""
from pathlib import Path
import shutil
import subprocess
import sys
from download import download

root = Path(__file__).resolve().parents[1]
folder = root / "experiments/DataDerivedLoads"
raw = folder / "data/raw"
sources = {
    "tntp/ChicagoRegional_flow.tntp": "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/chicago-regional/ChicagoRegional_flow.tntp",
    "tntp/ChicagoRegional_node.tntp": "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/chicago-regional/ChicagoRegional_node.tntp",
    "activsg/case_ACTIVSg10k.m": "https://raw.githubusercontent.com/MATPOWER/matpower/master/data/case_ACTIVSg10k.m",
}
if __name__ == "__main__":
    archive = root / "data/real/.cache/chicago_road.csv.zip"
    if not archive.is_file():
        raise SystemExit("Run scripts/fetch_real_networks.py first")
    (raw / "netzschleuder").mkdir(exist_ok=True, parents=True)
    shutil.copyfile(archive, raw / "netzschleuder" / archive.name)
    for rel, url in sources.items():
        dest = raw / rel
        download(url, dest)
    subprocess.run([sys.executable, str(folder / "analyze_loads.py")], check=True)
    target = root / "experiments/ChicagoRealLoads/data"
    target.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(folder / "results/chicago_node_map.csv", target / "chicago_node_map.csv")
