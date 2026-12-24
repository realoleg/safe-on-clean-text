import copy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import REPO

from safe_on_clean_text.config import load_config


def same(produced: Path, committed: str) -> bool:
    return produced.read_bytes() == (REPO / committed).read_bytes()


def write_config(config: dict, path: Path) -> str:
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return str(path)


@pytest.mark.network
def test_data_preparation_reproduces_the_committed_outputs(tmp_path):
    dreaddit = copy.deepcopy(load_config(str(REPO / "configs/dreaddit.yaml")))
    dreaddit["data"]["processed_dir"] = str(tmp_path / "processed" / "dreaddit")
    sdcnl = copy.deepcopy(load_config(str(REPO / "configs/sdcnl.yaml")))
    sdcnl["data"]["raw_path"] = str(tmp_path / "raw" / "sdcnl.csv")
    sdcnl["data"]["processed_dir"] = str(tmp_path / "processed" / "sdcnl")
    toxicchat = copy.deepcopy(load_config(str(REPO / "configs/toxicchat.yaml")))
    toxicchat["data"]["processed_dir"] = str(tmp_path / "processed" / "toxicchat")
    for config in (dreaddit, sdcnl, toxicchat):
        config["paths"]["manifests_dir"] = str(tmp_path / "manifests")
    for config, name in [(dreaddit, "dreaddit.yaml"), (sdcnl, "sdcnl.yaml"), (toxicchat, "toxicchat.yaml")]:
        command = [
            sys.executable,
            "-m",
            "safe_on_clean_text.cli",
            "prepare",
            "--config",
            write_config(config, tmp_path / name),
        ]
        subprocess.run(command, check=True, cwd=REPO)

    for dataset in ["dreaddit", "sdcnl", "toxicchat"]:
        produced = tmp_path / "processed" / dataset
        for name in ["split_report.csv", "conditions_report.csv"]:
            assert same(produced / name, f"data/processed/{dataset}/{name}"), (dataset, name)
    datasets = ["dreaddit", "sdcnl", "toxicchat"]
    for name in [*(f"{d}{end}.csv" for d in datasets for end in ("", "_pool")), "checksums.sha256"]:
        assert same(tmp_path / "manifests" / name, f"data/manifests/{name}"), name
