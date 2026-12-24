from __future__ import annotations

from pathlib import Path

import pandas as pd

from safe_on_clean_text.degradations import EXTRA_TEXTS
from safe_on_clean_text.provenance import file_sha256

CHECKSUMS = "checksums.sha256"


def write_manifest(config: dict) -> None:
    """
    Manifest of one prepared dataset: <manifests_dir>/<dataset>.csv with data.manifest_columns and the split of every row (no text), and its
    lines of <manifests_dir>/checksums.sha256 (sha256sum format) for the generated split and condition files, whose
    paths are relative to the parent of the processed folder.
    """

    name = config["data"]["name"]
    data_dir = Path(config["data"]["processed_dir"])
    manifests_dir = Path(config["paths"]["manifests_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)

    splits, columns = config["data"]["splits"], config["data"]["manifest_columns"]
    rows = [pd.read_csv(data_dir / f"{split}.csv")[columns].assign(split=split) for split in splits]
    pd.concat(rows, ignore_index=True).to_csv(manifests_dir / f"{name}.csv", index=False)

    checksums_path = manifests_dir / CHECKSUMS
    lines = {}
    if checksums_path.exists():
        for line in checksums_path.read_text().splitlines():
            digest, path = line.split("  ", 1)
            lines[path] = digest
    lines = {path: digest for path, digest in lines.items() if not path.startswith(f"{name}/")}
    files = [
        *(f"{split}.csv" for split in splits),
        "conditions.csv",
        *([EXTRA_TEXTS] if "extra_texts" in config else []),
    ]
    lines |= {f"{name}/{file}": file_sha256(data_dir / file) for file in files}
    checksums_path.write_text("".join(f"{lines[path]}  {path}\n" for path in sorted(lines)))
