"""Prepare the private Kaggle dataset that carries the source code to a job.

    python -m kaggle_jobs.pack out/upload
"""

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
DATASET_METADATA = ROOT / "kaggle_jobs" / "dataset-metadata.json"
# Never uploaded: strategy documents, and things that should not be committed at all.
FORBIDDEN_DIRS = {"docs", "reports", ".venv", ".git", "weights", "research_notes"}
FORBIDDEN_FILES = {".mcp.json"}


def pack(out_dir: Path, root: Path = ROOT) -> Path:
    """A tarball of the tracked files a job may need, as they are in the working tree."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True, text=True
    ).stdout
    out_dir.mkdir(parents=True, exist_ok=True)
    tarball = out_dir / "source.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        for name in filter(None, listed.split("\0")):
            path = PurePosixPath(name)
            if path.name in FORBIDDEN_FILES or FORBIDDEN_DIRS.intersection(path.parts[:-1]):
                continue
            tar.add(root / name, arcname=name)
    return tarball


def main_run_rows(tokens_per_s: float) -> int:
    """How many 600-token rows train in 6 hours, at most 50,000."""
    return min(50000, int(tokens_per_s * 21600 / 600))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="the folder to give `kaggle datasets create -p`")
    out = parser.parse_args(argv).out
    tarball = pack(out)
    shutil.copy(DATASET_METADATA, out)
    print(tarball)


if __name__ == "__main__":
    main()
