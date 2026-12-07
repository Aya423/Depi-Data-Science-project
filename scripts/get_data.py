"""
Fetch the Rossmann Store Sales dataset into data/raw/.

The competition data is not redistributed with this repository (about 119 MB, Kaggle terms).
This script downloads it for you when the Kaggle CLI and credentials are available, and
prints exact manual steps when they are not.

Usage:
    python scripts/get_data.py            # download if possible, otherwise print instructions
    python scripts/get_data.py --check    # only report what is present
"""

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
COMPETITION = "rossmann-store-sales"
REQUIRED = ["train.csv", "test.csv", "store.csv", "sample_submission.csv"]

KAGGLE_PAGE = "https://www.kaggle.com/competitions/rossmann-store-sales/data"


def present_files() -> list[str]:
    return [name for name in REQUIRED if (RAW_DIR / name).exists()]


def manual_instructions() -> str:
    return (
        "Kaggle data is required for the full run. To fetch it manually:\n"
        f"  1. Open {KAGGLE_PAGE} and accept the competition rules (a Kaggle account is required).\n"
        "  2. Download rossmann-store-sales.zip.\n"
        f"  3. Unzip it so these files sit in {RAW_DIR}:\n"
        "       " + ", ".join(REQUIRED) + "\n"
        "  Or use the Kaggle CLI:\n"
        "     pip install kaggle\n"
        "     mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json\n"
        f"     kaggle competitions download -c {COMPETITION} -p data/raw\n"
        "     unzip -o data/raw/rossmann-store-sales.zip -d data/raw\n\n"
        "To demo the pipeline without the full dataset, use the bundled sample instead:\n"
        "     python sql/02_ingest_data.py --raw-dir data/sample --db data/processed/retail_sales.db\n"
    )


def kaggle_available() -> bool:
    if shutil.which("kaggle") is None:
        return False
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {COMPETITION} into {RAW_DIR} ...")
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(RAW_DIR)],
        check=True,
    )
    for archive in RAW_DIR.glob("*.zip"):
        print(f"Extracting {archive.name} ...")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(RAW_DIR)
        archive.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download the Rossmann Store Sales data.")
    parser.add_argument("--check", action="store_true", help="Only report which files are present")
    args = parser.parse_args(argv)

    found = present_files()
    if args.check:
        print(f"Present in {RAW_DIR}: {found if found else 'nothing'}")
        return 0 if len(found) == len(REQUIRED) else 1

    if len(found) == len(REQUIRED):
        print(f"All four files already present in {RAW_DIR}.")
        return 0

    if kaggle_available():
        try:
            download()
        except subprocess.CalledProcessError as exc:
            print(f"Kaggle CLI failed: {exc}")
            print(manual_instructions())
            return 1
        found = present_files()
        if len(found) == len(REQUIRED):
            print(f"Downloaded: {found}")
            return 0

    print(manual_instructions())
    return 1


if __name__ == "__main__":
    sys.exit(main())
