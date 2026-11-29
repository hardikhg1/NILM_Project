"""
download_data.py
----------------
Downloads REFIT House 2 data from the official Strathclyde University portal,
extracts the 7-zip archive, and verifies the CSV.

If the download fails (network error, etc.) a realistic synthetic dataset
is generated so the rest of the pipeline still works for demonstration.

Usage:
    python data/download_data.py

REFIT citation:
    Murray et al. (2017), Scientific Data 4, 160122.
    License: CC BY 4.0
"""

import os
import sys
import requests
import pandas as pd
import numpy as np
from pathlib import Path

ROOT    = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

ARCHIVE_URL  = ("https://pure.strath.ac.uk/ws/portalfiles/portal/"
                "62090184/CLEAN_House2.csv")
ARCHIVE_PATH = RAW_DIR / "CLEAN_House2_archive.download"
CSV_PATH     = RAW_DIR / "CLEAN_House2.csv"

REFIT_COL_MAP = {
    "Aggregate":  "total",
    "Appliance1": "fridge",
    "Appliance2": "washing_machine",
    "Appliance5": "microwave",
    "Appliance8": "kettle",
}


# ── Download ───────────────────────────────────────────────────────────────

def download_archive(url: str, dest: Path) -> bool:
    """Stream-download the archive. Returns True on success."""
    print(f"Downloading REFIT House 2 from:\n  {url}")
    try:
        r = requests.get(url, timeout=180, stream=True)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:5.1f}%  ({downloaded/1e6:.0f} MB)", end="")
        print(f"\n  Downloaded: {dest.stat().st_size/1e6:.1f} MB")
        return True
    except Exception as exc:
        print(f"\n  Download failed: {exc}")
        return False


def extract_archive(archive: Path, out_dir: Path) -> bool:
    """Extract 7z or plain CSV archive."""
    magic = open(archive, "rb").read(6)
    if magic[:2] == b"7z" or magic[:6] == b"7z\xbc\xaf'\x1c":
        # 7-zip archive
        try:
            import py7zr
            with py7zr.SevenZipFile(archive, mode="r") as z:
                names = z.getnames()
                print(f"  Archive contains: {names}")
                z.extract(path=out_dir,
                          targets=[n for n in names if "House2" in n])
            return True
        except ImportError:
            print("  py7zr not installed — trying system 7z ...")
            ret = os.system(f'7z e "{archive}" -o"{out_dir}" CLEAN_House2.csv -y')
            return ret == 0
        except Exception as exc:
            print(f"  Extraction failed: {exc}")
            return False
    else:
        # Already a plain CSV — rename
        archive.rename(out_dir / "CLEAN_House2.csv")
        return True


# ── Synthetic fallback ─────────────────────────────────────────────────────

def generate_synthetic(n_days: int = 45) -> pd.DataFrame:
    """
    Generate a realistic synthetic dataset mimicking REFIT House 2.

    Power profiles:
      Fridge          : cycles ON/OFF every ~15 min,  ~90 W
      Kettle          : short bursts 2-3 min,  ~2800 W,  mornings & evenings
      Microwave       : short bursts 2-5 min,  ~1200 W,  lunch & dinner
      Washing machine : 90-min cycles,          ~400 W avg,  weekday mornings
      Background      : lights + chargers + TV, ~80-120 W always on
    """
    print(f"\nGenerating synthetic dataset ({n_days} days) ...")
    np.random.seed(42)
    idx   = pd.date_range("2014-01-01", periods=n_days * 24 * 60, freq="1min")
    n     = len(idx)
    hours = idx.hour
    dow   = idx.dayofweek

    # Fridge
    fridge = ((np.arange(n) % 15) < 8).astype(float) * np.random.uniform(80, 100, n)

    # Kettle
    kettle = np.zeros(n)
    for i in range(n):
        h = hours[i]
        if (7 <= h < 9 or 17 <= h < 20) and np.random.rand() < 0.012:
            kettle[i:min(i + 3, n)] = np.random.uniform(2600, 2900)

    # Microwave
    microwave = np.zeros(n)
    for i in range(n):
        h = hours[i]
        if (12 <= h < 13 or 18 <= h < 20) and np.random.rand() < 0.008:
            microwave[i:min(i + 4, n)] = np.random.uniform(1100, 1300)

    # Washing machine
    washer  = np.zeros(n)
    profile = ([400] * 15 + [800] * 10 + [300] * 30 +
               [1000] * 10 + [300] * 20 + [400] * 5)
    for i in range(0, n, 1440):
        if dow[i] < 5 and np.random.rand() < 0.3:
            s = i + 480
            e = min(s + len(profile), n)
            washer[s:e] = profile[: e - s]

    # Background
    bg    = 80 + 40 * np.sin(2 * np.pi * hours / 24) + np.random.normal(0, 10, n)
    total = np.clip(fridge + kettle + microwave + washer + bg, 0, None)

    df = pd.DataFrame({
        "Time":            idx,
        "Aggregate":       total.round(1),
        "Appliance1":      fridge.round(1),
        "Appliance2":      washer.round(1),
        "Appliance5":      microwave.round(1),
        "Appliance8":      kettle.round(1),
    })
    print(f"  Synthetic: {len(df):,} rows | {idx[0].date()} -> {idx[-1].date()}")
    return df


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    if CSV_PATH.exists():
        print(f"File already exists: {CSV_PATH.name}  ({CSV_PATH.stat().st_size/1e6:.1f} MB)")
    else:
        ok = download_archive(ARCHIVE_URL, ARCHIVE_PATH)
        if ok:
            extracted = extract_archive(ARCHIVE_PATH, RAW_DIR)
            if ARCHIVE_PATH.exists():
                ARCHIVE_PATH.unlink()   # clean up temp download
            if not extracted or not CSV_PATH.exists():
                ok = False

        if not ok:
            print("\nFalling back to synthetic dataset ...")
            df = generate_synthetic()
            df.to_csv(CSV_PATH, index=False)
            print(f"  Saved synthetic data -> {CSV_PATH}")

    # Quick verification
    sample = pd.read_csv(CSV_PATH, nrows=3)
    print(f"\nVerification — first 3 rows of {CSV_PATH.name}:")
    print(sample.to_string())
    print("\n[OK] data/download_data.py complete.")


if __name__ == "__main__":
    main()

