"""Download the NAB AWS CloudWatch CPU series and NAB's anomaly labels into data/nab/.

Run from the project root:  python src/download_data.py
"""
import json
import urllib.request
from pathlib import Path

# NAB is no longer actively changed, so the master branch is stable.
BASE = "https://raw.githubusercontent.com/numenta/NAB/master"
OUT = Path("data/nab")


def fetch(url_path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{BASE}/{url_path}", timeout=60) as resp:
        dest.write_bytes(resp.read())
    print(f"saved {dest}")


def main() -> None:
    # The label file lists every NAB series, so we use it to find the CPU ones.
    fetch("labels/combined_windows.json", OUT / "combined_windows.json")
    windows = json.loads((OUT / "combined_windows.json").read_text())

    cpu_files = [k for k in windows if k.startswith("realAWSCloudwatch/") and "cpu_utilization" in k]
    for name in cpu_files:
        fetch(f"data/{name}", OUT / name)
    print(f"done: {len(cpu_files)} CPU series")


if __name__ == "__main__":
    main()
