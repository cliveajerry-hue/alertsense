"""Download all 17 NAB AWS CloudWatch series and NAB's anomaly labels into data/nab/.

The 10 CPU series are for scoring. The other 7 (network, disk, requests) are a separate tuning set.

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
    # The label file lists every NAB series, so we use it to find the AWS ones.
    fetch("labels/combined_windows.json", OUT / "combined_windows.json")
    windows = json.loads((OUT / "combined_windows.json").read_text())

    aws_files = [k for k in windows if k.startswith("realAWSCloudwatch/")]
    for name in aws_files:
        fetch(f"data/{name}", OUT / name)
    print(f"done: {len(aws_files)} AWS series")


if __name__ == "__main__":
    main()
