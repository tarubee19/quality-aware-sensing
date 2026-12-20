"""Download the Multisite-PPG dataset (CC BY-NC 4.0) to data/Multisite-PPG. Resumable; skips existing files."""
import argparse
from huggingface_hub import snapshot_download

REPO = "snowballlab/Multisite-PPG"
PATTERNS = {
    "windowed": ["ppg_windowed_data/*", "README.md", "croissant.json",
                 "raw_data/participants_demographics.csv", "raw_data/*/*activity_log*"],
    "raw": ["raw_data/*"],
    "sample": ["sample_data/*"],
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=PATTERNS, default="windowed")
    ap.add_argument("--local_dir", default="data/Multisite-PPG")
    a = ap.parse_args()
    snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=a.local_dir,
                      allow_patterns=PATTERNS[a.subset], max_workers=4)
    print("DONE", a.subset)

if __name__ == "__main__":
    main()
