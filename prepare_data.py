"""Step 1: download the SGCC dataset (if needed), clean it and save the monthly table.

    python prepare_data.py            # downloads about 52 MB into data/raw
    python prepare_data.py data.csv   # use a copy you already have
"""
import json
import sys
from pathlib import Path

from etd.data import download_sgcc, prepare_sgcc

ROOT = Path(__file__).parent

if __name__ == "__main__":
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else download_sgcc(ROOT / "data" / "raw")
    monthly, y, log = prepare_sgcc(csv)
    table = monthly.reset_index()
    table.insert(1, "FLAG", y.to_numpy())
    table.to_parquet(ROOT / "data" / "monthly.parquet", index=False)
    (ROOT / "results" / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
