#!/usr/bin/env python3
"""Split the CIVA workbook into a base file and a file of held-back loading rows.

Both outputs keep the original Phases layout (group banner row + column-name
row), so the held-back rows can be added back simply by passing both files to
civa_match.py. The base file also keeps the README and Columns sheets.

    python make_holdout.py data/civa_training_dataset.xlsx \
        --hold 2024-09-17-35-ld 2024-09-18-76-ld 2024-09-19-91-ld 2024-09-18-49-ld
"""
import argparse
from pathlib import Path

import pandas as pd

DEFAULT_HOLD = ["2024-09-17-35-ld", "2024-09-18-76-ld", "2024-09-19-91-ld", "2024-09-18-49-ld"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--hold", nargs="+", default=DEFAULT_HOLD, help="loading phase ids")
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()

    src, out = Path(a.source), Path(a.outdir)
    raw = pd.read_excel(src, sheet_name="Phases", header=None)   # keep both header rows
    id_col = raw.iloc[1].tolist().index("phase_id")
    phase_col = raw.iloc[1].tolist().index("phase")
    body = raw.iloc[2:]
    held = body[body[id_col].isin(a.hold)]
    unknown = set(a.hold) - set(held[id_col])
    if unknown:
        raise SystemExit(f"not found: {sorted(unknown)}")
    if (held[phase_col] != "loading").any():
        raise SystemExit("only loading phases can be held back")

    base_rows = pd.concat([raw.iloc[:2], body.drop(held.index)])
    extra_rows = pd.concat([raw.iloc[:2], held])

    others = {s: pd.read_excel(src, sheet_name=s, header=None)
              for s in pd.ExcelFile(src).sheet_names if s != "Phases"}
    with pd.ExcelWriter(out / "base.xlsx") as w:
        for name, df in others.items():
            df.to_excel(w, sheet_name=name, header=False, index=False)
        base_rows.to_excel(w, sheet_name="Phases", header=False, index=False)
    with pd.ExcelWriter(out / "extra_loading.xlsx") as w:
        extra_rows.to_excel(w, sheet_name="Phases", header=False, index=False)
    print(f"base.xlsx: {len(base_rows) - 2} phase rows; "
          f"extra_loading.xlsx: {len(held)} held-back loading rows -> {out}/")


if __name__ == "__main__":
    main()
