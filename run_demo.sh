#!/usr/bin/env bash
# Reproduce every result in the README. Expects data/civa_training_dataset.xlsx.
set -euo pipefail
cd "$(dirname "$0")"
DATA=data/civa_training_dataset.xlsx
mkdir -p results

python3 civa_match.py --data $DATA --list                         > results/01_phases_and_flags.txt
python3 civa_match.py --data $DATA --query 2024-09-17-38-ld       > results/02_trusted_match.txt
python3 civa_match.py --data $DATA --query 2024-09-18-87-ld       > results/03_rejected_no_match.txt
python3 civa_match.py --data $DATA --query 2024-09-19-97-ld       > results/04_borderline.txt
python3 civa_match.py --data $DATA --query 2024-09-19-103-ld      > results/05_unreliable_query.txt
python3 civa_match.py --data $DATA --validate                     > results/06_validation.txt

# Hold back four loading rows, search without them, then add them back.
python3 make_holdout.py $DATA                                     > results/07_holdout_split.txt
python3 civa_match.py --data data/base.xlsx --query 2024-09-17-38-ld \
                                                                  > results/08_before_adding.txt
python3 civa_match.py --data data/base.xlsx --data data/extra_loading.xlsx \
                      --query 2024-09-17-38-ld                    > results/09_after_adding.txt
python3 civa_match.py --data data/base.xlsx --data data/extra_loading.xlsx \
                      --query 2024-09-17-35-ld                    > results/10_query_new_row.txt
echo "done: see results/"
