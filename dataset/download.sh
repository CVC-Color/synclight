#!/usr/bin/env bash
# Download the SyncLight base files from the Hugging Face Hub and extract them.
#
#   bash dataset/download.sh <dest> [source] [split]
#     source: all (default) | infinigen | blenderkit | real
#     split:  all (default) | train | test
#
# Result:
#   <dest>/infinigen/{train,test}/<room>/<seed>/rendered/...    per-light EXR renders
#   <dest>/blenderkit/{train,test}/<scene>/rendered/...         per-light EXR renders
#   <dest>/real/{train,test}/<scene>/captured/...               per-light RAW photographs
#
# The downloaded tars are kept in <dest>/.tars so that an interrupted run resumes
# without downloading again; delete that folder once extraction has finished, or
# set REMOVE_TARS=1 to delete each tar right after extracting it.
set -euo pipefail

DEST=${1:?usage: download.sh <dest> [all|infinigen|blenderkit|real] [all|train|test]}
SOURCE=${2:-all}
SPLIT=${3:-all}
REPO=${SYNCLIGHT_DATASET:-davidserra9/synclight}
TARS="$DEST/.tars"

src_glob=$([ "$SOURCE" = all ] && echo "*" || echo "$SOURCE")
split_glob=$([ "$SPLIT" = all ] && echo "*" || echo "$SPLIT")

echo "Downloading $src_glob/$split_glob/*.tar from $REPO into $TARS ..."
hf download "$REPO" --repo-type dataset --include "$src_glob/$split_glob/*.tar" --local-dir "$TARS"

shopt -s nullglob
tars=("$TARS"/$src_glob/$split_glob/*.tar)
if [ ${#tars[@]} -eq 0 ]; then
  echo "no tars matched $src_glob/$split_glob" >&2
  exit 1
fi
for t in "${tars[@]}"; do
  rel=${t#"$TARS/"}                # <source>/<split>/<scene>.tar
  src=${rel%%/*}; rest=${rel#*/}; split=${rest%%/*}
  mkdir -p "$DEST/$src/$split"
  echo "extracting $rel"
  tar -xf "$t" -C "$DEST/$src/$split"
  if [ "${REMOVE_TARS:-0}" = 1 ]; then rm -f "$t"; fi
done
echo "done: $DEST"
