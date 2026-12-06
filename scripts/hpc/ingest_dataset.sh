#!/usr/bin/env bash
# Submit a dataset indexing chain: ingest -> v2 captions (person, vehicle, 2 window shards, vLLM) -> import.
#   bash scripts/hpc/ingest_dataset.sh <dataset> <list.tsv>      (list.tsv: "<video path><TAB><camera name>" per line)
# The shard counts match the existing outputs/captions_v2 files, so already captioned MEVA rows are skipped.
# Progress: tail -f outputs/logs/<dataset>_ingest.log outputs/logs/<dataset>_import.log ; qstat -u $USER
set -euo pipefail
cd "$(dirname "$0")/../.."
DATASET=${1:?usage: ingest_dataset.sh <dataset> <list.tsv>}; LIST=$(realpath "${2:?list.tsv}")
Q=/opt/pbs/bin/qsub
A=$($Q -v DATASET=$DATASET,LIST=$LIST scripts/hpc/ingest_dataset.pbs)
echo "ingest:   $A"
B=()
for spec in person:0:1 vehicle:0:1 window:0:2 window:1:2; do
  IFS=: read -r k s n <<< "$spec"
  B+=("$($Q -W depend=afterok:$A -l select=1:ncpus=6:ngpus=1:mem=48gb -l walltime=04:00:00 \
          -v MODE=caption,KIND=$k,SHARD=$s,NSHARDS=$n,BACKEND=vllm scripts/hpc/captions_v2.pbs)")
  echo "caption:  ${B[-1]} ($k shard $s/$n)"
done
C=$($Q -W depend=afterok:$(IFS=:; echo "${B[*]}") -v STAGE=import,DATASET=$DATASET scripts/hpc/ingest_dataset.pbs)
echo "import:   $C"
