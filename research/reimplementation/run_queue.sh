#!/bin/bash
# Run models one after another on all local GPUs: bash run_queue.sh i3d   |   bash run_queue.sh spoter swin3d_t
# Low-template jobs are model:k, e.g. bash run_queue.sh spoter:3 i3d:3 (k takes per label, fixed step budget).
# Re-running resumes each unfinished model from runs/<model>_front/last.pt and skips finished ones.
cd "$(dirname "$0")"
declare -A W=([i3d]="--weights weights/rgb_imagenet.pt" [swin3d_t]="--weights weights/swin3d_t-7615ae03.pth" [spoter]="")
GPUS=$(nvidia-smi -L | wc -l)
declare -A STEPS=([i3d]=5000 [swin3d_t]=5000 [spoter]=10000)  # fixed per run so small k still trains long enough
for job in "$@"; do
  m=${job%%:*}; k=${job#*:}; [ "$k" = "$job" ] && k=0
  out=runs/${m}_front; extra=""
  [ "$k" != 0 ] && { out=runs/${m}_front_k$k; extra="--k $k --steps ${STEPS[$m]} --evals 40"; }
  [ -f "$out/DONE" ] && { echo "skip $job (done)"; continue; }
  mkdir -p "$out"
  torchrun --standalone --nproc_per_node "$GPUS" train.py --model "$m" --data data --out "$out" ${W[$m]} $extra \
    >> "$out/stdout.txt" 2>&1 || { echo "$job failed, see $out/stdout.txt"; exit 1; }
done
echo QUEUE_DONE
