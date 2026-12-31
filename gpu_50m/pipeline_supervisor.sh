#!/usr/bin/env bash
# Persistent supervisor: runs stages when armed via /workspace/arm_stageN, skips completed stages.
set -uo pipefail
cd /workspace/code
export PYTHONPATH=/workspace/code
export OMP_NUM_THREADS=4

STAGE_FILE="/workspace/armed_stage"
# If never armed before, default to stage 1 (pretrain)
if [ ! -f "$STAGE_FILE" ]; then
  echo 1 > "$STAGE_FILE"
fi

echo "[supervisor] started at $(date -u)" 

while true; do
  TARGET=$(cat "$STAGE_FILE" 2>/dev/null || echo 1)

  if [ "$TARGET" -ge 1 ] && [ ! -f /workspace/stage1.done ]; then
    echo "[supervisor] running Stage 1: pretrain_50m"
    # Check for resume hint params file if present
    EXTRA_ARGS=""
    [ -f /workspace/stage1_args.txt ] && EXTRA_ARGS=$(cat /workspace/stage1_args.txt)
    python3 -u gpu_50m/pretrain_50m.py --bucket-dir gs://tinyllmvm-50m-736719481680/runs/50m_r1 $EXTRA_ARGS >> /workspace/logs/stage1.log 2>&1
    rc=$?
    if [ $rc -eq 0 ] && [ -f /workspace/pretrain_50m/PRETRAIN_COMPLETE ]; then
      touch /workspace/stage1.done
      echo "[supervisor] Stage 1 complete at $(date -u)" >> /workspace/logs/pipeline.log
      gsutil -q cp /workspace/logs/stage1.log gs://tinyllmvm-50m-736719481680/runs/50m_r1/stage1.log || true
    else
      echo "[supervisor] Stage 1 exited rc=$rc; retrying in 30s (resumes from checkpoint)" >> /workspace/logs/pipeline.log
      sleep 30
    fi
    continue
  fi

  if [ "$TARGET" -ge 2 ] && [ -f /workspace/stage1.done ] && [ ! -f /workspace/stage2.done ]; then
    echo "[supervisor] running Stage 2: SFT 50M"
    python3 -u gpu_50m/sft_50m.py --bucket-dir gs://tinyllmvm-50m-736719481680/runs/50m_r1 $([ -f /workspace/stage2_args.txt ] && cat /workspace/stage2_args.txt) >> /workspace/logs/stage2.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      touch /workspace/stage2.done
      gsutil -q cp /workspace/logs/stage2.log gs://tinyllmvm-50m-736719481680/runs/50m_r1/stage2.log || true
    else
      echo "[supervisor] Stage 2 exited rc=$rc; retrying in 30s" >> /workspace/logs/pipeline.log
      sleep 30
    fi
    continue
  fi

  if [ "$TARGET" -ge 3 ] && [ -f /workspace/stage2.done ] && [ ! -f /workspace/stage3.done ]; then
    echo "[supervisor] running Stage 3: GRPO/RLVR 50M"
    python3 -u gpu_50m/grpo_50m.py --bucket-dir gs://tinyllmvm-50m-736719481680/runs/50m_r1 $([ -f /workspace/stage3_args.txt ] && cat /workspace/stage3_args.txt) >> /workspace/logs/stage3.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      touch /workspace/stage3.done
      gsutil -q cp /workspace/logs/stage3.log gs://tinyllmvm-50m-736719481680/runs/50m_r1/stage3.log || true
    else
      echo "[supervisor] Stage 3 exited rc=$rc; retrying in 30s" >> /workspace/logs/pipeline.log
      sleep 30
    fi
    continue
  fi

  sleep 30
done
