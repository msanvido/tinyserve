#!/usr/bin/env bash
# GCP startup-script: runs on every boot (including automatic Spot restart after preemption).
set -uo pipefail

BUCKET_CODE="gs://tinyllmvm-50m-736719481680/code/gpu50m_code.tar.gz"
mkdir -p /workspace/logs

# Ensure pyarrow available
python3 - <<'PY' || pip install --no-cache-dir pyarrow
import pyarrow
PY

# Pull latest code bundle from GCS (atomic extract into new dir then swap)
rm -rf /workspace/code_new
mkdir -p /workspace/code_new
gsutil -q cp "$BUCKET_CODE" /workspace/code_new/code.tar.gz
cd /workspace/code_new
tar -xzf code.tar.gz
rm -rf /workspace/code
mv /workspace/code_new /workspace/code

# Install systemd service once
cat > /etc/systemd/system/tinyllmvm-pipeline.service <<'SVC'
[Unit]
Description=tinyllmvm 50M GPU training pipeline
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/workspace/code
ExecStart=/bin/bash /workspace/code/gpu_50m/pipeline_supervisor.sh
Restart=always
RestartSec=20
StandardOutput=append:/workspace/logs/pipeline.log
StandardError=append:/workspace/logs/pipeline.log

[Install]
WantedBy=multi-user.target
SVC

systemctl daemon-reload
systemctl enable tinyllmvm-pipeline.service
systemctl restart tinyllmvm-pipeline.service
