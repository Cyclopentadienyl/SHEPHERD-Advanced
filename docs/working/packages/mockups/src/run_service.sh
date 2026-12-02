#!/bin/bash
# Start the real service from the repository in a scratch state, never on real data
# (the Datasets mockups' run_service.sh, with the transfer folder and the source files folder set).
#   $1 = port
# Environment: MOCKUP_WORK, a scratch folder for the service's state and data (required), which
#              holds data/workspaces/demo (scripts/setup_demo.py, then src/seed_runs.py);
#              PY, the Python with the repository's dependencies (default: python).
set -eu
W=${MOCKUP_WORK:?set MOCKUP_WORK to a scratch folder}
REPO=$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)
V=$W/svc
mkdir -p "$V" "$W/data/registry" "$W/data/import" "$W/data/sources" "$W/data/transfer"
for v in $(env | grep -o '^GRADIO_[A-Z_]*' || true); do unset "$v"; done
for v in $(env | grep -o '^SHEPHERD_[A-Z_0-9]*' || true); do unset "$v"; done
export GRADIO_ANALYTICS_ENABLED=False CUDA_VISIBLE_DEVICES=''
export HOME=$V/home XDG_CONFIG_HOME=$V/config XDG_STATE_HOME=$V/state SHEPHERD_STATE_DIR=$V/state SHEPHERD_SETTINGS_FILE=$V/settings/deployment.json
export SHEPHERD_LOCAL_ENTRY=1 SHEPHERD_BIND_HOST=127.0.0.1 SHEPHERD_DEVICE=cpu
export SHEPHERD_WORKSPACES_ROOT=$W/data/workspaces SHEPHERD_REGISTRY=$W/data/registry \
       SHEPHERD_INTAKE_DIR=$W/data/import SHEPHERD_SOURCES_DIR=$W/data/sources \
       SHEPHERD_TRANSFER_DIR=$W/data/transfer
cd "$REPO"
exec "${PY:-python}" -m uvicorn src.api.main:app --host 127.0.0.1 --port "$1" > "$V/service.log" 2>&1
