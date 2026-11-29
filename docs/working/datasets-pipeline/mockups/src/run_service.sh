#!/bin/bash
# Start the real service from the repository in a scratch state, never on real data.
#   $1 = cfg | first   (cfg: an empty registry, an import folder and the synthetic demo workspace;
#                       first: nothing set)
#   $2 = port
# Environment: MOCKUP_WORK, a scratch folder for the services' state and data (required);
#              PY, the Python with the repository's dependencies (default: python).
set -eu
W=${MOCKUP_WORK:?set MOCKUP_WORK to a scratch folder}
REPO=$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)
V=$W/svc-$1
mkdir -p "$V"
for v in $(env | grep -o '^GRADIO_[A-Z_]*' || true); do unset "$v"; done
for v in $(env | grep -o '^SHEPHERD_[A-Z_0-9]*' || true); do unset "$v"; done
export GRADIO_ANALYTICS_ENABLED=False CUDA_VISIBLE_DEVICES=''
export HOME=$V/home XDG_CONFIG_HOME=$V/config XDG_STATE_HOME=$V/state SHEPHERD_STATE_DIR=$V/state SHEPHERD_SETTINGS_FILE=$V/settings/deployment.json
export SHEPHERD_LOCAL_ENTRY=1 SHEPHERD_BIND_HOST=127.0.0.1 SHEPHERD_DEVICE=cpu
if [ "$1" = cfg ]; then
  export SHEPHERD_WORKSPACES_ROOT=$W/data/workspaces SHEPHERD_REGISTRY=$W/data/registry SHEPHERD_INTAKE_DIR=$W/data/import
fi
cd "$REPO"
exec "${PY:-python}" -m uvicorn src.api.main:app --host 127.0.0.1 --port "$2" > "$V/service.log" 2>&1
