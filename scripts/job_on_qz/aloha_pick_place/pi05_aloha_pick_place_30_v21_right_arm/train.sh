#!/bin/bash

# Run directly in the interactive job shell; use 4 or 8 visible H100/H200 GPUs.
# bash scripts/job_on_qz/aloha_pick_place/pi05_aloha_pick_place_30_v21_right_arm/train.sh
set -euo pipefail

/bin/bash -lc '
set -euo pipefail
cd /inspire/hdd/project/robot-dna/czxs26220295/zehao/openpi
source /inspire/hdd/project/robot-dna/czxs26220295/miniconda3/etc/profile.d/conda.sh
if conda env list | rg -q "^[[:space:]]*zehao_openpi[[:space:]]"; then
    conda activate zehao_openpi
fi
export OPENPI_ROOT=/inspire/hdd/project/robot-dna/czxs26220295/zehao/openpi
export PATH="/inspire/hdd/project/robot-dna/czxs26220295/bin:$PATH"
export HF_LEROBOT_HOME=/inspire/hdd/project/robot-dna/czxs26220295/zehao/dataset/lerobot
export WANDB_MODE=offline
ConfigName=pi05_aloha_pick_place_30_v21_right_arm
RepoId=Zehao123/aloha_pick_place_30_v21
LogName="${ConfigName}_$(date +%Y%m%d_%H%M%S)"
mkdir -p Logs/train
exec > >(tee "Logs/train/${LogName}.log") 2>&1

echo "Config: ${ConfigName}"
echo "Dataset: ${HF_LEROBOT_HOME}/${RepoId}"
echo "Log: Logs/train/${LogName}.log"
echo "Right arm: state/action indices 7:14; left arm and cam_left masked"
if [[ ! -f "${HF_LEROBOT_HOME}/${RepoId}/meta/info.json" ]]; then
    echo "Missing dataset: ${HF_LEROBOT_HOME}/${RepoId}" >&2
    exit 1
fi
if [[ ! -f model/pi05_base/params/_METADATA ]]; then
    echo "Missing base checkpoint: model/pi05_base/params" >&2
    exit 1
fi
GpuCount=$(uv run --project . --no-sync python -c "import jax; print(jax.device_count())")
if [[ ${GpuCount} != 4 && ${GpuCount} != 8 ]]; then
    echo "Expected 4 or 8 visible H100/H200 GPUs; found ${GpuCount}" >&2
    exit 1
fi
StatsPath="assets/${ConfigName}/${RepoId}/norm_stats.json"
if [[ ! -f ${StatsPath} ]]; then
    echo "Computing norm stats: ${StatsPath}"
    uv run --project . --no-sync python scripts/compute_norm_stats.py --config-name=${ConfigName}
else
    echo "Using norm stats: ${StatsPath}"
fi

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run --project . --no-sync python scripts/train.py ${ConfigName} \
    --exp-name=${LogName} \
    --fsdp-devices=${GpuCount} \
    --num-workers=${GpuCount} \
    --overwrite
'
