#!/bin/bash
# Trains and evaluates separate conditional / unconditional networks (CFG_MNIST_Separate_Networks.ipynb).
# Two single-GPU jobs share the work: the main job goes through the lists from the front, the helper from the back.
# Finished networks and batches are kept, so resubmitting continues. The main job alone also finishes everything.
#   main:    sbatch ~/cfg-mnist/run_separate.sh
#   helper:  sbatch --qos=students_opportunistic --requeue --job-name=cfg_sep_help ~/cfg-mnist/run_separate.sh helper
#SBATCH --job-name=cfg_separate
#SBATCH --partition=12g
#SBATCH --gres=gpu:RTX2080Ti:1
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/parmidafatehidaryanlou/logs/cfg_separate_%j.out
#SBATCH --error=/mnt/home/parmidafatehidaryanlou/logs/cfg_separate_%j.out

NB=CFG_MNIST_Separate_Networks
if [ "$1" = helper ]; then
  export CFG_HELPER=1
  RUN="jupyter nbconvert --to script --stdout $NB.ipynb > /tmp/helper.py && python -u /tmp/helper.py"
else
  export CFG_HELPER=0
  RUN="jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output separate_done.ipynb $NB.ipynb"
fi
echo "Node: $(hostname)  Job: $SLURM_JOB_ID  Helper: $CFG_HELPER  Start: $(date)"
podman run --rm --name=cfg_$SLURM_JOB_ID --device=nvidia.com/gpu=all \
  -e CFG_HELPER -e CFG_SMOKE -e PYTHONPATH=/work -e MPLBACKEND=agg -e RUN="$RUN" \
  -v /mnt/home/$USER/cfg-mnist:/work:rw -w /work \
  docker.io/pytorch/pytorch:2.9.0-cuda12.6-cudnn9-runtime \
  bash -c '
    set -e
    pip install -q nbconvert ipykernel pandas matplotlib scipy jinja2 >/dev/null 2>&1
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    python -c "import torch;assert torch.cuda.is_available()"
    [ "$CFG_HELPER" = 1 ] || unset MPLBACKEND
    eval "$RUN"
  '
RC=$?
echo "EXIT CODE: $RC  End: $(date)"
exit $RC
