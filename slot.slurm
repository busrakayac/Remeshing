#!/bin/bash
#SBATCH --job-name=cross_conv
#SBATCH --output=output_%A_%a.txt
#SBATCH --error=error_%A_%a.txt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --mem=32G
#SBATCH --partition=tue.default.q
#SBATCH --array=0-1%2

module purge
module load Umbrella/2024
module load Python/3.10.13-GCCcore-11.3.0
module load imkl/2025.1.0
module load libGLU/9.0.2-GCCcore-11.3.0
source ~/myenv/bin/activate

BASE=/scratch-shared/20236379/cross_slot_

H_M=(0.000008 0.00000533)
DT_MS=(0.0005 0.0005)
CASE_NAMES=(crossslot_m2 crossslot_m3)

IDX=${SLURM_ARRAY_TASK_ID}
INIT=0.001
DT=${DT_MS[$IDX]}

export MESH_SIZE="${H_M[$IDX]}m"
export TIME_STEP="${DT}ms"
export RAMP_INIT="${INIT}s"
export REMESH_J_THRESHOLD=0.6
export END_TIME=0.15s

# Nutils / MKL
export NUTILS_MATRIX=mkl
export NUTILS_NPROCS=1
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Separate directory for each simulation
RUN_DIR=${BASE}/runs/${CASE_NAMES[$IDX]}_job${SLURM_ARRAY_JOB_ID}

mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

ln -sfn "$BASE/crosschannel_2.geo" "$RUN_DIR/crosschannel_2.geo"

echo "======================================"
echo "Array job      : $SLURM_ARRAY_JOB_ID"
echo "Array task     : $SLURM_ARRAY_TASK_ID"
echo "Case           : ${CASE_NAMES[$IDX]}"
echo "Mesh size      : $MESH_SIZE"
echo "Timestep       : $TIME_STEP"
echo "Ramp-up        : $RAMP_INIT"
echo "Threshold      : $REMESH_J_THRESHOLD"
echo "Working dir    : $RUN_DIR"
echo "CPUs           : $SLURM_CPUS_PER_TASK"
echo "======================================"

python -c "import nutils; print('Nutils:', nutils.__version__)"

cd "$BASE"
git rev-parse --short HEAD || echo "(not a git repo)"

cd "$RUN_DIR"

srun --cpus-per-task=$SLURM_CPUS_PER_TASK python -u "$BASE/cross_slot.py" main
