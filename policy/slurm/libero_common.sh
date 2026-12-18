# Sourced by LIBERO jobs: the separate libero env (robosuite 1.4.1, MuJoCo 2.3.7), paths, headless rendering.
module load miniconda >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
export PROJ=/nfs/roberts/project/pi_dr877/ak3288 SCR=/nfs/roberts/scratch/pi_dr877/ak3288
export ROOT=$PROJ/apollo-lab REPO=$PROJ/apollo-lab/rua-harness LIBERO_ENV=$PROJ/envs/libero
conda activate $LIBERO_ENV 2>/dev/null || true
export LIBERO_CONFIG_PATH=$PROJ/libero_config LIBERO_DATA=$SCR/datasets/libero
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_CACHE=$SCR/cache/hf PIP_CACHE_DIR=$SCR/cache/pip
export CONDA_PKGS_DIRS=$SCR/cache/conda_pkgs TMPDIR=$SCR/cache/tmp PYTHONPATH=$REPO
export LP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
# Dec 18: scratch refused every new file for ak3288 ("Disk quota exceeded" with group space free). When it is not
# writable, temp files go to the node's local disk and Hugging Face reads its cache offline (no lock files on scratch).
if ! ( : > $SCR/.rua_wtest ) 2>/dev/null; then
  export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID:-$$} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  mkdir -p $TMPDIR
  echo "scratch not writable: TMPDIR=$TMPDIR, HF offline"
fi
mkdir -p $ROOT/runs/libero
cd $ROOT/runs/libero
