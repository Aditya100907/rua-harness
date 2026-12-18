# Sourced by every job: environment, paths, headless rendering.
module load miniconda >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /nfs/roberts/project/pi_dr877/ak3288/envs/dem
export PROJ=/nfs/roberts/project/pi_dr877/ak3288 SCR=/nfs/roberts/scratch/pi_dr877/ak3288
export ROOT=$PROJ/apollo-lab REPO=$PROJ/apollo-lab/rua-harness
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_CACHE=$SCR/cache/hf PYTHONPATH=$PROJ/apollo-lab/rua-harness
export RUA_DATA=$SCR/datasets RUA_FRAMES=$SCR/frames
export ALL_TASKS="CloseBlenderLid CloseFridge CloseToasterOvenDoor CoffeeSetupMug NavigateKitchen OpenCabinet OpenDrawer OpenStandMixerHead PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceDrawerToCounter PickPlaceSinkToCounter PickPlaceToasterToCounter SlideDishwasherRack TurnOffStove TurnOnElectricKettle TurnOnMicrowave TurnOnSinkFaucet"
# Dec 18: scratch refused every new file for ak3288 ("Disk quota exceeded" with group space free). When it is not
# writable, temp files go to the node's local disk and Hugging Face reads its cache offline (no lock files on scratch).
if ! ( : > $SCR/.rua_wtest ) 2>/dev/null; then
  export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID:-$$} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  mkdir -p $TMPDIR
  echo "scratch not writable: TMPDIR=$TMPDIR, HF offline"
fi
cd $PROJ/apollo-lab/runs
