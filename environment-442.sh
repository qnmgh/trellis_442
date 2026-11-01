# Source this file in a Great Lakes Bash shell.
# It activates software only; it does not allocate CPU/GPU resources.
module load mamba/py3.10 cuda/11.8.0 gcc/11.2.0
eval "$(conda shell.bash hook)"
conda activate /home/shaokai/.conda/envs/trellis_442

# Set cache paths AFTER loading the school module, which sets its own cache.
export CONDA_PKGS_DIRS=/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442/conda-pkgs
export PIP_CACHE_DIR=/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442/pip-cache
export HF_HOME=/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442/huggingface
export TORCH_HOME=/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442/torch-cache
export U2NET_HOME=/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442/rembg
export XDG_CACHE_HOME=/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442/cache
export TORCH_EXTENSIONS_DIR=/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442/torch-extensions
export PYTHONNOUSERSITE=1
