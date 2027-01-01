#!/bin/bash

#SBATCH --ntasks-per-node=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:1,tmpfs:20G
#SBATCH --constraint=L
#SBATCH --time=2:00:00
#SBATCH --job-name=QwenQuantise
#SBATCH --output=qwen_quantise_%j.out
#SBATCH --error=qwen_quantise_%j.err

# Purging and reloading all modules to be sure of the job's environment
module purge
module load ucl-stack/2026-07

# Loading the modules your application needs to execute
module load compilers/gcc/12.3.0/gcc-12.3.0
module load cuda/13.3.0/gcc-12.3.0

# Outputting the nvidia information about the node
nvidia-smi

# Printing the location of the temporary directory
echo $TMPDIR

# Navigate to appropriate working dir and activate Python venv
cd ~/ACFS/MIRAGE
source ./.venv/bin/activate

# Lines to execute below here
export PYTHONUNBUFFERED=1
python ./scripts/quantise.py --models "./raw_data/quantisation_options/models.json" --quantisation_configs "./raw_data/quantisation_options/4bit.json"