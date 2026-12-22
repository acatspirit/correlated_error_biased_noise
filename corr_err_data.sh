#!/bin/bash
#SBATCH -e slurm_%A_%a.err               # Error file location
#SBATCH -o slurm_%A_%a.out 
#SBATCH -p common,gpu-common,scavenger,scavenger-gpu     # Show who you are and get priority
#SBATCH --array=0-450                # How many jobs do you have (the int variable $SLURM_ARRAY_TASK_ID)
#SBATCH -c 1
#SBATCH --mail-type=END        
#SBATCH --mail-user=am1155@duke.edu       # It will send you an email when the job is finishe$
#SBATCH --mem=500M                # Memory, keep it as 10G
#SBATCH --time=24:00:00            #4 Time limit hrs:min:sec
#SBATCH --job-name=code_cap_full_range.out                # How is your output is called, you n$

# python -u compass_code_correlated_error.py 
source /hpc/group/brownlab/am1155/pymatching_env/bin/activate 
python -u compass_code_correlated_error.py 