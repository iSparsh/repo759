#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0-00:30:00
#SBATCH -J hw07-task2
#SBATCH -o hw07-task2-%j.csv
#SBATCH -e hw07-task2-%j.err

set -euo pipefail

# Part (b): time vs N for N = 2^10 .. 2^30 with 1024 and 256 threads per block.
# threads_per_block must be a power of 2 for reduce_kernel.
# Submit from the repo759 directory: sbatch slurm/hw7/hw07_task2.sh
[[ -d HW07 ]] || { print -u2 'Submit this script from the repo759 directory.'; exit 1; }
module load nvidia/cuda

# Load all kernels at context creation so the first launch doesn't pay a
# lazy-loading cost that would swamp the small-N timings.
export CUDA_MODULE_LOADING=EAGER

bin=$(mktemp -d)
trap 'rm -rf "$bin"' EXIT

cd HW07
nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o "$bin/task2"

print 'threads_per_block,N,sum,time_ms'
for threads in 1024 256; do
  for exponent in {10..30}; do
    N=$(( 2 ** exponent ))
    result=("${(@f)$("$bin/task2" "$N" "$threads")}")
    if (( ${#result} != 2 )); then
      print -u2 "Expected two output lines for N=$N, threads=$threads."
      exit 1
    fi
    print "$threads,$N,$result[1],$result[2]"
  done
done
