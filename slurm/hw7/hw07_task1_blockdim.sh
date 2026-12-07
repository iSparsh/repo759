#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=10G
#SBATCH -t 0-00:30:00
#SBATCH -J hw07-task1-blockdim
#SBATCH -o hw07-task1-blockdim-%j.csv
#SBATCH -e hw07-task1-blockdim-%j.err

set -euo pipefail

# Part (c): time vs block_dim at n = 2^14. block_dim is capped at 32 because a
# block can hold at most 32 * 32 = 1024 threads.
# Submit from the repo759 directory: sbatch slurm/hw7/hw07_task1_blockdim.sh
[[ -d HW07 ]] || { print -u2 'Submit this script from the repo759 directory.'; exit 1; }
module load nvidia/cuda

# Load all kernels at context creation so the first (int) launch doesn't pay a
# lazy-loading cost that would swamp the small-n timings.
export CUDA_MODULE_LOADING=EAGER

bin=$(mktemp -d)
trap 'rm -rf "$bin"' EXIT

cd HW07
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o "$bin/task1"

# task1 prints 9 lines: first, last, time_ms for int, float, then double
run_task1() {
  local n=$1 block_dim=$2
  local result=("${(@f)$("$bin/task1" "$n" "$block_dim")}")
  if (( ${#result} != 9 )); then
    print -u2 "Expected nine output lines for n=$n, block_dim=$block_dim."
    exit 1
  fi
  local types=(int float double)
  for i in {1..3}; do
    local base=$(( (i - 1) * 3 ))
    print "$block_dim,$n,$types[$i],$result[$((base + 1))],$result[$((base + 2))],$result[$((base + 3))]"
  done
}

print 'block_dim,n,type,first_element,last_element,time_ms'
for block_dim in 4 8 12 16 20 24 28 32; do
  run_task1 $(( 2 ** 14 )) "$block_dim"
done
