#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0-00:30:00
#SBATCH -J hw06-task1
#SBATCH -o hw06-task1-%j.csv
#SBATCH -e hw06-task1-%j.err

set -euo pipefail

# Submit from the repo759 directory: sbatch slurm/hw6/hw06_task1.sh
[[ -d HW06 ]] || { print -u2 'Submit this script from the repo759 directory.'; exit 1; }
module load nvidia/cuda

bin=$(mktemp -d)
trap 'rm -rf "$bin"' EXIT

cd HW06
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o "$bin/task1"

print 'threads_per_block,n,last_element,time_ms'
for threads in 1024 512; do
  for exponent in {5..14}; do
    n=$(( 2 ** exponent ))
    result=("${(@f)$("$bin/task1" "$n" "$threads")}")
    if (( ${#result} != 2 )); then
      print -u2 "Expected two output lines for n=$n, threads=$threads."
      exit 1
    fi
    print "$threads,$n,$result[1],$result[2]"
  done
done
