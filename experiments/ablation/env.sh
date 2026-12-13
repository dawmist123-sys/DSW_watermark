set -euo pipefail
w=$(dirname "$0")
r=$(dirname "$w")
s=$r/supplement
f=$r/fresh-evaluation
b=$f/benchmark
export PYTHONPATH="$PWD:$PWD/$r:$PWD/$s" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
