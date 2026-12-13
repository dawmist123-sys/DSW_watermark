#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
r=experiments
s=$r/supplement
w=$r/ablation
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/$r:$PWD/$s"
case "${1:-check}" in
 check) python dsw_preflight.py --gpu ;;
 opt) bash run_dsw_opt.sh ;;
 llama) bash run_dsw_llama.sh ;;
 ablation)
   test -s "$r/fresh-evaluation/confirmation/prepared/candidate.jsonl" || { echo 'Run opt first'; exit 2; }
   mkdir -p "$w"/{input,generated,edited}
   bash "$w/gpu.sh"
   bash "$w/queue.sh" ;;
 stats)
   python "$s/bootstrap_primary.py"
   python "$s/audit_common_lengths.py" opt "$r/fresh-evaluation/item-scores.json" "$s/common-opt.json"
   python "$s/audit_common_lengths.py" llama "$s/llama-full-dsw/report.json" "$s/common-llama.json" ;;
 semantics) python "$s/paper_semantics.py" qwen ;;
 null) bash run_dsw_null.sh ;;
 branches)
   bash "$w/run.sh" "import paper_core as c;c.branches(False);c.branches(True)"
   python "$w/paired.py" opt llama ;;
 all) for job in check opt llama ablation stats branches semantics null; do bash run_dsw.sh "$job"; done ;;
 *) echo 'Use check|opt|llama|ablation|stats|branches|semantics|null|all'; exit 2 ;;
esac
