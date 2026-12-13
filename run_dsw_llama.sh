#!/usr/bin/env bash
set -euo pipefail
root=experiments
s="$root/supplement"
work="$s/llama-full-dsw"
export PYTHONPATH="$PWD:$PWD/$root:$PWD/$s"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'import llama_generate as l; l.METHODS=(); l.main()' llama --batch 8
python -u "$s/llama_full_generate.py" "$work/generated"
methods=(clean dsw kgw morphmark_author automark textseal2 textseal synthid dualguard unigram dualga_026 dualga)
for m in "${methods[@]}"; do test -s "$work/generated/$m.jsonl"; done
mkdir -p "$work/calibration-input"
ln -sfn "$PWD/$s/llama/calibration.jsonl" "$work/calibration-input/clean.jsonl"
for attack in copyedit paraphrase; do
  count=220; if [[ "$attack" == paraphrase ]]; then count=100; fi
  if [[ ! -s "$work/edited/$attack.jsonl" ]]; then
    python -u generate_watermark_edited_text.py --run "$work/generated" --opt "$s/llama31" --editor assets/qwen --out "$work/edited" --count "$count" --batch 20 --methods "${methods[@]}" --attacks "$attack"
  fi
  if [[ ! -s "$work/editor-calibration/$attack.jsonl" ]]; then
    python -u generate_watermark_edited_text.py --run "$work/calibration-input" --opt "$s/llama31" --editor assets/qwen --out "$work/editor-calibration" --count 300 --batch 20 --methods clean --attacks "$attack"
  fi
done
python -u "$s/llama_paper_evaluate.py" "$work"
