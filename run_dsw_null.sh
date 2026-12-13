#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=experiments
s="$root/supplement"
export PYTHONPATH="$PWD:$PWD/$root"
opt=$(python -c 'import json; print(json.load(open("joint-feedback/settings.json"))["model"])')
python -u "$s/paper_low_fpr.py" prepare
work="$s/large-nulls"
mkdir -p "$work/other-input"
ln -sfn "$PWD/$work/other_key.jsonl" "$work/other-input/other_key.jsonl"
python -u generate_watermark_edited_text.py --run "$work" --opt "$opt" --editor assets/qwen --out "$work/edited-model-null" --count 1160 --batch 22 --methods model_null --attacks paraphrase
python -u generate_watermark_edited_text.py --run "$work" --opt "$opt" --editor assets/qwen --out "$work/edited-human" --count 1160 --batch 22 --methods human --attacks paraphrase
python -u generate_watermark_edited_text.py --run "$work/other-input" --opt "$opt" --editor assets/qwen --out "$work/edited-other" --count 240 --batch 22 --methods other_key --attacks paraphrase
mkdir -p "$work/edited"
cat "$work/edited-model-null/paraphrase.jsonl" "$work/edited-human/paraphrase.jsonl" "$work/edited-other/paraphrase.jsonl" > "$work/edited/paraphrase.jsonl"
python -u "$s/paper_low_fpr.py" evaluate
echo "Large false-positive suite completed $(date -Is)"
