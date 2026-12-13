#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
root=experiments
name=soft25; mix=.25; penalty=2.1; bias=.75; rho=.97; power=.65
evaluation="$root/fresh-evaluation"
benchmark="$evaluation/benchmark"
run="$benchmark/test"
target="$evaluation/confirmation"
mkdir -p "$target"
opt=$(python -c 'import json; print(json.load(open("joint-feedback/settings.json"))["model"])')
python -u optimize_watermark_embedding.py --fresh --resume --out "$run" --names canonical_guard --count 220 --calibration 500 --seed 9632741
methods=(automark textseal2 textseal synthid kgw unigram)
python -u run_optimization_baselines.py --run "$run" --out "$benchmark/baselines" --methods "${methods[@]}"
python -u dsw_zero_strength.py "$run" --out "$benchmark/marked" --strength 0 --group-keys context
ln -sfn survival_0_groups_context.jsonl "$benchmark/marked/blend_group_fusion.jsonl"
python -u "$root/guarded_generation.py" "$run" "$target/candidate" --min-relative-prob .000008 --guard-mix "$mix" --repeat-penalty "$penalty" --bias "$bias" --rho "$rho" --short-power "$power"
controls=(automark_094 textseal2_090)
if [[ "$mix" != 0 ]]; then controls+=(automark_guard000008 textseal2_guard000008); fi
python -u "$root/quality_controls.py" "$run" "$target/matched-baselines" --only "${controls[@]}" --guard-mix "$mix"
mkdir -p "$benchmark/editor-input" "$benchmark/calibration-input"
for method in clean canonical_guard; do
  ln -sfn "$PWD/$run/$method.jsonl" "$benchmark/editor-input/$method.jsonl"
done
for method in "${methods[@]}"; do
  ln -sfn "$PWD/$benchmark/baselines/$method.jsonl" "$benchmark/editor-input/$method.jsonl"
done
ln -sfn "$PWD/$run/calibration.jsonl" "$benchmark/calibration-input/clean.jsonl"
python -u "$root/fresh_score.py" confirmation prepare
python -u "$root/fresh_score.py" confirmation quality
edit() {
  local input=$1 out=$2 count=$3 batch=$4
  shift 4
  python -u generate_watermark_edited_text.py --run "$input" --opt "$opt" --editor assets/qwen --out "$out" --count "$count" --batch "$batch" --methods "$@" --attacks paraphrase
}
edit "$benchmark/editor-input" "$benchmark/baseline-edited" 220 22 clean canonical_guard "${methods[@]}"
edit "$benchmark/calibration-input" "$benchmark/editor-calibration" 300 20 clean
edit "$benchmark/marked" "$benchmark/marked-edited" 220 20 blend_group_fusion
edit "$target/prepared" "$target/edits" 220 20 candidate "${controls[@]}"
NDSW_AUDIT_NO_DUALGUARD=1 python -u "$root/fresh_score.py" confirmation detection
echo "fresh validation completed $(date -Is)"
