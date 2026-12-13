source "$(dirname "$0")/env.sh"
for m in candidate clean; do ln -sfn "$PWD/$f/confirmation/prepared/$m.jsonl" "$w/input/$m.jsonl"; done
while read -r arm bias rho power mode; do
 echo "$(date -Is) $arm"
 python -u "$r/guarded_generation.py" "$b/test" "$w/generated/$arm" --bias "$bias" --rho "$rho" --short-power "$power" --context-key-mode "$mode" --guard-mix .25 --repeat-penalty 2.1 --min-relative-prob .000008
 ln -sfn "$PWD/$w/generated/$arm/survival_0_guarded_groups_context.jsonl" "$w/input/$arm.jsonl"
done <<'ARMS'
context_only 0 .97 .65 normalized
green_only .75 0 .65 normalized
raw_context .75 .97 .65 raw
short_only .75 .97 1 normalized
long_only .75 .97 0 normalized
ARMS
echo "$(date -Is) generation done"
opt=$(python -c 'import json; print(json.load(open("joint-feedback/settings.json"))["model"])')
arms=(context_only green_only raw_context short_only long_only)
edit() {
 python -u generate_watermark_edited_text.py --run "$w/input" --opt "$opt" --editor assets/qwen --out "$w/edited" --count 220 --batch 20 --attacks "$1" --methods "${@:2}"
}
edit paraphrase "${arms[@]}"
edit copyedit clean candidate "${arms[@]}"
echo "$(date -Is) edits done"
