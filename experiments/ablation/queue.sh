source "$(dirname "$0")/env.sh"
wait_for(){
 until test -s "$1"; do if ! kill -0 "$(cat "$w/gpu.pid")" 2>/dev/null; then test -s "$1" || exit 3; fi; sleep 4; done
}
wait_for "$w/input/long_only.jsonl"
bash "$w/run.sh" "import runarms;runarms.measure('mechanical')" > "$w/mechanical.log" 2>&1 &
p1=$!
wait_for "$w/edited/paraphrase.jsonl"
bash "$w/run.sh" "import runarms;runarms.measure('paraphrase')" > "$w/paraphrase.log" 2>&1 &
p2=$!
wait_for "$w/edited/copyedit.jsonl"
bash "$w/run.sh" "import runarms;runarms.measure('copyedit')" > "$w/copyedit.log" 2>&1 &
p3=$!
sleep 6
bash "$w/run.sh" "import runarms;runarms.validate()" > "$w/quality.log" 2>&1
wait "$p1"; wait "$p2"; wait "$p3"
echo complete
