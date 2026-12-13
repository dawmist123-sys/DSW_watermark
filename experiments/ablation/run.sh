source "$(dirname "$0")/env.sh"
export PYTHONPATH="$PWD/$w:$PYTHONPATH"
cd "$PWD"
python -u -c "$1"
