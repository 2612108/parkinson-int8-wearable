#!/usr/bin/env bash
# R7
cd ~/Desktop/PARKINSON || exit 1
K=""
for c in "$(command -v kaggle)" "$HOME/.local/bin/kaggle" "$HOME/Desktop/PARKINSON/.venv/bin/kaggle" "$HOME/.venv/bin/kaggle"; do
  [ -n "$c" ] && [ -x "$c" ] && { K="$c"; break; }
done
[ -z "$K" ] && K="$(ls -1 $HOME/.local/bin/kaggle $HOME/*/bin/kaggle $HOME/Desktop/*/.venv/bin/kaggle 2>/dev/null | head -1)"
echo "kaggle=$K"
# use the PARKINSON project's own Kaggle account (nguynthqunhlu) for this script only; the machine default is left unchanged
TOK="$HOME/.kaggle/access_token.nguynthqunhlu"
[ -s "$TOK" ] || { echo "missing $TOK"; exit 1; }
export KAGGLE_API_TOKEN="$(cat "$TOK")"
for n in p56n0 p56n1 p56d0 p56d1 p56g0; do
  echo "== $n $(date -Iseconds)"; "$K" kernels push -p kaggle/$n 2>&1 | tail -3
done
