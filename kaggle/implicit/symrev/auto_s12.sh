#!/usr/bin/env bash
# Chờ K=1 của tin 0-250 xong -> gộp hạt giống đủ 1000 tin -> đẩy lên nhánh -> đẩy s1, s2 (thử lại đến khi có chỗ GPU).
cd /c/Users/ADMIN/Desktop/kltn_sym || exit 1
export PYTHONUTF8=1
S=kaggle/implicit/symrev/symrev.py
for i in $(seq 1 600); do
  python $S fetch k1 >/dev/null 2>&1
  if python $S merge > results/kaggle/implicit/symrev/merge.log 2>&1; then
    cat results/kaggle/implicit/symrev/merge.log
    break
  fi
  sleep 60
done
git add kaggle/implicit/symrev/seed_sym_call1.jsonl
git commit -qm "symrev: full seed for all 1000 items

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q origin chainupdate-sym
echo "seed pushed $(date +%H:%M:%S)"
todo="s1 s2"
for i in $(seq 1 600); do
  left=""
  for s in $todo; do
    out=$(python $S push seeded $s 2>&1 | tail -1)
    echo "$(date +%H:%M:%S) $s: $out"
    case "$out" in *successfully*) ;; *) left="$left $s" ;; esac
  done
  todo=$left
  [ -z "$todo" ] && break
  sleep 60
done
echo "done $(date +%H:%M:%S)"
