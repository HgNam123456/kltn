#!/usr/bin/env bash
# Thử đẩy các lát cho đến khi có chỗ GPU. Dùng: retry_push.sh <phase> <lát> [<lát> ...], vd: retry_push.sh seeded s1b s2b
cd /c/Users/ADMIN/Desktop/kltn_sym || exit 1
export PYTHONUTF8=1
phase=$1; shift
todo="$*"
for i in $(seq 1 600); do
  left=""
  for s in $todo; do
    out=$(python kaggle/implicit/symrev/symrev.py push "$phase" "$s" 2>&1 | tail -1)
    echo "$(date +%H:%M:%S) $s: $out"
    case "$out" in *successfully*) ;; *) left="$left $s" ;; esac
  done
  todo=$left
  [ -z "$todo" ] && break
  sleep 60
done
echo "done $(date +%H:%M:%S)"
