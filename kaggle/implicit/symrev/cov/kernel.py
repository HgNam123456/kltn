"""Kernel kgu-symrev-cov (CPU, không gọi LLM): ChainUpdate, vế sinh hai chiều (KGU_SYMMETRIC_ADD=1).
  1. Bước xét duyệt bằng đáp án chuẩn (--judge oracle) với K = 1, 2, 3: cột "độ phủ với đáp án chuẩn" của Bảng theo K.
  2. Quét ngưỡng lọc ở vế sinh (theta_sweep.py, K = 1): số ứng viên gửi cho LLM ở ngưỡng 0.5 và dữ liệu cho hình ngưỡng lọc.
     Chạy cả bản một chiều (KGU_SYMMETRIC_ADD=0) để đối chiếu với theta_sweep.json đã có (9416 cặp ở ngưỡng 0.5).
Kết quả ở /kaggle/working/out/."""
import os
import subprocess
import time

SRC = "/kaggle/working/kltn"
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)


def sh(cmd: str, env: dict | None = None) -> None:
    t0 = time.time()
    print(f"$ {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, env={**os.environ, **(env or {})}).returncode
    print(f"-> rc={rc} sau {(time.time() - t0) / 60:.1f} phút", flush=True)


sh(f"git clone -q --depth 1 -b chainupdate-sym https://github.com/HgNam123456/kltn.git {SRC}")
sh(f"cd {SRC} && git log -1 --oneline > {OUT}/commit.txt && pip install -q -e .")
data = f"{SRC}/data/chainupdate/chainupdate.jsonl"
py = {"PYTHONPATH": SRC, "PYTHONIOENCODING": "utf-8"}
for k in (1, 2, 3):
    sh(f"cd {SRC} && python -u scripts/run_eval.py --jsonl {data} --extractor gold_explicit --judge oracle "
       f"--max-calls {k} --workers 4 --out {OUT}/oracle_sym1_k{k}.jsonl > {OUT}/oracle_sym1_k{k}.log 2>&1",
       {**py, "KGU_SYMMETRIC_ADD": "1"})
sh(f"cd {SRC} && python scripts/score_chainupdate.py --data {data} {OUT}/oracle_sym1_k1.jsonl {OUT}/oracle_sym1_k2.jsonl "
   f"{OUT}/oracle_sym1_k3.jsonl --json {OUT}/score_oracle_sym1.json > {OUT}/score_oracle_sym1.txt 2>&1", py)
for sym in ("1", "0"):
    sh(f"cd {SRC} && python -u kaggle/implicit/symrev/cov/theta_sweep.py {SRC} {OUT}/theta_sweep_sym{sym}.json "
       f"> {OUT}/theta_sweep_sym{sym}.log 2>&1", {**py, "KGU_SYMMETRIC_ADD": sym})
print(open(f"{OUT}/score_oracle_sym1.txt", encoding="utf8").read())
for sym in ("1", "0"):
    print(open(f"{OUT}/theta_sweep_sym{sym}.log", encoding="utf8").read()[-1500:])
