"""Kernel kgu-chain-rest-a (làn GPU): ChainUpdate, cấu hình llm_gate, chạy NỐT phần còn thiếu để bảng theo K đủ 1.000 tin.
Lượt gốc (kernel kgu-synth, commit 752c275, results/kaggle/implicit/chainupdate_a) bị dừng ở giờ chót 3 giờ: K = 2 xong tin
0 tới 709 (tin 227 lỗi đầu ra của LLM), K = 3 xong tin 0 tới 520. Kernel này chạy:
  - K = 2, tin 710 tới 999;
  - K = 2, riêng tin 227;
  - K = 3, tin 521 tới 679 (tin 680 tới 999 ở kernel kgu-chain-rest-b của tài khoản thứ hai).
Kết quả nối với tệp của lượt gốc theo idx rồi chấm lại bằng scripts/score_chainupdate.py.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=synth)."""
import json
import os
import subprocess

BASE = {"IMPLICIT_JOB": "synth", "IMPLICIT_SYNTH_SYM": "0", "IMPLICIT_SYNTH_CFGS": "llm_gate", "IMPLICIT_SYNTH_SCALE": "1.5"}
os.environ["LANE_STAGES"] = json.dumps([
    {"name": "k2_710_999", "runner": "implicit", "env": {**BASE, "IMPLICIT_SYNTH_K": "2", "IMPLICIT_SYNTH_OFFSET": "710"}},
    {"name": "k2_227", "runner": "implicit",
     "env": {**BASE, "IMPLICIT_SYNTH_K": "2", "IMPLICIT_SYNTH_OFFSET": "227", "IMPLICIT_SYNTH_LIMIT": "228"}},
    {"name": "k3_521_679", "runner": "implicit",
     "env": {**BASE, "IMPLICIT_SYNTH_K": "3", "IMPLICIT_SYNTH_OFFSET": "521", "IMPLICIT_SYNTH_LIMIT": "680"}},
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b feat/core-pipeline https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
