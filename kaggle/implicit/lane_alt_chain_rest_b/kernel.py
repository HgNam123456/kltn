"""Kernel kgu-chain-rest-b (làn GPU, tài khoản thứ hai): ChainUpdate, cấu hình llm_gate, K = 3, tin 680 tới 999.
Là nửa sau của phần K = 3 còn thiếu (lượt gốc kgu-synth, commit 752c275, mới xong tin 0 tới 520); tin 521 tới 679 và
phần K = 2 còn thiếu ở kernel kgu-chain-rest-a. Kết quả nối với tệp của lượt gốc theo idx rồi chấm lại bằng
scripts/score_chainupdate.py.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=synth)."""
import json
import os
import subprocess

os.environ["LANE_STAGES"] = json.dumps([
    {
        "name": "k3_680_999",
        "runner": "implicit",
        "env": {
            "IMPLICIT_JOB": "synth",
            "IMPLICIT_SYNTH_SYM": "0",
            "IMPLICIT_SYNTH_CFGS": "llm_gate",
            "IMPLICIT_SYNTH_K": "3",
            "IMPLICIT_SYNTH_SCALE": "1.5",
            "IMPLICIT_SYNTH_OFFSET": "680"
        }
    }
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b feat/core-pipeline https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
