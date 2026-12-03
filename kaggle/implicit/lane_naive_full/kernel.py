"""Kernel kgu-naive-full (làn GPU): hệ so sánh LLM đọc lân cận 1-hop trên cả 1.000 tin của ChainUpdate, KHÔNG giới hạn
số cạnh trong prompt (lượt cũ ở kgu-synth-b giới hạn 80 cạnh mỗi tin, 238 tin bị cắt bớt). Danh sách dài nhất là 462 cạnh,
nên mỗi khe của llama-server được 16.384 token (2 khe thay cho 4) và đầu ra được tối đa 4.096 token.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=synth)."""
import json
import os
import subprocess

os.environ["LANE_STAGES"] = json.dumps([
    {"name": "naive_full", "runner": "implicit", "env": {"IMPLICIT_JOB": "synth", "IMPLICIT_SYNTH_SYM": "0",
                                                         "IMPLICIT_SYNTH_CFGS": "naive",
                                                         "IMPLICIT_NAIVE_MAX": "100000",
                                                         "IMPLICIT_NAIVE_MAX_TOKENS": "4096",
                                                         "IMPLICIT_CTX": "16384", "IMPLICIT_WORKERS": "2",
                                                         "IMPLICIT_SYNTH_SCALE": "4",
                                                         "KGU_LLM_TIMEOUT": "900"}},
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b feat/core-pipeline https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
