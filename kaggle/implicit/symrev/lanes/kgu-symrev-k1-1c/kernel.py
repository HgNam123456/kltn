"""Kernel kgu-symrev-k1-1c: ChainUpdate, vế sinh hai chiều, job symrev_k1, tin [0, 250). Sinh bởi kaggle/implicit/symrev/symrev.py."""
import json
import re
import os
import subprocess

BRANCH = "chainupdate-sym"
os.environ["KGU_BRANCH"] = BRANCH
os.environ["LANE_STAGES"] = json.dumps([{"name": "kgu-symrev-k1-1c", "runner": "implicit", "env": {"IMPLICIT_JOB": "symrev_k1", "SYMREV_OFFSET": "0", "SYMREV_LIMIT": "250"}}])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b {BRANCH} https://github.com/HgNam123456/kltn.git {SRC}", shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
