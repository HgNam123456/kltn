"""Kernel kgu-symrev-s8b: ChainUpdate, vế sinh hai chiều, job symrev_seeded, tin [875, 1000). Sinh bởi kaggle/implicit/symrev/symrev.py."""
import json
import re
import os
import subprocess

BRANCH = "chainupdate-sym"
os.environ["KGU_BRANCH"] = BRANCH
os.environ["LANE_STAGES"] = json.dumps([{"name": "kgu-symrev-s8b", "runner": "implicit", "env": {"IMPLICIT_JOB": "symrev_seeded", "SYMREV_OFFSET": "875", "SYMREV_LIMIT": "1000", "SYMREV_SEED": "kaggle/implicit/symrev/seed_sym_call1.jsonl", "SYMREV_K": "3"}}])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b {BRANCH} https://github.com/HgNam123456/kltn.git {SRC}", shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
