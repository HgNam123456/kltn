"""Kernel kgu-tri-b2 (làn GPU): ChainUpdate, tin 750 tới 999. Khoanh vùng vế cắt theo tam giác (thực thể trung gian
kề cả hai đầu của cạnh vừa bị vô hiệu hóa), mọi nhóm của vế cắt tới LLM, prompt vế cắt không kèm tỉ lệ đếm trên KG.
Một lượt K = 3 chạy từ đầu; kết quả của K = 1 và K = 2 lấy bằng scripts/score_chainupdate.py --max-round.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=tri)."""
import json
import os
import subprocess

os.environ["LANE_STAGES"] = json.dumps([
    {
        "name": "tri",
        "runner": "implicit",
        "env": {
            "IMPLICIT_JOB": "tri",
            "TRI_K": "3",
            "TRI_LIMIT": "1000",
            "TRI_OFFSET": "750"
        }
    }
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b feat/core-pipeline https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
