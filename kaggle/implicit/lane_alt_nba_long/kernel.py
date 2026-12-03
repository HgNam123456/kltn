"""Kernel kgu-nba-long (làn GPU): NBAtransactions test, chạy lại 21 tin trao đổi cầu thủ mà lượt trước lỗi vì prompt của
bước trích vượt 8192 token. Bước trích nay chia danh sách cạnh thành nhiều lệnh gọi rồi gộp kết quả. Hai cấu hình như lượt
trước: e2e_train (thực thể của tập train cộng KG-trước) và e2e_vocab (thực thể của cả bộ dữ liệu). Kết quả ghép vào
results/kaggle/implicit/chainupdate_tri_b2/out/nba_e2e.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=nba)."""
import json
import os
import subprocess

os.environ["LANE_STAGES"] = json.dumps([
    {
        "name": "nba_long",
        "runner": "implicit",
        "env": {
            "IMPLICIT_JOB": "nba",
            "IMPLICIT_NBA_CFGS": "e2e_train,e2e_vocab",
            "IMPLICIT_NBA_SCALE": "1",
            "IMPLICIT_NBA_ONLY": "15,42,51,62,85,91,111,160,205,207,224,225,231,235,236,243,251,302,356,385,411"
        }
    }
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b feat/core-pipeline https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
