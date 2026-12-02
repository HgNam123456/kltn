"""Kernel kgu-norule-rest-a (làn GPU): ChainUpdate, bỏ bước lọc theo cấu trúc ở vế cắt, chạy bù các tin 521 tới 759 (các tin 0 tới 520 đã có ở chainupdate_k3a, chainupdate_k3b và chainupdate_tail; các tin 760 tới 999 ở kernel kgu-norule-rest-b).
Một kernel làm trọn chuỗi: K = 1 chỉ các nhóm vế cắt bị bước lọc giữ nguyên, ghép với lượt llm_gate K = 1 đã có để được kết quả lần gọi 1, rồi chạy tiếp lần gọi 2 và 3 từ đó. Kết quả của K = 2 lấy từ chính lượt này bằng scripts/score_chainupdate.py --max-round 2.
Điều phối: kaggle/night/run_lane.py (runner "implicit" → kaggle/implicit/run_implicit.py, IMPLICIT_JOB=norule)."""
import json
import os
import subprocess

os.environ["LANE_STAGES"] = json.dumps([
    {
        "name": "norule",
        "runner": "implicit",
        "env": {
            "IMPLICIT_JOB": "norule",
            "NORULE_LIMIT": "760",
            "NORULE_OFFSET": "521"
        }
    }
])
SRC = "/tmp/kltn_lane"
subprocess.run(f"git clone -q --depth 1 -b feat/core-pipeline https://github.com/HgNam123456/kltn.git {SRC}",
               shell=True, check=True)
exec(open(f"{SRC}/kaggle/night/run_lane.py", encoding="utf-8").read())
