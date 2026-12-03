"""Runner kernel "implicit": các benchmark đo THAY ĐỔI GIÁN TIẾP của KG sau cập nhật, Gemma 4 E4B qua llama-server
CUDA (như kaggle/judge/run_judge.py). Chạy qua kaggle/night/run_lane.py (runner "implicit") hoặc trực tiếp.

IMPLICIT_JOB = "cascade": ICEWS14-Event + YAGO-Event sinh lại từ luật CascadeKG (scripts/prep_cascade.py, dữ liệu thô
    tải từ GitHub ngay trong kernel), rồi scripts/run_eval.py --jsonl với các cấu hình: gold_explicit + none (sàn),
    + oracle (trần của khoanh vùng), + llm gate 0,5 (như NBA), + llm không cổng. Mỗi lượt LLM có giờ chót riêng.
IMPLICIT_JOB = "nba": hồi quy NBAtransactions test (dataset ngocnam2005/kgu-nba): IMPLICIT_NBA_CFGS (mặc định none,oracle,llm_gate),
    IMPLICIT_NBA_SCALE nhân giờ LLM. Mốc 09/2026: gate 0.5 F1 0,993 / add 0,840 / del 0,997, 1.428 lệnh gọi.
IMPLICIT_JOB = "elken": ELKEN (clone repo THU-KEG) → scripts/run_elken.py trên test rồi train.
IMPLICIT_JOB = "given": giao thức "KG cho trước" (toàn bộ thực thể/triple đã biết là KG nền, tập quan hệ ĐÓNG = quan hệ
    trong KG nền, không gộp nhãn): IMPLICIT_GIVEN_FILES = jsonl định dạng header base + chênh lệch trong data/cascade
    (tkgqa_test_global.jsonl, icews14_event_global.jsonl có trong repo; yago_event_global.jsonl 63 MB được sinh lại
    bằng prep_cascade.py --global nếu thiếu); IMPLICIT_GIVEN_SYM = KGU_SYMMETRIC_ADD; IMPLICIT_GIVEN_SCALE nhân giờ LLM;
    IMPLICIT_GIVEN_CFGS = tập con của none,oracle,llm_gate,llm_nogate. Mỗi lượt LLM ghi logs/<name>.llm.jsonl (KGU_LLM_LOG).
IMPLICIT_JOB = "synth": bộ tự sinh ChainUpdate (data/chainupdate/chainupdate.jsonl, 1.000 mẫu, thay đổi gián tiếp có nhãn độ sâu 1–3).
    IMPLICIT_SYNTH_CFGS = tập con của none,oracle,llm_gate,llm_nogate,naive; IMPLICIT_SYNTH_K = các giá trị K (--max-calls)
    cho llm_gate (mặc định 1,2,3); IMPLICIT_SYNTH_K_ORACLE cho oracle (mặc định 1,2,3); IMPLICIT_SYNTH_K_NOGATE cho
    llm_nogate (mặc định 1) và IMPLICIT_SYNTH_LIMIT_NOGATE = số mẫu đầu cho llm_nogate; IMPLICIT_SYNTH_SYM,
    IMPLICIT_SYNTH_SCALE, IMPLICIT_SYNTH_LIMIT. Cuối cùng chạy scripts/score_chainupdate.py → score_by_depth.{txt,json}.
Đầu ra: $KGU_OUT/<job>/... + summary.json; server.log. KGU_DEADLINE (epoch) = giờ chót chung.
"""
import json
import os
import shutil
import subprocess
import time
import urllib.request

JOB = os.environ.get("IMPLICIT_JOB", "cascade")
WORKERS = os.environ.get("IMPLICIT_WORKERS", "4")
CTX = int(os.environ.get("IMPLICIT_CTX", "8192"))          # số token ngữ cảnh của mỗi khe; tăng khi prompt dài (1-hop không giới hạn)
N_ICEWS, N_YAGO = os.environ.get("IMPLICIT_N_ICEWS", "300"), os.environ.get("IMPLICIT_N_YAGO", "400")
KGU_REPO, KGU_BRANCH = "https://github.com/HgNam123456/kltn.git", "feat/core-pipeline"
ELKEN_REPO = "https://github.com/THU-KEG/Event-Level-Knowledge-Editing.git"
GGUF_REPO, GGUF_FILE = "unsloth/gemma-4-E4B-it-qat-GGUF", "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"
MTP_FILE = "mtp-gemma-4-E4B-it.gguf"
WORK = "/kaggle/working"
ROOT = os.environ.get("KGU_OUT", f"{WORK}/out")
OUT = f"{ROOT}/{JOB}"
KLTN = f"{WORK}/kltn"
T0 = time.time()
DEADLINE = float(os.environ.get("KGU_DEADLINE") or T0 + 11 * 3600)
summary: dict = {"job": JOB, "runs": {}, "notes": []}


def sh(cmd: str, **kw) -> str:
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=True, text=True, capture_output=kw.pop("capture", False), **kw).stdout


def find_dir(marker: str) -> str | None:
    for dirpath, dirnames, filenames in os.walk("/kaggle/input"):
        if marker in dirnames or marker in filenames:
            return dirpath
    return None


def save() -> None:
    summary["elapsed_minutes"] = round((time.time() - T0) / 60, 1)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, ensure_ascii=False)


def timed(name: str, cmd: str, env: dict, max_h: float = 4.0, reserve_min: float = 15) -> bool:
    """Chạy một lượt với giờ chót = min(max_h, giờ chót chung − reserve). Hết giờ: giết, ghi lại, chạy tiếp lượt sau."""
    left = DEADLINE - time.time() - reserve_min * 60
    if left < 120:
        summary["runs"][name] = {"status": f"skipped: còn {left / 60:.0f} phút"}
        save()
        return False
    budget = min(max_h * 3600, left)
    print(f"### {name}: tối đa {budget / 60:.0f} phút\n$ {cmd}", flush=True)
    t0 = time.time()
    log = open(f"{OUT}/logs/{name}.log", "w")
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        rc = p.wait(timeout=budget)
        status = "ok" if rc == 0 else f"error rc={rc}"
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        status = "killed: hết giờ"
    log.close()
    summary["runs"][name] = {"status": status, "minutes": round((time.time() - t0) / 60, 1)}
    print(f"### {name}: {status} sau {summary['runs'][name]['minutes']} phút", flush=True)
    save()
    return status == "ok"


os.makedirs(f"{OUT}/logs", exist_ok=True)
summary["gpus"] = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", capture=True).strip().splitlines()
if not os.path.exists(KLTN):
    sh(f"git clone -q --depth 1 -b {KGU_BRANCH} {KGU_REPO} {KLTN}")
summary["kltn_commit"] = sh(f"git -C {KLTN} rev-parse HEAD", capture=True).strip()
sh("pip install -q huggingface_hub pydantic 'openai>=1' tqdm")

# 1. llama-server (binary cache) + model. Ảnh Kaggle 11/2026 (Python 3.13) không còn libcudart.so.12 mà binary
# cache (build 09/2026) cần → cài CUDA 12 runtime từ pip và trỏ LD_LIBRARY_PATH; nếu ldd vẫn báo thiếu thì build lại.
cached = find_dir("llama-server")                 # dataset cache của bất kỳ tài khoản nào; không có thì build trong kernel
bin_dir = f"{WORK}/llama-bin"
os.makedirs(bin_dir, exist_ok=True)
if cached:
    shutil.copytree(cached, bin_dir, dirs_exist_ok=True)
    sh(f"chmod +x {bin_dir}/llama-server")
sh("pip install -q nvidia-cuda-runtime-cu12 nvidia-cublas-cu12")
import glob  # noqa: E402

LD_DIRS = {os.path.dirname(f) for pat in ("/usr/local/lib/python3*/dist-packages/nvidia/**/*.so*",
                                           "/usr/lib/python3*/dist-packages/nvidia/**/*.so*",
                                           "/usr/local/lib/python3*/site-packages/nvidia/**/*.so*")
           for f in glob.glob(pat, recursive=True)} | {"/usr/local/nvidia/lib64", "/usr/local/cuda/lib64"}
LD = ":".join(sorted(LD_DIRS))
os.environ["LD_LIBRARY_PATH"] = LD + ":" + os.environ.get("LD_LIBRARY_PATH", "")
missing = subprocess.run(f"ldd {bin_dir}/llama-server | grep 'not found'", shell=True, capture_output=True,
                         text=True).stdout if cached else "không có dataset cache llama-server"
summary["ldd_missing_after_pip"] = missing.strip()
print("LD_LIBRARY_PATH:", LD, "| ldd thiếu:", missing or "(không)", flush=True)
if missing:
    summary["notes"].append("binary cache thiếu thư viện → build lại llama.cpp trong kernel")
    sh(f"rm -rf {WORK}/llama.cpp && git clone -q --depth 1 https://github.com/ggml-org/llama.cpp {WORK}/llama.cpp")
    libcuda = next((p for p in ("/usr/local/nvidia/lib64/libcuda.so", "/usr/local/cuda/compat/libcuda.so",
                                "/usr/local/cuda/lib64/stubs/libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so",
                                "/usr/lib/x86_64-linux-gnu/libcuda.so.1") if os.path.exists(p)), None)
    assert libcuda, "không tìm thấy libcuda.so"
    sh(f"cmake -S {WORK}/llama.cpp -B {WORK}/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=OFF "
       f"-DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release "
       f"-DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_LIBRARY_PATH={os.path.dirname(libcuda)} "
       f"-DCUDA_cuda_driver_LIBRARY={libcuda} 2>&1 | tail -5")
    sh(f"cmake --build {WORK}/llama.cpp/build --target llama-server -j $(nproc) 2>&1 | tail -3")
    shutil.copy(f"{WORK}/llama.cpp/build/bin/llama-server", f"{bin_dir}/llama-server")
    shutil.rmtree(f"{WORK}/llama.cpp")
    os.makedirs(f"{OUT}/llama-bin", exist_ok=True)
    shutil.copy(f"{bin_dir}/llama-server", f"{OUT}/llama-bin/llama-server")      # để cập nhật dataset cache
from huggingface_hub import hf_hub_download  # noqa: E402

model = hf_hub_download(GGUF_REPO, GGUF_FILE, local_dir=f"{WORK}/models")
draft = hf_hub_download(GGUF_REPO, MTP_FILE, local_dir=f"{WORK}/models")
COMMON = (f"CUDA_VISIBLE_DEVICES=0 {bin_dir}/llama-server -m {model} --alias local --host 127.0.0.1 --port 8080 -ngl 99 "
          f"--jinja --temp 0")
ATTEMPTS = [
    COMMON + f" --parallel {WORKERS} --cont-batching --kv-unified-per-slot {CTX} --reasoning off --flash-attn on"
             f" --spec-type draft-mtp --spec-draft-n-max 2 --model-draft {draft}",
    COMMON + f" --parallel {WORKERS} --cont-batching -c {CTX * int(WORKERS)} --flash-attn on",
]


def healthy() -> bool:
    try:
        return b"ok" in urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3).read()
    except Exception:
        return False


server = None
for cmd in ATTEMPTS:
    print(f"$ {cmd}", flush=True)
    server = subprocess.Popen(cmd, shell=True, stdout=open(f"{OUT}/server.log", "ab"), stderr=subprocess.STDOUT)
    for _ in range(180):
        if healthy() or server.poll() is not None:
            break
        time.sleep(2)
    if healthy():
        break
    server.kill()
if not healthy():
    print(open(f"{OUT}/server.log", "rb").read()[-3000:].decode("utf8", "replace"), flush=True)
    raise SystemExit("llama-server không khởi động được, xem server.log")
summary["server_cmd"] = cmd
save()

ENV = {**os.environ, "PYTHONPATH": KLTN, "PYTHONIOENCODING": "utf8", "PYTHONUTF8": "1",
       "KGU_LLM_BASE_URL": "http://127.0.0.1:8080/v1", "KGU_LLM_MODEL": "local", "KGU_LLM_API_KEY": "none",
       "KGU_LLM_EXTRA_BODY": "{}"}

# 2. việc
if JOB == "cascade":
    data = f"{OUT}/data"
    sh(f"cd {KLTN} && python scripts/prep_cascade.py --raw {WORK}/data/raw/cascade --out {data} "
       f"--n-icews {N_ICEWS} --n-yago {N_YAGO} 2>&1 | tee {OUT}/logs/prep.log")
    summary["prep_stats"] = json.load(open(f"{data}/prep_stats.json"))
    save()
    for ds in ("icews14_event", "yago_event"):
        for cfg, extra, max_h in (("none", "", 0.5), ("oracle", "", 0.5),
                                  ("llm_gate", "--judge llm --judge-batch 1 --judge-gate 0.5", 2.5),
                                  ("llm_nogate", "--judge llm --judge-batch 1", 2.5)):
            judge = "--judge " + cfg if cfg in ("none", "oracle") else extra
            name = f"{ds}_goldexp_{cfg}"
            timed(name, f"cd {KLTN} && python -u scripts/run_eval.py --jsonl {data}/{ds}.jsonl --extractor gold_explicit "
                        f"{judge} --workers {WORKERS} --out {OUT}/{name}.jsonl", ENV, max_h=max_h)
elif JOB == "tkgqa":
    # dữ liệu đã dựng sẵn trong repo (scripts/prep_tkgqa.py); IMPLICIT_TKGQA_FILES = danh sách jsonl trong data/cascade
    files = os.environ.get("IMPLICIT_TKGQA_FILES", "tkgqa_test.jsonl").split(",")
    syms = os.environ.get("IMPLICIT_TKGQA_SYMS", "1,0").split(",")       # "1" = vế sinh hai chiều, "0" = một chiều
    scale = float(os.environ.get("IMPLICIT_TKGQA_SCALE", "1"))          # nhân ngân sách giờ của lượt LLM (tập lớn)
    for fn in files:
        ds = fn.replace(".jsonl", "")
        for sym in syms:
            for cfg, judge, max_h in (("none", "--judge none", 0.5), ("oracle", "--judge oracle", 0.5),
                                      ("llm_gate", "--judge llm --judge-batch 1 --judge-gate 0.5", 2.0 * scale),
                                      ("llm_nogate", "--judge llm --judge-batch 1", 2.5 * scale)):
                if sym == "0" and cfg == "llm_gate":
                    continue                                   # vế sinh một chiều phủ 10%: chỉ chạy nogate để đối chứng
                name = f"{ds}_sym{sym}_goldexp_{cfg}"
                timed(name, f"cd {KLTN} && python -u scripts/run_eval.py --jsonl {KLTN}/data/cascade/{fn} "
                            f"--extractor gold_explicit {judge} --workers {WORKERS} --out {OUT}/{name}.jsonl",
                      {**ENV, "KGU_SYMMETRIC_ADD": sym}, max_h=max_h)
elif JOB == "given":
    files = os.environ.get("IMPLICIT_GIVEN_FILES", "tkgqa_test_global.jsonl").split(",")
    sym = os.environ.get("IMPLICIT_GIVEN_SYM", "0")
    scale = float(os.environ.get("IMPLICIT_GIVEN_SCALE", "1"))
    data = f"{KLTN}/data/cascade"
    missing_files = [fn for fn in files if not os.path.exists(f"{data}/{fn}")]
    if missing_files:
        # *_aug.jsonl: KG nền đã bổ sung các fact suy ra theo luật (prep_cascade.py --global --augment); chỉ sinh bộ còn thiếu
        aug = any(fn.endswith("_aug.jsonl") for fn in missing_files)
        kinds = {"icews" if fn.startswith("icews") else "yago" for fn in missing_files}
        only = f" --only {kinds.pop()}" if len(kinds) == 1 else ""
        sh(f"cd {KLTN} && python scripts/prep_cascade.py --global{' --augment' if aug else ''}{only} "
           f"--raw {WORK}/data/raw/cascade --out {data} 2>&1 | tee {OUT}/logs/prep.log")
        stats_file = f"{data}/prep_stats_{'aug' if aug else 'global'}.json"
        if os.path.exists(stats_file):
            summary["prep_stats"] = json.load(open(stats_file))
        save()
    cfgs = os.environ.get("IMPLICIT_GIVEN_CFGS", "none,oracle,llm_gate,llm_nogate").split(",")
    naive_max = os.environ.get("IMPLICIT_NAIVE_MAX", "80")      # số triple 1-hop tối đa trong prompt của hệ so sánh
    for fn in files:
        ds = fn.replace(".jsonl", "")
        for cfg, judge, max_h in (("none", "--judge none", 1.0), ("oracle", "--judge oracle", 2.0),   # YAGO bổ sung: trần ~50 phút
                                  ("llm_gate", "--judge llm --judge-batch 1 --judge-gate 0.5", 2.5 * scale),
                                  ("naive", f"--judge naive --naive-max-triples {naive_max}", 1.5 * scale),  # hệ so sánh: LLM + lân cận 1-hop
                                  ("llm_nogate", "--judge llm --judge-batch 1", 2.5 * scale)):
            if cfg not in cfgs:
                continue
            name = f"{ds}_sym{sym}_goldexp_{cfg}"
            timed(name, f"cd {KLTN} && python -u scripts/run_eval.py --jsonl {data}/{fn} --extractor gold_explicit "
                        f"{judge} --workers {WORKERS} --out {OUT}/{name}.jsonl",
                  {**ENV, "KGU_SYMMETRIC_ADD": sym, "KGU_LLM_LOG": f"{OUT}/logs/{name}.llm.jsonl",
                   **({"KGU_LLM_MAX_TOKENS": "2048"} if cfg == "naive" else {})}, max_h=max_h)   # prompt dài: chừa chỗ trong khe 8192
elif JOB == "nba":
    # hồi quy trên benchmark neo NBAtransactions (test 438 bài) sau khi đổi prompt bộ phán; dữ liệu từ dataset kgu-nba
    nba = find_dir("NBAtransactions_test.json")
    assert nba, "không thấy dataset kgu-nba trong /kaggle/input"
    cfgs = os.environ.get("IMPLICIT_NBA_CFGS", "none,oracle,llm_gate").split(",")
    scale = float(os.environ.get("IMPLICIT_NBA_SCALE", "1"))
    pipe = "--judge llm --judge-batch 1 --judge-gate 0.5 --judge-gate-sides add"   # pipeline hiện tại: vế cắt không lọc
    for cfg, judge, max_h in (("none", "--judge none", 0.5), ("oracle", "--judge oracle", 0.5),
                              ("llm_gate", "--judge llm --judge-batch 1 --judge-gate 0.5", 3.0 * scale),
                              ("llm_nogate", "--judge llm --judge-batch 1", 3.0 * scale),
                              ("pipe", pipe, 3.0 * scale),                         # thay đổi trực tiếp lấy từ nhãn
                              # thay đổi trực tiếp do LLM trích từ tin; thực thể tìm trong tin theo tập thực thể cho trước
                              ("e2e_train", f"--extractor llm --entities train {pipe}", 3.0 * scale),
                              ("e2e_vocab", f"--extractor llm --entities vocab {pipe}", 3.0 * scale),
                              # như trên, thêm: quan hệ KG lưu hai chiều thì thay đổi trực tiếp được ghi cả chiều ngược
                              ("e2e2_train", f"--extractor llm --extract-two-way --entities train {pipe}", 3.0 * scale),
                              ("e2e2_vocab", f"--extractor llm --extract-two-way --entities vocab {pipe}", 3.0 * scale)):
        if cfg not in cfgs:
            continue
        name = f"nba_test_{cfg}" if cfg.startswith("e2e") else f"nba_test_goldexp_{cfg}"
        extractor = "" if "--extractor" in judge else "--extractor gold_explicit "
        if os.environ.get("IMPLICIT_NBA_ONLY"):                  # chỉ chạy lại các tin có idx nêu ra (ví dụ các tin lỗi)
            extractor += f"--only-idx {os.environ['IMPLICIT_NBA_ONLY']} "
        timed(name, f"cd {KLTN} && python -u scripts/run_eval.py --data-dir {nba} --split test {extractor}"
                    f"{judge} --workers {WORKERS} --out {OUT}/{name}.jsonl",
              {**ENV, "KGU_LLM_LOG": f"{OUT}/logs/{name}.llm.jsonl"}, max_h=max_h)
elif JOB == "synth":
    # ChainUpdate (data/chainupdate/chainupdate.jsonl, sinh bởi scripts/gen_chainupdate.py): KG nền hư cấu ba miền, thay đổi gián tiếp có
    # nhãn độ sâu 1–3. Mỗi cấu hình có khoanh vùng chạy với từng K (--max-calls, số lần gọi tối đa của khoanh vùng đệ quy).
    data = f"{KLTN}/data/chainupdate/chainupdate.jsonl"
    cfgs = os.environ.get("IMPLICIT_SYNTH_CFGS", "none,oracle,llm_gate,llm_nogate,naive").split(",")
    ks = [int(k) for k in os.environ.get("IMPLICIT_SYNTH_K", "1,2,3").split(",")]
    ks_oracle = [int(k) for k in os.environ.get("IMPLICIT_SYNTH_K_ORACLE", "1,2,3").split(",")]   # trần: không tốn GPU
    ks_nogate = [int(k) for k in os.environ.get("IMPLICIT_SYNTH_K_NOGATE", "1").split(",")]   # không lọc: số lô tăng mạnh theo K
    limit_nogate = os.environ.get("IMPLICIT_SYNTH_LIMIT_NOGATE", "")                           # không lọc chỉ chạy N mẫu đầu
    sym = os.environ.get("IMPLICIT_SYNTH_SYM", "0")
    scale = float(os.environ.get("IMPLICIT_SYNTH_SCALE", "1"))
    limit = os.environ.get("IMPLICIT_SYNTH_LIMIT", "")
    seed = os.environ.get("IMPLICIT_SYNTH_SEED_CALL1", "")     # tệp (trong repo) chứa kết quả lần gọi 1 đã có
    offset = os.environ.get("IMPLICIT_SYNTH_OFFSET", "")                                        # bỏ N mẫu đầu: chia bộ cho nhiều kernel
    naive_max = os.environ.get("IMPLICIT_NAIVE_MAX", "80")
    for cfg, judge, max_h, cfg_ks in (("none", "--judge none", 0.3, [1]), ("oracle", "--judge oracle", 0.5, ks_oracle),
                                      ("llm_gate", "--judge llm --judge-batch 1 --judge-gate 0.5", 3.0 * scale, ks),
                                      # bước lọc chỉ ở vế sinh: nhóm của vế cắt mà bước lọc vẫn giữ nguyên nay cũng tới LLM
                                      ("llm_gate_add", "--judge llm --judge-batch 1 --judge-gate 0.5 --judge-gate-sides add",
                                       3.0 * scale, ks),
                                      # CHỈ các nhóm của vế cắt mà bước lọc giữ nguyên (K = 1): ghép với lượt llm_gate K = 1 đã có
                                      ("llm_cut_rejected", "--judge llm --judge-batch 1 --judge-gate 0.5 "
                                       "--judge-gate-sides cut_rejected", 3.0 * scale, [1]),
                                      ("llm_nogate", "--judge llm --judge-batch 1", 3.0 * scale, ks_nogate),
                                      ("naive", f"--judge naive --naive-max-triples {naive_max}", 1.5 * scale, [1])):
        if cfg not in cfgs:
            continue
        n_limit = (limit_nogate or limit) if cfg == "llm_nogate" else limit
        for k in cfg_ks:
            name = f"synth_sym{sym}_goldexp_{cfg}_k{k}"
            timed(name, f"cd {KLTN} && python -u scripts/run_eval.py --jsonl {data} --extractor gold_explicit {judge} "
                        f"--max-calls {k} --workers {WORKERS}{' --limit ' + n_limit if n_limit else ''}"
                        f"{' --offset ' + offset if offset else ''}"
                        f"{' --seed-call1 ' + KLTN + '/' + seed if seed and cfg.startswith('llm') else ''}"
                        f" --out {OUT}/{name}.jsonl",
                  {**ENV, "KGU_SYMMETRIC_ADD": sym, "KGU_LLM_LOG": f"{OUT}/logs/{name}.llm.jsonl",
                   **({"KGU_LLM_MAX_TOKENS": os.environ.get("IMPLICIT_NAIVE_MAX_TOKENS", "2048")}
                      if cfg == "naive" else {})}, max_h=max_h)
    # bảng theo độ sâu và theo họ sự kiện cho mọi lượt đã chạy (lỗi ở bước này không làm hỏng kết quả đã ghi)
    subprocess.run(f"cd {KLTN} && python scripts/score_chainupdate.py --data {data} {OUT}/synth_*.jsonl --by family "
                   f"--json {OUT}/score_by_depth.json > {OUT}/score_by_depth.txt 2>&1", shell=True, env=ENV)
elif JOB == "norule":
    # ChainUpdate, bỏ bước lọc theo cấu trúc ở vế cắt, trọn chuỗi trong một kernel trên các tin [NORULE_OFFSET, NORULE_LIMIT):
    #  (1) K = 1: CHỈ gửi LLM các nhóm của vế cắt mà bước lọc giữ nguyên (cut_rejected);
    #  (2) ghép với lượt llm_gate K = 1 đã có trong repo → O_1 của cấu hình không lọc ở vế cắt (seed_call1.jsonl);
    #  (3) chạy tiếp các lần gọi 2..K từ O_1 đó (--seed-call1), bước lọc chỉ còn ở vế sinh. Kết quả của K = 2 lấy từ
    #      chính lượt này bằng score_chainupdate.py --max-round 2, vì lần gọi 2 không phụ thuộc lần gọi 3.
    data = f"{KLTN}/data/chainupdate/chainupdate.jsonl"
    base = f"{KLTN}/results/kaggle/implicit/chainupdate_a/out/synth/synth/synth_sym0_goldexp_llm_gate_k1.jsonl"
    k = os.environ.get("NORULE_K", "3")
    lim, off = os.environ.get("NORULE_LIMIT", ""), os.environ.get("NORULE_OFFSET", "")
    rng = (f" --limit {lim}" if lim else "") + (f" --offset {off}" if off else "")
    common = (f"cd {KLTN} && python -u scripts/run_eval.py --jsonl {data} --extractor gold_explicit --judge llm "
              f"--judge-batch 1 --judge-gate 0.5 --workers {WORKERS}{rng}")
    env1 = {**ENV, "KGU_SYMMETRIC_ADD": "0"}
    timed("norule_k1_cut_rejected", f"{common} --judge-gate-sides cut_rejected --max-calls 1 "
                                    f"--out {OUT}/norule_k1_cut_rejected.jsonl",
          {**env1, "KGU_LLM_LOG": f"{OUT}/logs/norule_k1_cut_rejected.llm.jsonl"}, max_h=float(os.environ.get("NORULE_H1", "3")))
    subprocess.run(f"cd {KLTN} && python scripts/score_chainupdate.py --data {data} {base} "
                   f"--plus {OUT}/norule_k1_cut_rejected.jsonl --write-seed {OUT}/seed_call1.jsonl "
                   f"> {OUT}/score_k1_merged.txt 2>&1", shell=True, env=ENV)
    if int(k) > 1 and os.path.exists(f"{OUT}/seed_call1.jsonl"):
        timed(f"norule_k{k}_seeded", f"{common} --judge-gate-sides add --max-calls {k} --seed-call1 {OUT}/seed_call1.jsonl "
                                     f"--out {OUT}/norule_k{k}_seeded.jsonl",
              {**env1, "KGU_LLM_LOG": f"{OUT}/logs/norule_k{k}_seeded.llm.jsonl"}, max_h=float(os.environ.get("NORULE_H2", "9")))
elif JOB == "tri":
    # ChainUpdate với khoanh vùng vế cắt theo tam giác (thực thể trung gian kề cả hai đầu của cạnh vừa bị vô hiệu hóa),
    # mọi nhóm của vế cắt tới LLM, prompt vế cắt không kèm tỉ lệ đếm trên KG (Chương 3, bước 5). Không dùng kết quả cũ:
    # một lượt K = TRI_K chạy từ đầu trên các tin [TRI_OFFSET, TRI_LIMIT). Kết quả của K = 1 và K = 2 lấy từ chính lượt
    # này bằng score_chainupdate.py --max-round, vì lần gọi k không phụ thuộc các lần gọi sau nó.
    data = f"{KLTN}/data/chainupdate/chainupdate.jsonl"
    k = os.environ.get("TRI_K", "3")
    lim, off = os.environ.get("TRI_LIMIT", ""), os.environ.get("TRI_OFFSET", "")
    rng = (f" --limit {lim}" if lim else "") + (f" --offset {off}" if off else "")
    common = (f"cd {KLTN} && python -u scripts/run_eval.py --jsonl {data} --extractor gold_explicit "
              f"--max-calls {k} --workers {WORKERS}{rng}")
    env1 = {**ENV, "KGU_SYMMETRIC_ADD": "0"}
    timed(f"tri_oracle_k{k}", f"{common} --judge oracle --out {OUT}/tri_oracle_k{k}.jsonl", env1, max_h=0.5)
    timed(f"tri_llm_k{k}", f"{common} --judge llm --judge-batch 1 --judge-gate 0.5 --judge-gate-sides add "
                           f"--out {OUT}/tri_llm_k{k}.jsonl",
          {**env1, "KGU_LLM_LOG": f"{OUT}/logs/tri_llm_k{k}.llm.jsonl"}, max_h=float(os.environ.get("TRI_H", "10.5")))
elif JOB == "elken":
    elken = f"{WORK}/elken"
    sh(f"git clone -q --depth 1 {ELKEN_REPO} {elken}")
    prompt = os.environ.get("IMPLICIT_PROMPT", "v1")
    for split, max_h in (("test", 3.0), ("train", 3.0)):
        name = f"elken_{split}" + ("" if prompt == "v1" else f"_{prompt}")
        timed(name, f"cd {KLTN} && python -u scripts/run_elken.py --elken {elken} --split {split} --workers {WORKERS} "
                    f"--prompt {prompt} --out {OUT}/{name}.jsonl", ENV, max_h=max_h)
else:
    raise SystemExit(f"IMPLICIT_JOB lạ: {JOB}")

# 3. gom summary của từng lượt
for f in sorted(os.listdir(OUT)):
    if f.endswith(".summary.json"):
        s = json.load(open(f"{OUT}/{f}"))
        summary["runs"].setdefault(f.replace(".summary.json", ""), {})["summary"] = {
            k: v for k, v in s.items() if k != "by_event_type"}
save()
server.kill()
shutil.rmtree(f"{WORK}/models", ignore_errors=True)      # không đưa 4 GB model vào output
print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
print("DONE", flush=True)
