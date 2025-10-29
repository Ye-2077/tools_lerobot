# scripts/real_lengths.py
from pathlib import Path
import glob, re, jsonlines
import pyarrow.parquet as pq
import numpy as np
from datasets import load_dataset
import sys

if len(sys.argv) > 1:
    name = sys.argv[1] # chips_clean_238_fix_mask_10hz_del
    print(f"Checking dataset: {name}")
else:
    print("Usage: python check_data.py <dataset_name>") 
ROOT = Path(f"/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/{name}")

# 1) 逐个 parquet 读取真实行数（真实 length）
real_len = {}
files = sorted(glob.glob(str(ROOT / "data" / "chunk-*" / "episode_*.parquet")))
for fp in files:
    m = re.search(r"episode_(\d+)\.parquet$", fp)
    if not m:
        continue
    ep = int(m.group(1))
    pf = pq.ParquetFile(fp)
    n = pf.metadata.num_rows           # 快：不读数据
    real_len[ep] = n

# 2) 从 meta 读取 length（优先 stats.timestamp.count，再退回 episodes.jsonl.length）
meta_len = {}
try:
    with jsonlines.open(ROOT / "meta" / "episodes_stats.jsonl") as r:
        for rec in r:
            ep = int(rec["episode_index"])
            st = rec.get("stats", {})
            cnt = None
            if "timestamp" in st and "count" in st["timestamp"]:
                cnt = int(st["timestamp"]["count"][0])
            elif "frame_index" in st and "count" in st["frame_index"]:
                cnt = int(st["frame_index"]["count"][0])
            if cnt is not None:
                print("Using episodes_stats.jsonl")
                meta_len[ep] = cnt
except FileNotFoundError:
    pass

try:
    with jsonlines.open(ROOT / "meta" / "episodes.jsonl") as r:
        for rec in r:
            ep = int(rec["episode_index"])
            if ep not in meta_len and "length" in rec:
                print("Using episodes.jsonl")
                meta_len[ep] = int(rec["length"])
except FileNotFoundError:
    pass

# 3) 打印前若干真实 length
print("first 20 real lengths:")
for ep in sorted(real_len)[:20]:
    print(f"  ep={ep:4d}  real_len={real_len[ep]}  meta_len={meta_len.get(ep)}")

print("short episodes (<30):")
for ep in sorted(real_len)[:]:
    if real_len[ep] < 50:
        print(f"  ep={ep:4d}  real_len={real_len[ep]}  meta_len={meta_len.get(ep)}")

# 4) 列出不一致的 episode
diff = []
for ep, rlen in sorted(real_len.items()):
    mlen = meta_len.get(ep)
    if mlen is None or mlen != rlen:
        diff.append((ep, mlen, rlen))
        print(f"[DIFF] ep={ep:4d}  meta={mlen}  real={rlen}")

print(f"\nDIFF episodes: {len(diff)} / total: {len(real_len)}")

# 5) 计算真实累计边界（按 ep 递增顺序；若你想按 HF 串接顺序，请改成用 datasets 读再统计）
to_real = np.cumsum([real_len[e] for e in sorted(real_len)])
print("to_real[:10] =", to_real[:10])



ds = load_dataset("parquet", data_files={"train": files}, split="train", keep_in_memory=False)

ts  = np.asarray(ds["timestamp"], dtype=np.float64)
epi = np.asarray(ds["episode_index"])  # 可能是 float，没关系
diffs = np.diff(ts)

# “应该忽略”的索引 = 每个 episode 的最后一对差分位置
changes = np.flatnonzero(np.diff(epi) != 0)
to_from_epi = np.r_[changes + 1, len(epi)]
ignore_idx = to_from_epi[:-1] - 1

neg = np.flatnonzero(diffs < -1e-9)
print("neg pairs (first 20):", neg[:20])
print("are they all boundaries? ",
      set(neg[:10]).issubset(set(ignore_idx)))