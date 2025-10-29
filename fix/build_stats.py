# build_state.py - robust episodes_stats.jsonl builder
from pathlib import Path
import re, json, jsonlines
import numpy as np
import pyarrow.parquet as pq
import glob
import sys

# 数据集根目录（改成你的实际根）
file_name = "doll_box_can_2025_10_18_clean_mask_10hz"
ROOT = Path(f"/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/{file_name}")
EP_FILE = ROOT / "meta" / "episodes.jsonl"
OUT = ROOT / "meta" / "episodes_stats.jsonl"

def _stats(arr):
    a = np.asarray(arr, np.float32)
    if a.ndim == 1:
        a = a[:, None]
    return {
        "min":  np.nanmin(a, axis=0).tolist(),
        "max":  np.nanmax(a, axis=0).tolist(),
        "mean": np.nanmean(a, axis=0).tolist(),
        "std":  np.nanstd(a, axis=0).tolist(),
        "count":[a.shape[0]],
    }

def _find_all_parquet_strings(obj):
    """递归从任意嵌套结构里捞出所有 .parquet 字符串"""
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_find_all_parquet_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_find_all_parquet_strings(v))
    elif isinstance(obj, str) and v_is_parquet(obj):
        out.append(obj)
    return out

def v_is_parquet(s: str) -> bool:
    return s.endswith(".parquet")

def _normalize_path(pstr: str) -> Path:
    """把绝对/相对路径统一成相对 ROOT 的现有文件"""
    p = Path(pstr)
    # 去掉 "./"
    p = Path(str(p).lstrip("./"))
    # 若是绝对路径且存在，直接用它；否则认为是相对 ROOT
    cand = p if p.is_absolute() else (ROOT / p)
    if cand.is_file():
        return cand
    # 常见清洗：重复 data/ 前缀
    cand2 = ROOT / str(p).replace("data/data/", "data/")
    if cand2.is_file():
        return cand2
    return None

def _find_by_episode_index(ep_idx: int) -> Path | None:
    """按 episode_index 在磁盘扫描匹配 episode_*.parquet"""
    pat = str(ROOT / "data" / "chunk-*" / "episode_*.parquet")
    for fp in glob.iglob(pat):
        bn = Path(fp).name
        m = re.search(r"episode_(\d+)\.parquet$", bn)
        if not m:
            continue
        if int(m.group(1)) == int(ep_idx):
            return Path(fp)
    return None

def build_stats():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "meta").mkdir(parents=True, exist_ok=True)

    if not EP_FILE.exists():
        print(f"[ERR] {EP_FILE} 不存在。请先修复/生成 episodes.jsonl。", file=sys.stderr)
        sys.exit(1)

    skipped, ok = 0, 0
    with jsonlines.open(EP_FILE, "r") as r, open(OUT, "w") as w:
        for rec in r:
            # 1) 直接取 path
            p = rec.get("path")

            # 2) 若没有 path，递归找任意 .parquet
            if not p:
                cands = _find_all_parquet_strings(rec)
                # 更偏好包含 'episode_' 的
                cands = sorted(cands, key=lambda s: "episode_" not in s)
                for c in cands:
                    pc = _normalize_path(c)
                    if pc:
                        p = str(pc); break

            # 3) 还不行，按 episode_index 在磁盘扫
            if not p:
                ep = rec.get("episode_index")
                if ep is not None:
                    pc = _find_by_episode_index(ep)
                    if pc:
                        p = str(pc)

            if not p:
                skipped += 1
                print(f"[WARN] 跳过一条记录：既无 path 也无法匹配 episode_*.parquet。rec keys={list(rec.keys())[:6]} ...")
                continue

            pq_path = Path(p) if Path(p).is_absolute() else (ROOT / p)
            if not pq_path.is_file():
                skipped += 1
                print(f"[WARN] 跳过：文件不存在 -> {pq_path}")
                continue

            pf = pq.ParquetFile(pq_path)
            cols = [c.name for c in pf.schema_arrow]
            want = [c for c in ("observation.state","action","frame_index","timestamp","task_index") if c in cols]
            tbl = pf.read(columns=want).to_pandas()


            stats = {}
            if "observation.state" in tbl and len(tbl["observation.state"]) > 0:
                stats["observation.state"] = _stats(np.stack(tbl["observation.state"].to_numpy()))
            if "action" in tbl and len(tbl["action"]) > 0:
                stats["action"] = _stats(np.stack(tbl["action"].to_numpy()))
            if "frame_index" in tbl:
                stats["frame_index"] = _stats(tbl["frame_index"].to_numpy())
            if "timestamp" in tbl:
                stats["timestamp"] = _stats(tbl["timestamp"].to_numpy())
            if "task_index" in tbl:
                stats["task_index"] = _stats(tbl["task_index"].to_numpy())

            out = {
                "episode_index": rec.get("episode_index"),
                "stats": stats
            }
            w.write(json.dumps(out, ensure_ascii=False) + "\n")
            ok += 1

    print(f"[DONE] wrote {OUT}  | ok={ok}, skipped={skipped}")

if __name__ == "__main__":
    build_stats()
