# scripts/fix_episodes_lengths.py
from pathlib import Path
import glob, re, jsonlines
import pyarrow.parquet as pq

# 改成你的数据集根
ROOT = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/doll_box_can_2025_10_18_clean_mask_10hz")
EP = ROOT / "meta" / "episodes.jsonl"

def find_parquet_by_episode(ep_idx: int) -> Path | None:
    pat = str(ROOT / "data" / "chunk-*" / f"episode_{ep_idx:06d}.parquet")
    c = sorted(glob.glob(pat))
    if len(c) == 1: return Path(c[0])
    if len(c) > 1:  raise RuntimeError(f"episode {ep_idx} 匹配到多个 parquet:\n" + "\n".join(c))
    return None

def norm_rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()

# 先备份
EP.rename(EP.with_suffix(".jsonl.bak"))

updated, missing = 0, 0
recs_out = []
with jsonlines.open(EP.with_suffix(".jsonl.bak"), "r") as r:
    for rec in r:
        ep = int(rec["episode_index"])
        rel = rec.get("path")
        p = None
        if rel:
            p = (ROOT / rel).resolve()
            if not p.is_file():
                p = Path(rel) if Path(rel).is_absolute() else None
        if p is None or not p.is_file():
            p = find_parquet_by_episode(ep)
        if p is None or not p.is_file():
            missing += 1
            print(f"[MISS] episode {ep}: 找不到 parquet(path={rel})")
            recs_out.append(rec)
            continue

        # 真实长度 = parquet 行数（不读数据，快）
        n = pq.ParquetFile(p).metadata.num_rows
        old = rec.get("length")
        if old != n:
            rec["length"] = int(n)
            updated += 1
            print(f"[FIX] ep={ep:4d} length {old} -> {n}")

        # 规范 path（写相对路径，后续脚本通用）
        rec["path"] = norm_rel(p)
        recs_out.append(rec)

with jsonlines.open(EP, "w") as w:
    for rec in recs_out:
        w.write(rec)

print(f"\n[DONE] updated={updated}, missing={missing}, total={len(recs_out)}")
print(f"备份已保存到: {EP.with_suffix('.jsonl.bak')}")
