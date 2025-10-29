#!/usr/bin/env python3
from pathlib import Path
import json, shutil
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import tqdm

# ====== 配置 ======
SRC = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/aloha_multi_obj_single_plate_10hz")
DST = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/aloha_multi_obj_single_plate_10hz_fix_ts")  # 想就地覆盖可设为 SRC
DRYRUN = False  # 先跑一遍 DRYRUN=True 看看统计；确认后设为 False 执行写入

# ====== 读取 fps from info.json ======
info_path = SRC / "meta" / "info.json"
with open(info_path, "r") as f:
    info = json.load(f)
fps = float(info.get("fps", 30.0))  # 默认为 30
print(f"[INFO] fps={fps}")

# ====== 拷贝结构（如果输出到新目录）======
if DST != SRC and not DRYRUN:
    if DST.exists():
        print(f"[WARN] removing existing DST: {DST}")
        shutil.rmtree(DST)
    # 拷贝 meta、videos 目录的结构与文件（不修改视频）
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("data"))  # 先复制除 data 外的全部
    (DST / "data").mkdir(parents=True, exist_ok=True)

# ====== 遍历所有 parquet，重算 timestamp ======
src_data_dir = SRC / "data"
dst_data_dir = (DST / "data") if DST != SRC else src_data_dir

all_parquets = sorted(src_data_dir.glob("chunk-*/*.parquet"))
print(f"[INFO] found parquet files: {len(all_parquets)}")

changed, skipped = 0, 0
for pq_src in tqdm.tqdm(all_parquets):
    pf = pq.ParquetFile(pq_src)
    cols = [c.name for c in pf.schema_arrow]
    if "frame_index" not in cols or "timestamp" not in cols:
        print(f"[SKIP] {pq_src} missing columns -> has {cols}")
        skipped += 1
        continue

    tbl = pf.read()  # 整表读入
    fi = tbl.column("frame_index").to_numpy().astype(np.int64)
    # 有些数据 fi 已经从 0 连续；也可能从非 0 起步。稳妥起见用 fi 与其最小值对齐零点：
    new_ts = (fi - fi.min()) / fps
    new_ts_arr = pa.array(new_ts.astype(np.float32))

    # 用新列替换旧 timestamp 列
    new_cols = []
    for name in tbl.column_names:
        if name == "timestamp":
            new_cols.append(new_ts_arr)
        else:
            new_cols.append(tbl.column(name))
    new_tbl = pa.table(new_cols, names=tbl.column_names)

    if DRYRUN:
        # 做一些 sanity check
        n = len(fi)
        nf_guess = int(np.max(np.floor(new_ts * fps + 1e-6)) + 1) if n else 0
        print(f"[DRY] {pq_src.name}: rows={n} max_ts={new_ts.max() if n else 0:.6f} nf_from_ts={nf_guess}")
        continue

    # 写回
    pq_dst = (dst_data_dir / pq_src.relative_to(src_data_dir))
    pq_dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_tbl, pq_dst)
    changed += 1

print(f"[DONE] changed={changed}, skipped={skipped}")

# ====== 更新 meta/info.json （fps 不变、总帧数不变，无需改；只提示）======
if not DRYRUN and DST != SRC:
    # 可选：复制并写回 info.json 原样（这里基本不需要改）
    with open(DST / "meta" / "info.json", "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("[INFO] info.json kept unchanged (fps/paths相同)")

print("Tip: 修复完成后，重新跑你的对齐检查脚本确认是否全通过。")
