#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import json, jsonlines, math, subprocess, sys
import numpy as np
import pyarrow.parquet as pq
import sys

# === 改成你的数据集根目录 ===
if len(sys.argv) > 1:
    name = sys.argv[1] 
    # chips_clean_238_fix_mask_10hz_del
    # pick_and_place_doll_box_can_clean_test_mask
    print(f"Checking dataset: {name}")
else:
    print("Usage: python check_data.py <dataset_name>") 
ROOT = Path(f"/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/{name}")

# --- 读取 info.json 中的模板 & 关键字段 ---
INFO = json.loads((ROOT/"meta/info.json").read_text())
FPS = float(INFO.get("fps", 30.0))
DATA_TPL  = INFO["data_path"]     # e.g. "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_TPL = INFO["video_path"]    # e.g. "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
CHUNK_SIZE = int(INFO.get("chunks_size", 1000))  # v2 默认 1000

# 你要检查的相机键（目录名即 video_key）
CAM_KEYS = [
    "observation.images.chest_rgb",
    "observation.images.right_wrist_rgb",
    "observation.images.left_wrist_rgb",
    "observation.images.head_left_rgb",
    "observation.images.head_right_rgb",
    # "observation.images.chest_depth",
]

# 有的深度是 .avi，其它大多 .mp4；给个优先顺序
PREFERRED_EXTS = {
    "observation.images.chest_depth": (".avi", ".mp4"),
}
DEFAULT_EXTS = (".mp4", ".avi")

EXTS = (".mp4", ".avi")  # 可能存在的封装

def episode_chunk(ep_idx: int) -> int:
    """按 info.chunks_size 计算 chunk 索引（从 0 开始）"""
    return ep_idx // CHUNK_SIZE

def build_parquet_path(ep_idx: int) -> Path:
    rel = DATA_TPL.format(episode_chunk=episode_chunk(ep_idx), episode_index=ep_idx)
    return ROOT / rel

def build_video_paths(ep_idx: int, video_key: str) -> list[Path]:
    """根据模板生成可能的视频路径（考虑多扩展名）"""
    # 模板里固定是 .mp4，先生成一个“基名”，再替换扩展名尝试
    rel_mp4 = VIDEO_TPL.format(
        episode_chunk=episode_chunk(ep_idx),
        video_key=video_key,
        episode_index=ep_idx,
    )
    base = (ROOT / rel_mp4)
    base_noext = base.with_suffix("")  # 去掉 .mp4

    # 选择扩展名候选
    exts = PREFERRED_EXTS.get(video_key, DEFAULT_EXTS)

    # 逐个扩展名返回候选路径
    return [base_noext.with_suffix(ext) for ext in exts]

# ---------- 工具函数：获取视频帧数，尽量稳 ----------
def num_frames_cv2(p: Path):
    try:
        import cv2
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            return None
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return nf if nf > 0 else None
    except Exception:
        return None

def num_frames_ffprobe(p: Path):
    # 需要系统有 ffprobe
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-count_packets","-count_frames",
            "-show_entries", "stream=nb_read_packets",
            "-of", "csv=p=0", str(p)
        ], stderr=subprocess.STDOUT, text=True).strip()
        if out and out.isdigit():
            return int(out)
        # 有些容器 nb_read_packets 为空，退回 frames 统计
        out2 = subprocess.check_output([
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames","-count_frames",
            "-of", "csv=p=0", str(p)
        ], stderr=subprocess.STDOUT, text=True).strip()
        if out2 and out2.isdigit():
            return int(out2)
    except Exception:
        pass
    return None

def num_frames_pyav(p: Path):
    try:
        import av
        with av.open(str(p)) as container:
            vstream = next(s for s in container.streams if s.type == "video")
            # 逐帧计数最稳但慢；这里尝试用 vstream.frames（有时为 0）
            if vstream.frames and vstream.frames > 0:
                return int(vstream.frames)
            # 回退：遍历（慢，谨慎使用；这里只在小视频可接受）
            cnt = 0
            for _ in container.decode(vstream):
                cnt += 1
            return cnt if cnt > 0 else None
    except Exception:
        return None

def get_num_frames(video_path: Path):
    for fn in (num_frames_cv2, num_frames_ffprobe, num_frames_pyav):
        nf = fn(video_path)
        if nf is not None:
            return nf, fn.__name__
    return None, None

# ---------- 主检查 ----------
bad_episodes = []
warn_videos = 0
total_eps = 0

def frames_from_timestamps(ts: np.ndarray, fps: float) -> int:
    # 把时间戳全部转为帧索引，取最大 + 1 得到“应有帧数”
    if ts.size == 0:
        return 0
    # idx = np.floor(ts * fps + 1e-6).astype(np.int64)
    idx = np.rint(ts * fps).astype(np.int64)
    ts_quant = idx / float(fps)
    return int(idx.max() + 1), ts_quant


def frames_from_frame_index(frame_idx: np.ndarray) -> int:
    if frame_idx.size == 0:
        return 0
    return int(frame_idx.max() + 1)

EP_FILE = ROOT / "meta" / "episodes.jsonl"

with jsonlines.open(EP_FILE) as rdr:
    for rec in rdr:
        total_eps += 1
        ep = int(rec["episode_index"])
        
        pq_path = build_parquet_path(ep)
        if not pq_path.is_file():
            print(f"[SKIP] ep={ep:06d} parquet missing: {pq_path}")
            continue

        schema_names = pq.read_schema(pq_path).names
        need_cols = [c for c in ["timestamp", "frame_index", "action", "observation.state"] if c in schema_names]
        table = pq.read_table(pq_path, columns=need_cols).to_pandas()

        N_rows = len(table)  # action/obs 帧数都应 = N_rows
        ts = table["timestamp"].to_numpy(np.float64) if "timestamp" in table else np.array([], dtype=np.float64)
        fi = table["frame_index"].to_numpy(np.int64) if "frame_index" in table else np.array([], dtype=np.int64)

        N_ts, N_real_ts = frames_from_timestamps(ts, FPS) if ts.size else None
        N_fi = frames_from_frame_index(fi) if fi.size else None

        # 视频帧数：逐相机逐容器探测
        video_nfs = []
        for cam in CAM_KEYS:
            # 可能存在多扩展名，找到第一个真实存在且可读帧数的
            for vpath in build_video_paths(ep, cam):
                if not vpath.is_file():
                    continue
                nf, backend = get_num_frames(vpath)  # 你原先的函数
                if nf is not None:
                    video_nfs.append((cam, vpath.suffix, nf, backend, vpath))
                    break
            else:
                # 所有候选都不存在或不可读，就不计入一致性（可打印 warn）
                print(f"[WARN] no readable video for ep={ep:06d} cam={cam}")

        # 判定是否一致：
        # 逻辑：把所有能拿到的参考值放到一堆，比对是否全相等。
        candidates = [("action/obs_state", N_rows)]
        if N_ts is not None: candidates.append(("from_ts", N_ts))
        if N_fi is not None: candidates.append(("from_fi", N_fi))
        for cam, ext, nf, backend, p in video_nfs:
            candidates.append((f"{cam}{ext}", nf))

        values = [v for _, v in candidates]
        ok = (len(set(values)) <= 1)  # 全相等

        if not ok:
            bad_episodes.append(ep)
            print(f"\n[BAD] ep={ep:06d} misaligned counts:")
            print("N_real_ts: ", N_real_ts[-1])
            print("N_real_ts/30: ", np.rint(N_real_ts[-1] * 30).astype(np.int64)+1)
            for k, v in candidates:
                print(f"  - {k:18s}: {v}")
            # 如果来自 ts 的“应有帧数”超过某个视频 nf，打印可能越界的行
            if N_ts is not None and video_nfs:
                # 选择最小的视频 nf 做越界分析
                min_nf = min(nf for *_ , nf, _backend, _p in [(cam,ext,nf,bk,p) for cam,ext,nf,bk,p in video_nfs])
                if ts.size:
                    idx = np.floor(ts * FPS + 1e-6).astype(np.int64)
                    bad_rows = np.where(idx >= min_nf)[0]
                    if bad_rows.size:
                        print(f"    > tail overflow w.r.t min video nf={min_nf}: first 10 rows {bad_rows[:10].tolist()}")
        else:
            # 如需看通过也打印，可取消注释：
            # print(f"[OK ] ep={ep:06d} count={N_rows}")
            pass

print("\n========== SUMMARY ==========")
print(f"episodes total: {total_eps}")
print(f"episodes bad  : {len(bad_episodes)}  -> {sorted(bad_episodes)[:50]}{' ...' if len(bad_episodes)>50 else ''}")
print(f"videos unreadable nf (warn): {warn_videos}")
print("Done.")
