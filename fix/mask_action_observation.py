#!/usr/bin/env python3
# mask_lerobot_v21.py
from pathlib import Path
import argparse, json, shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

OBS_KEEP = [
    "Shoulder_Y_R_pos","Shoulder_X_R_pos","Shoulder_Z_R_pos","Elbow_R_pos","Wrist_Z_R_pos","Wrist_Y_R_pos","Wrist_X_R_pos",
    "Shoulder_Y_R_vol","Shoulder_X_R_vol","Shoulder_Z_R_vol","Elbow_R_vol","Wrist_Z_R_vol","Wrist_Y_R_vol","Wrist_X_R_vol",
    "end_position_r_x","end_position_r_y","end_position_r_z",
    "end_orientation_r_x","end_orientation_r_y","end_orientation_r_z","end_orientation_r_w",
    "thumb_CMC_R","thumb_IP_R","index_MCP_R","middle_MCP_R","ring_MCP_R","pinky_MCP_R",
]
ACT_KEEP = [
    "Shoulder_Y_R_pos","Shoulder_X_R_pos","Shoulder_Z_R_pos","Elbow_R_pos","Wrist_Z_R_pos","Wrist_Y_R_pos","Wrist_X_R_pos",
    "thumb_CMC_R","thumb_IP_R","index_MCP_R","middle_MCP_R","ring_MCP_R","pinky_MCP_R",
]

def build_index_map(all_names, keep_names):
    m = {n:i for i,n in enumerate(all_names)}
    miss = [n for n in keep_names if n not in m]
    if miss:
        raise ValueError(f"这些名字在 info.json 里找不到：{miss}")
    return [m[n] for n in keep_names]

def col_to_2d_numpy(column: pa.Array) -> np.ndarray:
    """把 Arrow 列（FixedSizeList/list/标量）统一成 (N,D) float32"""
    col = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    t = col.type
    if pa.types.is_fixed_size_list(t):
        D = t.list_size
        flat = col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        return flat.reshape(-1, D)
    elif pa.types.is_list(t) or pa.types.is_large_list(t):
        vals = col.to_pylist()
        arr = np.array([np.array(v, dtype=np.float32) for v in vals], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr
    else:
        arr = col.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr

def fixed_size_list_from_2d(np_2d: np.ndarray, list_size: int, dtype=pa.float32()) -> pa.FixedSizeListArray:
    """(N,D) -> FixedSizeListArray[N]，每行长度 D"""
    assert np_2d.ndim == 2 and np_2d.shape[1] == list_size
    flat = pa.array(np_2d.reshape(-1), type=dtype)
    return pa.FixedSizeListArray.from_arrays(flat, list_size)

def slice_vec_stats(vec_stats: dict, keep_idx: list[int]) -> dict:
    """对 episodes_stats.jsonl 中某向量特征的 stats 做列选择（支持 [D] 或 [[D]]）"""
    out = {}
    for k in ("min","max","mean","std"):
        if k not in vec_stats: 
            continue
        src = vec_stats[k]
        if isinstance(src, list) and src and isinstance(src[0], list):
            base = src[0]
            out[k] = [[base[i] for i in keep_idx]]
        else:
            out[k] = [src[i] for i in keep_idx]
    out["count"] = vec_stats.get("count", [None])
    return out

def mask_one_parquet(src_f: Path, dst_f: Path, obs_idx, act_idx):
    table = pq.read_table(src_f)
    cols = table.column_names
    # obs
    if "observation.state" in cols:
        obs = col_to_2d_numpy(table["observation.state"])
        obs_m = obs[:, obs_idx].astype(np.float32, copy=False)
        arr = fixed_size_list_from_2d(obs_m, len(obs_idx), pa.float32())
        table = table.set_column(table.schema.get_field_index("observation.state"),
                                 "observation.state", arr)
    # action
    if "action" in cols:
        act = col_to_2d_numpy(table["action"])
        act_m = act[:, act_idx].astype(np.float32, copy=False)
        arr = fixed_size_list_from_2d(act_m, len(act_idx), pa.float32())
        table = table.set_column(table.schema.get_field_index("action"),
                                 "action", arr)
    dst_f.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst_f)

def main():
    # /mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_old
    # /mnt/pi0_datasets/grasp_chips/chips_old_mask
    ap = argparse.ArgumentParser()
    # ap.add_argument("--src", default="", type=Path, required=True)
    # ap.add_argument("--dst", default="", type=Path, required=True)
    ap.add_argument("--link-videos", action="store_true", help="用软链接复用 videos/ 节省空间")
    args = ap.parse_args()

    # SRC, DST = args.src, args.dst
    SRC = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/doll_box_can_2025_10_18_clean")
    DST = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/doll_box_can_2025_10_18_clean_mask")
    (DST / "meta").mkdir(parents=True, exist_ok=True)
    (DST / "data").mkdir(parents=True, exist_ok=True)
    (DST / "videos").mkdir(parents=True, exist_ok=True)

    info = json.loads((SRC / "meta/info.json").read_text())
    episodes_stats = (SRC / "meta/episodes_stats.jsonl")
    episodes_jsonl = (SRC / "meta/episodes.jsonl")
    assert episodes_stats.exists(), "缺少 meta/episodes_stats.jsonl(v2.1 必需)"
    assert episodes_jsonl.exists(), "缺少 meta/episodes.jsonl(v2.1 常见)"

    # —— 1) 索引映射（按 info.json 的 names 顺序）——
    obs_idx = build_index_map(info["features"]["observation.state"]["names"], OBS_KEEP)
    act_idx = build_index_map(info["features"]["action"]["names"], ACT_KEEP)

    # —— 2) 改写所有 episode parquet —— 
    total_episodes = info["total_episodes"]
    chunks_size = int(info.get("chunks_size", 1000))
    data_tpl = info["data_path"]

    for ep in tqdm(range(total_episodes), desc="Masking parquet"):
        episode_chunk = ep // chunks_size
        rel = data_tpl.format(episode_chunk=episode_chunk, episode_index=ep)
        src_f = SRC / rel
        dst_f = DST / rel
        mask_one_parquet(src_f, dst_f, obs_idx, act_idx)

    # —— 3) 复制 meta/episodes.jsonl；视频目录可软链 —— 
    shutil.copy2(episodes_jsonl, DST / "meta" / "episodes.jsonl")
    if args.link_videos:
        for sub in (SRC / "videos").glob("chunk-*"):
            dst_sub = DST / "videos" / sub.name
            if not dst_sub.exists():
                dst_sub.symlink_to(sub, target_is_directory=True)

    # —— 4) 更新 info.json（仅改两列的 shape/names）——
    new_info = dict(info)
    new_info["features"] = dict(info["features"])
    f_obs = dict(info["features"]["observation.state"])
    f_act = dict(info["features"]["action"])
    f_obs["shape"] = [len(obs_idx)]
    f_obs["names"] = OBS_KEEP
    f_act["shape"] = [len(act_idx)]
    f_act["names"] = ACT_KEEP
    new_info["features"]["observation.state"] = f_obs
    new_info["features"]["action"] = f_act
    (DST / "meta/info.json").write_text(json.dumps(new_info, ensure_ascii=False, indent=2))

    # —— 5) 更新 episodes_stats.jsonl（按索引裁切两列的统计）——
    out_stats = (DST / "meta/episodes_stats.jsonl").open("w")
    with episodes_stats.open() as fin:
        for line in fin:
            rec = json.loads(line)
            st = rec.get("stats", {})
            if "observation.state" in st:
                st["observation.state"] = slice_vec_stats(st["observation.state"], obs_idx)
            if "action" in st:
                st["action"] = slice_vec_stats(st["action"], act_idx)
            out_stats.write(json.dumps({"episode_index": rec.get("episode_index"), "stats": st}, ensure_ascii=False) + "\n")
    out_stats.close()

    print(f"[DONE] masked dataset written to: {DST}")

if __name__ == "__main__":
    main()
