from pathlib import Path
import json

DATASET_ROOT = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean")  # ← 改成你的根目录
meta = json.loads((DATASET_ROOT / "meta/info.json").read_text())

total_episodes = int(meta["total_episodes"])
data_path_tpl = meta["data_path"]  # e.g. "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
chunks_size = int(meta.get("chunks_size", 1000))

missing = []
for ep in range(total_episodes):
    episode_chunk = ep // chunks_size  # v2.1 的标准切分
    fpath_rel = data_path_tpl.format(episode_chunk=episode_chunk, episode_index=ep)
    fpath = DATASET_ROOT / fpath_rel
    if not fpath.is_file():
        missing.append((ep, str(fpath_rel)))

print(f"[INFO] total_episodes = {total_episodes}")
print(f"[INFO] missing_count = {len(missing)}")
for ep, rel in missing[:50]:
    print(f"[MISSING] episode {ep:06d} -> {rel}")
if len(missing) > 50:
    print(f"... and {len(missing)-50} more")
