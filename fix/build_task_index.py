from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import json

ROOT = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_217")  # ← 改成你的根目录
info = json.loads((ROOT / "meta/info.json").read_text())
chunks_size = int(info.get("chunks_size", 1000))
total_episodes = int(info["total_episodes"])
data_path_tpl = info["data_path"]

added = 0
for ep in range(total_episodes):
    episode_chunk = ep // chunks_size
    rel = data_path_tpl.format(episode_chunk=episode_chunk, episode_index=ep)
    f = ROOT / rel
    table = pq.read_table(f)
    if "task_index" in table.column_names:
        continue
    n = table.num_rows
    task_col = pa.array([0] * n, type=pa.int64())
    new_table = table.append_column("task_index", task_col)
    # 直接覆盖写回
    pq.write_table(new_table, f)
    added += 1
    if added % 20 == 0:
        print(f"patched {added} files...")

print(f"done. newly added task_index to {added} parquet files.")

p = ROOT / "meta/info.json"
info = json.loads(p.read_text())
