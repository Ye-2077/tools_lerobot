from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_217")  # 改成你的root
one = ROOT / "data/chunk-000/episode_000000.parquet"
table = pq.read_table(one)
print("has task_index?", "task_index" in table.column_names)
print("columns:", table.column_names)

pf = pq.ParquetFile(one)
sch = pf.schema_arrow
print("has task_index in schema?", "task_index" in [f.name for f in sch])
if "task_index" in [f.name for f in sch]:
    print("task_index field:", sch.field("task_index"))

from pathlib import Path
import pyarrow.parquet as pq

missing = []
for ep in range(210):
    f = ROOT / f"data/chunk-000/episode_{ep:06d}.parquet"
    cols = pq.read_metadata(f).schema.names  # 快速，不加载数据
    if "task_index" not in cols:
        missing.append(ep)
print("missing task_index files:", len(missing), missing[:20])
