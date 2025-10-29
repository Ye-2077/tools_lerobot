from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np


def downsample_parquet(input_path, output_path, last_num, factor:int=3):
    table = pq.read_table(input_path)
    if 'frame_index' not in table.column_names:
        raise RuntimeError(f"Missing frame_index in {input_path}")
    
    frame_indices = table['frame_index'].to_numpy()
    mask = frame_indices % factor == 0
    filtered_table = table.filter(pa.array(mask))

    # update frame_index
    num_rows = filtered_table.num_rows
    new_frame_index = pa.array(np.arange(num_rows, dtype=np.int64))
    col_frame_index = filtered_table.schema.get_field_index('frame_index')
    filtered_table = filtered_table.set_column(col_frame_index, 'frame_index', new_frame_index)

    # updata index
    if last_num == None:
        new_index = pa.array(np.arange(num_rows, dtype=np.int64))
    else:
        new_index = pa.array(np.arange(last_num, last_num+num_rows, dtype=np.int64))
    col_index = filtered_table.schema.get_field_index('index')
    filtered_table = filtered_table.set_column(col_index, 'index', new_index)

    pq.write_table(filtered_table, output_path)
    new_start_index = new_index.to_numpy()[-1]+1
    return new_start_index 

if __name__ == "__main__":
    # 设置原始和输出目录
    # hf_path = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_217_mask")
    hf_path = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/doll_box_can_2025_10_18_clean_mask_10hz")
    pq_path = hf_path/"data/chunk-000"
    pq_output_path = hf_path/"data/chunk-000/parquet_10hz"
    pq_output_path.mkdir(exist_ok=True)

    # 设置采样率
    original_hz = 30  # 或 50，根据你的数据集实际频率
    target_hz = 10
    factor = original_hz / target_hz
    num = None
    for path in sorted(pq_path.glob("*.parquet")):
        out_file = pq_output_path / path.name  
        last_num = downsample_parquet(path, out_file,num, factor)
        num = last_num