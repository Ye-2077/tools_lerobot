# Monkey-patch to fix 'List' feature type error in old datasets
try:
    import datasets.features.features as features

    _OLD_GENERATE_FROM_DICT = features.generate_from_dict

    def _new_generate_from_dict(obj):
        if isinstance(obj, dict) and obj.get("_type") == "List":
            obj["_type"] = "Sequence"
        return _OLD_GENERATE_FROM_DICT(obj)

    features.generate_from_dict = _new_generate_from_dict
except (ImportError, AttributeError):
    # If datasets or the function doesn't exist, do nothing.
    pass
# End of monkey-patch

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from pathlib import Path
import numpy as np
import decord
import glob
import pyarrow.parquet as pq

file_name = "chips_clean_238_mask"
root = Path(f"/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/{file_name}")
ds = LeRobotDataset(
    repo_id=f"Ye2003/{file_name}",
    root = root,
    episodes=[10, 11, 12, 23],
    force_cache_sync=False
    )

ex = ds[0]
ep = int(ex["episode_index"])          # 或 ds.hf_dataset["episode_index"][0]
cam = "observation.images.right_wrist_rgb"
vpath = f"{root}/videos/chunk-000/{cam}/episode_{ep:06d}.mp4"
vr = decord.VideoReader(vpath)
frame = vr[int(ex["frame_index"])]     # 该样本在本集内的帧号
print(frame.shape)   