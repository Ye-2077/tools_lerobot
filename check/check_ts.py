#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import json, jsonlines, math, subprocess, sys
import numpy as np
import pyarrow.parquet as pq

# === 改成你的数据集根目录 ===
ROOT = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_238_mask_crop")

INFO = json.loads((ROOT/"meta/info.json").read_text())
FPS = float(INFO.get("fps", 30.0))
DATA_TPL  = INFO["data_path"]     # e.g. "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_TPL = INFO["video_path"]    # e.g. "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
CHUNK_SIZE = int(INFO.get("chunks_size", 1000))  # v2 默认 1000