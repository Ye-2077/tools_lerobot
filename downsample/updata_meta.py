import json
from pathlib import Path
import math

INFO_PATH = Path("meta/info.json")
EPISODES_PATH = Path("meta/episodes.json")  # 可选
EPISODES_STATS_PATH = Path("meta/episodes_stats.json")  # 可选

original_hz = 30
target_hz = 10
ratio = target_hz / original_hz

# 加载 info.json
info = json.loads(INFO_PATH.read_text())

# 更新顶层 fps
info['fps'] = target_hz

# 更新每个 video feature 的 fps
for feat_name, feat in info.get('features', {}).items():
    if isinstance(feat, dict):
        info_block = feat.get('info')
        if isinstance(info_block, dict) and 'video.fps' in info_block:
            info_block['video.fps'] = target_hz

# 更新 total_frames（如果你能逐 episode 精确计算，建议替换为精确值）
if 'total_frames' in info:
    old_total = info['total_frames']
    new_total = int(round(old_total * ratio))
    info['total_frames'] = new_total

# 写回 info.json（建议先备份原文件）
INFO_PATH.with_suffix(".json.bak").write_text(json.dumps(info, indent=2))
INFO_PATH.write_text(json.dumps(info, indent=2))
print(f"Updated {INFO_PATH}: fps -> {target_hz}, total_frames -> {info.get('total_frames')}")

# 可选：更新 episodes.json 中 per-episode 字段（如果存在 num_frames/duration）
if EPISODES_PATH.exists():
    episodes = json.loads(EPISODES_PATH.read_text())
    for ep in episodes:
        # 这个逻辑需要根据你的 episodes.json 格式调整
        if 'num_frames' in ep:
            ep['num_frames'] = int(math.ceil(ep['num_frames'] * ratio))
        if 'duration' in ep:
            ep['duration'] = round(ep.get('num_frames', 0) / target_hz, 6)
        # 如果有 start/end timestamps 考虑重置或按 new fps 计算 end_timestamp
        if 'end_timestamp' in ep:
            ep['end_timestamp'] = round((ep.get('num_frames', 1)-1) / target_hz, 6)
    EPISODES_PATH.with_suffix(".json.bak").write_text(json.dumps(episodes, indent=2))
    EPISODES_PATH.write_text(json.dumps(episodes, indent=2))
    print(f"Updated {EPISODES_PATH}")

# 可选：更新 episodes_stats.json（如果包含帧数统计）
if EPISODES_STATS_PATH.exists():
    stats = json.loads(EPISODES_STATS_PATH.read_text())
    # 需要根据 stats 的具体结构做相应缩放或重计算
    EPISODES_STATS_PATH.with_suffix(".json.bak").write_text(json.dumps(stats, indent=2))
    EPISODES_STATS_PATH.write_text(json.dumps(stats, indent=2))
    print(f"Updated {EPISODES_STATS_PATH} (you may need to recompute aggregates)")
