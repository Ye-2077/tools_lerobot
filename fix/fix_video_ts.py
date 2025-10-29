import subprocess
from pathlib import Path
from tqdm import tqdm  # 安装方式：pip install tqdm

# VIDEO_DIR = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_238_fix_mask/videos/chunk-000/observation.images.chest_rgb")
# VIDEO_DIR = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_238_fix_mask/videos/chunk-000/observation.images.head_left_rgb")
# VIDEO_DIR = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_238_fix_mask/videos/chunk-000/observation.images.head_right_rgb")
# VIDEO_DIR = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_238_fix_mask/videos/chunk-000/observation.images.right_wrist_rgb")
VIDEO_DIR = Path("/mnt/pi0_datasets/.cache/huggingface/lerobot/Ye2003/chips_clean_238_fix_mask/videos/chunk-000/observation.images.left_wrist_rgb")

OUTPUT_DIR = VIDEO_DIR / "fixed"
OUTPUT_DIR.mkdir(exist_ok=True)

video_files = sorted(VIDEO_DIR.glob("*.mp4"))

for video_path in tqdm(video_files, desc="Re-encoding videos", unit="video"):
    output_path = OUTPUT_DIR / video_path.name
    # cmd = [
    #     "ffmpeg",
    #     "-y",  # overwrite if exists
    #     "-i", str(video_path),
    #     "-ss", "0",
    #     "-c:v", "libx264",
    #     "-preset", "fast",
    #     "-crf", "18",
    #     "-an",
    #     str(output_path)
    # ]
    cmd = [
        "ffmpeg",
        "-y",  # overwrite if exists
        "-i", str(video_path),
        "-vsync", "0",
        "-vf", "setpts=PTS-STARTPTS",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "fast",
        "-an",
        str(output_path)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

