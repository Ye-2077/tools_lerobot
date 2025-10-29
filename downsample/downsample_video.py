#!/usr/bin/env python3
"""
Batch downsample videos to 10 FPS (recursively).

Usage:
    python tools/downsample/downsample_video.py --dataset-root dataset_path --fps 10
"""
    # cmd = [
    #     "ffmpeg",
    #     "-y" if overwrite else "-n",
    #     "-i", str(src),
    #     "-filter:v", f"fps={fps}",
    #     "-c:v", "libx264",        # use a sensible encoder
    #     "-preset", "fast",
    #     "-crf", "18",
    #     "-an",                    # drop audio (match your shell example)
    #     str(dst)
    # ]
import argparse
import subprocess
from pathlib import Path
import sys
import json
from tqdm import tqdm

CAM_KEYS = [
    "observation.images.chest_rgb",
    "observation.images.right_wrist_rgb",
    "observation.images.left_wrist_rgb",
    "observation.images.head_left_rgb",
    "observation.images.head_right_rgb",
    # "observation.images.chest_depth",
]
VIDEO_PATH_TPL = "videos/chunk-{chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

def downsample_video(src: Path, dst: Path, fps: int, overwrite: bool = True):
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-i", str(src),
        "-vf", f"fps={fps},setpts=PTS-STARTPTS",
        "-an",
        "-c:v", "libx264",
        "-crf", "0",            # lossless
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        str(dst)
    ]
    # run and propagate errors
    subprocess.run(cmd, check=True)

def collect_mp4s(root: Path):
    for p in sorted(root.rglob("*.mp4")):
        yield p

def load_info(dataset_root: Path):
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Cannot find meta/info.json at {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True, help="LeRobot dataset root (contains meta/, videos/ ...)")
    parser.add_argument("--chunk", type=int, default=0, help="chunk id (matches videos/chunk-XXX)")
    parser.add_argument("--fps", type=int, default=10, help="目标帧率")
    parser.add_argument("--codec", type=str, default="libx264_lossless",
                        choices=["libx264_lossless","ffv1","libx265_lossless"],
                        help="编码选项, libx264_lossless 写 mp4: ffv1 或 libx265_lossless 写 mkv")
    parser.add_argument("--total-episodes", type=int, default=None, help="总 episode 数（可选）")
    parser.add_argument("--start-ep", type=int, default=0)
    parser.add_argument("--end-ep", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset_root = args.dataset_root
    info = None
    if args.total_episodes is None:
        info = load_info(dataset_root)
        total_episodes = int(info.get("total_episodes"))
    else:
        total_episodes = int(args.total_episodes)

    start = args.start_ep
    end = args.end_ep if args.end_ep is not None else total_episodes
    episode_indices = list(range(start, end))

    for ep in tqdm(episode_indices, desc="Episodes", unit="ep"):
    # for ep in episode_indices:
        for cam_key in CAM_KEYS:
            src_rel = VIDEO_PATH_TPL.format(chunk=args.chunk, video_key=cam_key, episode_index=ep)
            src = dataset_root / src_rel
            if not src.is_file():
                print(f"[WARN] Missing source: {src}  (skip)")
                continue

            dst = dataset_root / "videos_10hz" / src_rel  # 将所有下采样输出放 videos_10hz 下，保持结构
            dst.parent.mkdir(parents=True, exist_ok=True)

            overwrite = True
            cmd = [
                "ffmpeg",
                "-y" if overwrite else "-n",
                "-i", str(src),
                "-vf", f"fps={args.fps}:round=up:eof_action=round,setpts=PTS-STARTPTS",
                # "-vf", "select='not(mod(n,3))',setpts=N/(10*TB)",
                # "-vf", f"fps={args.fps}:round=down:eof_action=drop,start_time=0,setpts=PTS-STARTPTS",
                "-an",
                "-c:v", "libx264",
                "-crf", "0",            # lossless
                "-preset", "slow",
                "-pix_fmt", "yuv420p",
                str(dst)
            ]
            # print(f"[INFO] ep={ep} cam={cam_key} src={src} -> dst={dst}")
            try:
                # subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                # print(f"[✓] Wrote {dst}")
            except subprocess.CalledProcessError as e:
                print(f"[ERROR] ffmpeg failed for {src}: {e}")

if __name__ == "__main__":
    main()