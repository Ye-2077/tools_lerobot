"""LeRobot dataset integrity verification utility."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from alive_progress import alive_bar

try:
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - required runtime dependency
    raise SystemExit("pyarrow is required for this verifier") from exc

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_EPISODE_PATTERN = re.compile(r"episode_(\d+)")


@dataclass
class ScanResult:
    dataframe: pd.DataFrame
    issues: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify frame counts and metadata consistency for a LeRobot dataset"
    )
    parser.add_argument("-I", "--input", required=True, help="Path to the dataset root directory")
    parser.add_argument(
        "--export-dir",
        help="Optional directory to export parquet/video summary CSVs and overall metrics",
    )
    parser.add_argument(
        "--video-workers",
        type=int,
        default=0,
        help="Number of worker threads for probing videos (0=auto)",
    )
    return parser.parse_args()


def extract_episode_index(path: Path) -> Optional[int]:
    match = _EPISODE_PATTERN.search(path.name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def infer_parquet_chunk(path: Path, data_root: Path) -> Optional[str]:
    try:
        relative = path.relative_to(data_root)
    except ValueError:
        return None
    parts = relative.parts
    if len(parts) >= 2:
        return parts[0]
    return None


def parse_video_location(path: Path, videos_root: Path) -> Tuple[Optional[str], Optional[str]]:
    try:
        relative = path.relative_to(videos_root)
    except ValueError:
        return None, None
    parts = relative.parts
    chunk: Optional[str] = None
    camera: Optional[str] = None
    if not parts:
        return None, None
    start_index = 0
    if parts[0].startswith("chunk-"):
        chunk = parts[0]
        start_index = 1
    camera_parts = parts[start_index:-1]
    if camera_parts:
        camera = "/".join(camera_parts)
    return chunk, camera


def _parse_ffprobe_frame_rate(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    raw = value.strip()
    if not raw or raw == "0/0":
        return None
    try:
        return float(Fraction(raw))
    except (ZeroDivisionError, ValueError):
        try:
            return float(raw)
        except (ValueError, TypeError):
            return None


def probe_video_with_ffprobe(path: Path) -> Tuple[Optional[int], Optional[float], Optional[str]]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_read_frames,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        return None, None, "ffprobe not available"
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.strip() or exc.stdout.strip() or str(exc)
        return None, None, f"ffprobe error: {err}"
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return None, None, f"ffprobe parse error: {exc}"
    streams = data.get("streams") or []
    if not streams:
        return None, None, "ffprobe missing video stream"
    stream = streams[0]
    frames_val = stream.get("nb_read_frames")
    fps_raw = stream.get("avg_frame_rate")
    frame_count = None
    if frames_val not in (None, "N/A"):
        try:
            frame_count = int(frames_val)
        except (TypeError, ValueError):
            frame_count = None
    fps_val = _parse_ffprobe_frame_rate(fps_raw if isinstance(fps_raw, str) else str(fps_raw) if fps_raw else None)
    return frame_count, fps_val, None


def read_video_metadata(path: Path) -> Tuple[Optional[int], Optional[float], Optional[str]]:
    frame_count, fps, warning = probe_video_with_ffprobe(path)
    fallback_needed = frame_count is None or fps is None
    if not fallback_needed:
        return frame_count, fps, warning

    fallback_warning = None
    try:
        import cv2  # type: ignore
    except ImportError:
        if warning:
            return frame_count, fps, warning
        return frame_count, fps, "missing dependency: opencv-python-headless"

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        combined_warning = "; ".join(filter(None, [warning, "opencv unable to open video"])) or None
        return frame_count, fps, combined_warning

    frame_metric = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps_metric = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    frame_val = int(frame_metric) if frame_metric and frame_metric > 0 else None
    fps_val = float(fps_metric) if fps_metric and fps_metric > 0 else None

    if frame_count is None:
        frame_count = frame_val
        if frame_val is None:
            fallback_warning = "frame_count<=0"
    if fps is None:
        fps = fps_val
        if fps_val is None:
            extra = "fps<=0"
            fallback_warning = f"{fallback_warning}; {extra}" if fallback_warning else extra

    combined_warnings = [w for w in (warning, fallback_warning) if w]
    combined = "; ".join(combined_warnings) if combined_warnings else None
    return frame_count, fps, combined


def scan_parquet_files(data_root: Path) -> ScanResult:
    records: List[Dict[str, object]] = []
    issues: List[str] = []
    if not data_root.exists():
        issues.append(f"data directory not found: {data_root}")
        return ScanResult(pd.DataFrame(columns=["episode", "chunk", "frames", "path", "error"]), issues)
    parquet_paths = sorted(p for p in data_root.rglob("*.parquet") if p.is_file())
    total = len(parquet_paths)
    with alive_bar(total or 1, title="扫描 parquet", enrich_print=False) as bar:
        if total == 0:
            bar()
        for path in parquet_paths:
            episode = extract_episode_index(path)
            chunk = infer_parquet_chunk(path, data_root)
            frame_count: Optional[int] = None
            error_msg: Optional[str] = None
            try:
                parquet_file = pq.ParquetFile(path)
                frame_count = parquet_file.metadata.num_rows if parquet_file.metadata else None
                if frame_count is None:
                    error_msg = "missing row metadata"
                    issues.append(f"Parquet missing metadata: {path}")
            except Exception as exc:  # pragma: no cover - defensive guard
                error_msg = str(exc)
                issues.append(f"Parquet read failed: {path}: {exc}")
            records.append(
                {
                    "episode": episode if episode is not None else pd.NA,
                    "chunk": chunk,
                    "frames": frame_count if frame_count is not None else pd.NA,
                    "path": str(path),
                    "error": error_msg,
                }
            )
            bar()
    parquet_df = pd.DataFrame.from_records(records, columns=["episode", "chunk", "frames", "path", "error"])
    if not parquet_df.empty:
        parquet_df["episode"] = parquet_df["episode"].astype("Int64")
        parquet_df["frames"] = parquet_df["frames"].astype("Int64")
    return ScanResult(parquet_df, issues)


def _resolve_worker_count(requested: int, total_items: int) -> int:
    if total_items <= 1:
        return 1
    if requested and requested > 0:
        return min(requested, total_items)
    cpu_count = os.cpu_count() or 1
    auto = min(max(cpu_count * 2, 1), 32)
    return min(auto, total_items)


def scan_video_files(videos_root: Path, video_workers: int) -> ScanResult:
    records: List[Dict[str, object]] = []
    issues: List[str] = []
    if not videos_root.exists():
        issues.append(f"videos directory not found: {videos_root}")
        return ScanResult(
            pd.DataFrame(columns=["episode", "chunk", "camera", "frames", "fps", "path", "error"]),
            issues,
        )
    video_paths = sorted(
        p
        for p in videos_root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    total = len(video_paths)

    def process_video(path: Path) -> Tuple[Dict[str, object], List[str]]:
        episode = extract_episode_index(path)
        chunk, camera = parse_video_location(path, videos_root)
        frame_count, fps, warning = read_video_metadata(path)
        record = {
            "episode": episode if episode is not None else pd.NA,
            "chunk": chunk,
            "camera": camera,
            "frames": frame_count if frame_count is not None else pd.NA,
            "fps": fps if fps is not None else pd.NA,
            "path": str(path),
            "error": warning,
        }
        issue_list: List[str] = []
        if warning:
            issue_list.append(f"Video metadata warning: {path}: {warning}")
        return record, issue_list

    worker_count = _resolve_worker_count(video_workers, total)

    with alive_bar(total or 1, title="扫描 视频", enrich_print=False) as bar:
        if total == 0:
            bar()
        elif worker_count <= 1:
            for path in video_paths:
                record, issue_list = process_video(path)
                records.append(record)
                issues.extend(issue_list)
                bar()
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                for record, issue_list in executor.map(process_video, video_paths):
                    records.append(record)
                    issues.extend(issue_list)
                    bar()
    video_df = pd.DataFrame.from_records(
        records, columns=["episode", "chunk", "camera", "frames", "fps", "path", "error"]
    )
    if not video_df.empty:
        video_df["episode"] = video_df["episode"].astype("Int64")
        video_df["frames"] = video_df["frames"].astype("Int64")
        video_df["fps"] = pd.to_numeric(video_df["fps"], errors="coerce")
    return ScanResult(video_df, issues)


def load_info_metadata(meta_root: Path) -> Tuple[Optional[dict], List[str], Optional[Path]]:
    candidates = [meta_root / "info.jsonl", meta_root / "info.json"]
    chosen: Optional[Path] = None
    for candidate in candidates:
        if candidate.exists():
            chosen = candidate
            break
    if chosen is None:
        return None, ["meta info file not found (expected info.jsonl or info.json)"], None
    try:
        text = chosen.read_text(encoding="utf-8")
    except Exception as exc:  # pragma: no cover - IO guard
        return None, [f"failed to read {chosen}: {exc}"], chosen
    info: Optional[dict] = None
    if chosen.suffix == ".jsonl":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return None, [f"{chosen.name} is empty"], chosen
        try:
            info = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            return None, [f"invalid JSON in {chosen.name}: {exc}"], chosen
    else:
        try:
            info = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, [f"invalid JSON in {chosen.name}: {exc}"], chosen
    return info, [], chosen


def load_jsonl_records(path: Path, title: str) -> Tuple[List[dict], List[str]]:
    if not path.exists():
        return [], [f"missing file: {path}"]
    try:
        raw_lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except Exception as exc:  # pragma: no cover
        return [], [f"failed to read {path}: {exc}"]
    records: List[dict] = []
    issues: List[str] = []
    total = len(raw_lines)
    with alive_bar(total or 1, title=title, enrich_print=False) as bar:
        if total == 0:
            bar()
        for idx, line in enumerate(raw_lines, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                issues.append(f"JSON decode error in {path.name} line {idx}: {exc}")
            bar()
    return records, issues


def episode_key_from_metadata(record: dict) -> Optional[int]:
    for key in ("episode_index", "episode", "index"):
        value = record.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (ValueError, TypeError):
            return None
    return None


def verify_episode_video_alignment(parquet_df: pd.DataFrame, video_df: pd.DataFrame) -> List[str]:
    issues: List[str] = []
    parquet_valid = parquet_df.dropna(subset=["episode"])
    duplicates = parquet_valid[parquet_valid.duplicated(subset=["episode"], keep=False)]
    for _, row in duplicates.iterrows():
        issues.append(f"duplicate parquet episode detected: episode={row['episode']} path={row['path']}")
    parquet_map: Dict[int, Optional[int]] = {
        int(ep): (None if pd.isna(frames) else int(frames))
        for ep, frames in parquet_valid.set_index("episode")["frames"].items()
    }
    video_valid = video_df.dropna(subset=["episode"])
    videos_by_episode: Dict[int, Dict[str, Dict[str, object]]] = defaultdict(dict)
    for _, row in video_valid.iterrows():
        ep = int(row["episode"])
        camera_key = row["camera"] or "__no_camera__"
        if camera_key in videos_by_episode[ep]:
            issues.append(
                f"duplicate video for episode {ep}, camera {camera_key}: {videos_by_episode[ep][camera_key]['path']} vs {row['path']}"
            )
        videos_by_episode[ep][camera_key] = {
            "frames": None if pd.isna(row["frames"]) else int(row["frames"]),
            "path": row["path"],
        }
        if pd.isna(row["frames"]):
            issues.append(f"missing frame count for video: episode={ep} camera={camera_key} path={row['path']}")
    all_episodes = sorted(set(parquet_map.keys()) | set(videos_by_episode.keys()))
    with alive_bar(len(all_episodes) or 1, title="校验 视频对齐", enrich_print=False) as bar:
        if not all_episodes:
            bar()
        for episode in all_episodes:
            has_parquet = episode in parquet_map
            parquet_frames = parquet_map.get(episode) if has_parquet else None
            video_entries = videos_by_episode.get(episode, {})
            if has_parquet and parquet_frames is None:
                issues.append(f"missing parquet frame count for episode {episode}")
            if not video_entries:
                issues.append(f"no videos found for episode {episode}")
            for camera, entry in video_entries.items():
                video_frames = entry["frames"]
                if video_frames is None:
                    continue
                if parquet_frames is not None and video_frames != parquet_frames:
                    issues.append(
                        f"frame mismatch episode {episode} camera {camera}: parquet={parquet_frames} video={video_frames} ({entry['path']})"
                    )
            if not has_parquet:
                issues.append(f"videos exist without parquet for episode {episode}")
            bar()
    return issues


def verify_episode_metadata(parquet_df: pd.DataFrame, episodes_records: List[dict]) -> List[str]:
    issues: List[str] = []
    parquet_valid = parquet_df.dropna(subset=["episode"])
    parquet_map: Dict[int, Optional[int]] = {
        int(ep): (None if pd.isna(frames) else int(frames))
        for ep, frames in parquet_valid.set_index("episode")["frames"].items()
    }
    if len(episodes_records) != len(parquet_map):
        issues.append(
            f"episodes.jsonl count mismatch: file={len(episodes_records)} parquet={len(parquet_map)}"
        )
    with alive_bar(len(episodes_records) or 1, title="校验 episodes.jsonl", enrich_print=False) as bar:
        if len(episodes_records) == 0:
            bar()
        for idx, record in enumerate(episodes_records, start=1):
            episode = episode_key_from_metadata(record)
            if episode is None:
                issues.append(f"episodes.jsonl line {idx} missing episode index")
                bar()
                continue
            parquet_frames = parquet_map.get(episode)
            if parquet_frames is None:
                issues.append(f"episodes.jsonl references missing parquet episode {episode}")
            length = record.get("length")
            if length is None:
                issues.append(f"episodes.jsonl episode {episode} missing length field")
            else:
                try:
                    length_val = int(length)
                    if parquet_frames is not None and length_val != parquet_frames:
                        issues.append(
                            f"episodes.jsonl length mismatch for episode {episode}: metadata={length_val} parquet={parquet_frames}"
                        )
                except (ValueError, TypeError):
                    issues.append(f"episodes.jsonl episode {episode} has non-integer length: {length}")
            bar()
    return issues


def verify_info_totals(
    info: Optional[dict],
    total_episodes: int,
    total_frames: int,
    total_videos: int,
    total_tasks: Optional[int],
    total_chunks: Optional[int],
) -> List[str]:
    if info is None:
        return []
    issues: List[str] = []
    checks = {
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_videos": total_videos,
    }
    if total_tasks is not None:
        checks["total_tasks"] = total_tasks
    if total_chunks is not None:
        checks["total_chunks"] = total_chunks
    for key, expected in checks.items():
        if key not in info:
            continue
        try:
            actual = int(info.get(key))
        except (ValueError, TypeError):
            issues.append(f"info metadata {key} is not an integer: {info.get(key)}")
            continue
        if actual != expected:
            issues.append(
                f"info metadata mismatch for {key}: metadata={actual} computed={expected}"
            )
    return issues


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.input).expanduser().resolve()
    if not dataset_root.exists():
        raise SystemExit(f"Dataset root does not exist: {dataset_root}")
    data_root = dataset_root / "data"
    videos_root = dataset_root / "videos"
    meta_root = dataset_root / "meta"

    parquet_scan = scan_parquet_files(data_root)
    video_scan = scan_video_files(videos_root, args.video_workers)

    info, info_issues, info_path = load_info_metadata(meta_root)
    episodes_records, episodes_issues = load_jsonl_records(meta_root / "episodes.jsonl", "读取 episodes.jsonl")
    tasks_records, tasks_issues = load_jsonl_records(meta_root / "tasks.jsonl", "读取 tasks.jsonl")

    parquet_df = parquet_scan.dataframe
    video_df = video_scan.dataframe

    parquet_valid = parquet_df.dropna(subset=["episode"])
    frames_by_episode = parquet_valid.groupby("episode")["frames"].first()
    total_episodes = int(frames_by_episode.index.size)
    if not frames_by_episode.empty:
        frames_series = frames_by_episode.dropna().astype(int)
        total_frames = int(frames_series.sum()) if not frames_series.empty else 0
    else:
        total_frames = 0
    total_videos = int(video_df.shape[0])
    total_tasks = len(tasks_records) if tasks_records else None
    chunk_names = {
        chunk
        for chunk in parquet_valid["chunk"].dropna().unique().tolist()
        if isinstance(chunk, str)
    }
    total_chunks = len(chunk_names) if chunk_names else None

    summary_df = pd.DataFrame(
        [
            {
                "total_episodes": total_episodes,
                "total_frames": total_frames,
                "total_videos": total_videos,
                "total_tasks": total_tasks,
                "total_chunks": total_chunks,
                "info_source": str(info_path) if info_path else None,
            }
        ]
    )

    alignment_issues = verify_episode_video_alignment(parquet_df, video_df)
    episode_meta_issues = verify_episode_metadata(parquet_df, episodes_records)
    info_total_issues = verify_info_totals(info, total_episodes, total_frames, total_videos, total_tasks, total_chunks)

    all_issues: List[str] = []
    all_issues.extend(parquet_scan.issues)
    all_issues.extend(video_scan.issues)
    all_issues.extend(info_issues)
    all_issues.extend(episodes_issues)
    all_issues.extend(tasks_issues)
    all_issues.extend(alignment_issues)
    all_issues.extend(episode_meta_issues)
    all_issues.extend(info_total_issues)

    # print("\n=== Dataset Summary ===")
    # print(summary_df.to_string(index=False))

    # print("\n=== Parquet Frame Counts ===")
    # print(parquet_df.to_string(index=False))

    # print("\n=== Video Frame Counts ===")
    # print(video_df.to_string(index=False))

    if all_issues:
        print("\n=== Issues Detected ===")
        for issue in all_issues:
            print(f"- {issue}")
    else:
        print("\nNo consistency issues detected.")

    if args.export_dir:
        export_dir = Path(args.export_dir).expanduser().resolve()
        export_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = export_dir / "parquet_frame_counts.csv"
        video_path = export_dir / "video_frame_counts.csv"
        summary_path = export_dir / "dataset_summary.csv"
        parquet_df.to_csv(parquet_path, index=False)
        video_df.to_csv(video_path, index=False)
        summary_df.to_csv(summary_path, index=False)
        print(f"\nReports exported to {export_dir}")


if __name__ == "__main__":
    main()