#!/usr/bin/env python3
# downsample_hdf5_dir.py
import argparse
import sys
import traceback
from pathlib import Path
import numpy as np
import h5py

def copy_attrs(src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = v

def create_like(out_group, name, in_ds, shape):
    kwargs = {}
    if in_ds.chunks is not None:
        chunks = list(in_ds.chunks)
        if len(chunks) >= 1:
            chunks[0] = min(chunks[0], shape[0])
        kwargs["chunks"] = tuple(chunks)
    if in_ds.compression is not None:
        kwargs["compression"] = in_ds.compression
    if getattr(in_ds, "compression_opts", None) is not None:
        kwargs["compression_opts"] = in_ds.compression_opts
    for key in ("shuffle", "fletcher32", "scaleoffset"):
        val = getattr(in_ds, key, None)
        if isinstance(val, (bool, int)) and val:
            kwargs[key] = val
    out_ds = out_group.create_dataset(name, shape=shape, dtype=in_ds.dtype, **kwargs)
    copy_attrs(in_ds, out_ds)
    return out_ds

def downsample_group(in_group, out_group, indices, T, mode, stride):
    for name, item in in_group.items():
        if isinstance(item, h5py.Group):
            g_out = out_group.create_group(name)
            copy_attrs(item, g_out)
            downsample_group(item, g_out, indices, T, mode, stride)
        elif isinstance(item, h5py.Dataset):
            ds = item
            if ds.ndim >= 1 and ds.shape[0] == T:
                new_len = len(indices)
                new_shape = (new_len,) + ds.shape[1:]
                out_ds = create_like(out_group, name, ds, new_shape)
                if mode == "pick":
                    out_ds[...] = ds[indices, ...]
                elif mode == "mean":
                    if not np.issubdtype(ds.dtype, np.floating):
                        raise TypeError(f"Dataset '{ds.name}' dtype={ds.dtype}，mean 模式仅支持浮点。")
                    for i, s in enumerate(indices):
                        e = min(s + stride, T)
                        out_ds[i] = ds[s:e].mean(axis=0)
                else:
                    raise ValueError(f"未知 mode: {mode}")
            else:
                out_ds = create_like(out_group, name, ds, ds.shape)
                out_ds[...] = ds[...]
        else:
            # 其他对象类型（软/硬链接等）按需扩展
            pass

def downsample_file(src_path: Path, out_path: Path, source_hz: int, target_hz: int,
                    mode: str, keep_last: bool):
    stride = source_hz // target_hz
    with h5py.File(src_path, "r") as fin, h5py.File(out_path, "w") as fout:
        copy_attrs(fin, fout)
        if "action" not in fin:
            raise RuntimeError(f"{src_path.name}: 未找到 /action 数据集用于推断时间长度 T")
        T = fin["/action"].shape[0]

        if source_hz % target_hz != 0:
            raise RuntimeError(f"{src_path.name}: {source_hz}Hz → {target_hz}Hz 不是整数倍关系")
        indices = np.arange(0, T, stride, dtype=np.int64)
        if keep_last and indices[-1] != T - 1:
            indices = np.concatenate([indices, [T - 1]])

        downsample_group(fin, fout, indices, T, mode, stride)
        fout.attrs["downsampled_from_hz"] = source_hz
        fout.attrs["downsampled_to_hz"] = target_hz
        fout.attrs["downsample_indices_preview"] = indices[:10]

def main():
    ap = argparse.ArgumentParser(description="批量将文件夹内的 HDF5 从 source_hz 下采样到 target_hz，并输出到同级子目录 10hz/")
    ap.add_argument("input_dir", type=str, help="输入文件夹（包含 .h5/.hdf5）")
    ap.add_argument("--source_hz", type=int, default=30)
    ap.add_argument("--target_hz", type=int, default=10)
    ap.add_argument("--mode", choices=["pick", "mean"], default="pick",
                    help="pick=每窗口取首帧；mean=窗口平均（仅浮点）")
    ap.add_argument("--keep_last", action="store_true", help="长度非整除时保留最后一帧")
    ap.add_argument("--pattern", type=str, default="*.h*5", help="文件通配（默认 *.h*5 匹配 .h5/.hdf5）")
    args = ap.parse_args()

    in_dir = Path(args.input_dir).resolve()
    if not in_dir.is_dir():
        print(f"[错误] {in_dir} 不是文件夹", file=sys.stderr)
        sys.exit(1)

    out_dir = in_dir / "10hz"
    out_dir.mkdir(exist_ok=True)

    files = sorted([p for p in in_dir.glob(args.pattern) if p.is_file() and p.parent == in_dir])
    if not files:
        print(f"[提示] 在 {in_dir} 下未找到匹配 {args.pattern} 的文件。", file=sys.stderr)
        sys.exit(0)

    print(f"[信息] 输入目录: {in_dir}")
    print(f"[信息] 输出目录: {out_dir}")
    print(f"[信息] 文件数: {len(files)} | 模式: {args.mode} | {args.source_hz}Hz→{args.target_hz}Hz")

    ok, fail = 0, 0
    for src in files:
        if src.parent.name == "10hz":
            # 避免对 10hz 目录中的文件再次处理（虽然默认不会扫描子目录）
            continue
        dst = out_dir / src.name  # 保持原文件名
        try:
            print(f"  - 处理 {src.name} → {dst.name}")
            downsample_file(src, dst, args.source_hz, args.target_hz, args.mode, args.keep_last)
            ok += 1
        except Exception as e:
            print(f"[失败] {src.name}: {e}", file=sys.stderr)
            traceback.print_exc(limit=1)
            fail += 1

    print(f"[完成] 成功 {ok} 个，失败 {fail} 个。输出已保存到 {out_dir}")

if __name__ == "__main__":
    main()



# python downsample_h5.py /path/to/folder --source_hz 30 --target_hz 10
# 可选：
# --mode mean      # 对浮点量做窗口平均（图像/uint8不要用）
# --keep_last      # 长度非整除时保留最后一帧
# --pattern "*.h5" # 只处理特定通配

# python tools/hdf5/downsample_h5.py /mnt/pi0_datasets/aloha/version_2/muti_obj_single_plate/pick_carrot_and_put_in_plate --source_hz 30 --target_hz 10
# python tools/hdf5/downsample_h5.py /mnt/pi0_datasets/aloha/version_2/muti_obj_single_plate/pick_pepper_and_put_in_plate --source_hz 30 --target_hz 10