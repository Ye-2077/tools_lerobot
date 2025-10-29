#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
from pathlib import Path

import h5py


def indent(level: int) -> str:
    return "    " * level


def print_root_info(f: h5py.File, file_path: Path):
    print(f"\n=== File: {file_path} ===")
    print("[Group] / (root)")


def level_of(name: str) -> int:
    # h5py.visititems 给出的 name 是相对路径（不以 / 开头）
    # name == '' 基本不会出现；a/b/c 的层级用斜杠数+1理解，这里直接用斜杠数即可当缩进层级
    return 0 if not name else name.count("/") + 1


def visit_and_print(name: str, obj, show_attrs: bool):
    lvl = level_of(name)

    if isinstance(obj, h5py.Group):
        print(f"{indent(lvl)}[Group] /{name}")
        if show_attrs and len(obj.attrs) > 0:
            for k, v in obj.attrs.items():
                print(f"{indent(lvl+1)}@{k} = {v}")
        return

    if isinstance(obj, h5py.Dataset):
        # 基本信息
        shape = obj.shape
        dtype = obj.dtype
        chunks = obj.chunks  # None 表示未分块
        compression = obj.compression  # 如 'gzip'、'lzf' 等或 None
        nbytes = getattr(obj, "nbytes", obj.size * obj.dtype.itemsize)

        print(f"{indent(lvl)}[Dataset] /{name}")
        print(f"{indent(lvl+1)}shape={shape}  dtype={dtype}  nbytes≈{nbytes}")
        print(f"{indent(lvl+1)}chunks={chunks}  compression={compression}")

        if show_attrs and len(obj.attrs) > 0:
            for k, v in obj.attrs.items():
                print(f"{indent(lvl+1)}@{k} = {v}")
        return

    # 其他类型（如外部/软链接）给个提示
    print(f"{indent(lvl)}[Other] /{name}  type={type(obj)}")


def inspect_one_file(file_path: Path, show_attrs: bool):
    try:
        with h5py.File(file_path, "r") as f:
            print_root_info(f, file_path)
            f.visititems(lambda name, obj: visit_and_print(name, obj, show_attrs))
    except (OSError, IOError) as e:
        print(f"!! 无法打开文件 {file_path}: {e}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="列出 HDF5 文件中的所有 Group 与 Dataset，并打印 Dataset 维度(shape)等信息。"
    )
    parser.add_argument("paths", nargs="+", help="HDF5 文件路径（可多个）")
    parser.add_argument(
        "--attrs",
        action="store_true",
        help="同时打印每个对象（Group/Dataset）的 attributes（如果有）",
    )
    args = parser.parse_args()

    for p in args.paths:
        inspect_one_file(Path(p), show_attrs=args.attrs)


if __name__ == "__main__":
    main()
