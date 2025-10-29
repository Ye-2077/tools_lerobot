#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import h5py

def main():
    ap = argparse.ArgumentParser(description="打印 HDF5 中 /action 的某一行（一个时间步）的值")
    ap.add_argument("h5", help="HDF5 文件路径")
    ap.add_argument("-t", "--t", type=int, default=0, help="时间步索引（默认 0）")
    args = ap.parse_args()

    with h5py.File(args.h5, "r") as f:
        action = f["/observations/qvel"]              # 你的结构是 /action，shape=(300,14)
        # qpos = f["/observations/qpos"]
        T, D = action.shape
        t = args.t % T                # 防越界
        np.set_printoptions(precision=4, suppress=True, linewidth=160)
        print(f"action shape={action.shape}, dtype={action.dtype}")
        print(f"action[{t}] =", action[t]) # 打印一整行（14 维向量）
        # 如果还想看个别维度，例如第 0 维、最后一维：
        # print("action[t, 0] =", a[t, 0], "action[t, -1] =", a[t, -1])

if __name__ == "__main__":
    main()
