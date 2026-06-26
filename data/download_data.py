# -*- coding: utf-8 -*-
"""
真实数据下载脚本

从公开来源下载 CWRU 轴承数据和 NASA C-MAPSS 发动机数据到本地 data/ 目录。
- 带超时与多次重试
- C-MAPSS 支持多镜像自动切换
- 已存在且文件有效（>10KB）则跳过，避免重复下载

用法：
    python data/download_data.py
"""

import os
import sys
import time
import urllib.request

# 允许以 `python data/download_data.py` 或作为包导入两种方式运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

# 伪装常见浏览器 UA，避免部分服务器拒绝默认 urllib UA
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
MIN_VALID_BYTES = 10 * 1024  # 小于 10KB 视为下载失败


def _download_one(url, dst, retries=3, timeout=30):
    """下载单个文件，带重试。返回 True 表示成功。"""
    # 已存在且大小合理则跳过
    if os.path.exists(dst) and os.path.getsize(dst) >= MIN_VALID_BYTES:
        print(f"[skip] 已存在: {os.path.basename(dst)} "
              f"({os.path.getsize(dst) // 1024} KB)")
        return True

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) < MIN_VALID_BYTES:
                raise IOError(f"文件过小({len(data)} bytes)，疑似无效")
            with open(dst, "wb") as f:
                f.write(data)
            print(f"[ok]   下载完成: {os.path.basename(dst)} "
                  f"({len(data) // 1024} KB)")
            return True
        except Exception as e:
            print(f"[warn] 第 {attempt}/{retries} 次失败: "
                  f"{os.path.basename(dst)} -> {e}")
            time.sleep(2 * attempt)
    return False


def download_cwru():
    """下载 CWRU 轴承振动数据（10 个 .mat 文件）。"""
    print("\n=== 下载 CWRU 轴承数据集 ===")
    os.makedirs(config.CWRU_DIR, exist_ok=True)
    ok, fail = 0, 0
    for file_id, label in config.CWRU_FILES.items():
        url = f"{config.CWRU_BASE_URL}/{file_id}.mat"
        dst = os.path.join(config.CWRU_DIR, f"{file_id}.mat")
        if _download_one(url, dst):
            ok += 1
        else:
            fail += 1
            print(f"[error] CWRU {file_id}.mat ({label}) 下载失败")
    print(f"CWRU 完成: 成功 {ok}, 失败 {fail}")
    return fail == 0


def download_cmapss():
    """下载 NASA C-MAPSS 发动机数据（多镜像兜底）。"""
    print("\n=== 下载 NASA C-MAPSS 发动机数据集 ===")
    os.makedirs(config.CMAPSS_DIR, exist_ok=True)
    ok, fail = 0, 0
    for fname in config.CMAPSS_FILES:
        dst = os.path.join(config.CMAPSS_DIR, fname)
        if os.path.exists(dst) and os.path.getsize(dst) >= MIN_VALID_BYTES:
            print(f"[skip] 已存在: {fname} "
                  f"({os.path.getsize(dst) // 1024} KB)")
            ok += 1
            continue
        # 依次尝试每个镜像
        success = False
        for mirror in config.CMAPSS_MIRRORS:
            url = f"{mirror}/{fname}"
            print(f"[try]  镜像: {mirror.split('/')[3]} -> {fname}")
            if _download_one(url, dst):
                success = True
                break
        if success:
            ok += 1
        else:
            fail += 1
            print(f"[error] C-MAPSS {fname} 所有镜像均失败")
    print(f"C-MAPSS 完成: 成功 {ok}, 失败 {fail}")
    return fail == 0


def main():
    print("开始下载真实公开数据集（CWRU + C-MAPSS）...")
    cwru_ok = download_cwru()
    cmapss_ok = download_cmapss()
    print("\n=== 下载结果汇总 ===")
    print(f"CWRU 轴承数据: {'全部成功' if cwru_ok else '存在失败'}")
    print(f"C-MAPSS 发动机数据: {'全部成功' if cmapss_ok else '存在失败'}")
    if not (cwru_ok and cmapss_ok):
        print("[error] 部分数据下载失败，请检查网络后重试。")
        sys.exit(1)
    print("全部数据下载完成。")


if __name__ == "__main__":
    main()
