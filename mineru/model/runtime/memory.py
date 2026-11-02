# Copyright (c) Opendatalab. All rights reserved.
"""模型推理显存探测与缓存释放。"""

from __future__ import annotations

import gc
import os
import sys
from functools import lru_cache
from typing import Any

from loguru import logger

from .device import PROBE_TORCH_DEVICE_APIS


# glibc mallopt 参数号：M_MMAP_THRESHOLD。
_M_MMAP_THRESHOLD = -3
# 页图、数组等大块缓冲直接使用 mmap，释放时立即归还系统，不在堆中形成碎片。
_MMAP_THRESHOLD_BYTES = 1024 * 1024


@lru_cache(maxsize=1)
def _get_glibc() -> Any | None:
    """首次使用时解析并缓存 glibc 分配器函数，非 glibc 平台缓存空结果。"""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        libc.malloc_trim.argtypes = [ctypes.c_size_t]
        libc.malloc_trim.restype = ctypes.c_int
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        return libc
    except Exception:
        return None


@lru_cache(maxsize=1)
def configure_process_heap() -> bool:
    """固定 glibc mmap 阈值，关闭其随大块释放而上调的动态阈值。

    动态阈值会让后续窗口的页图落入堆内，释放后无法归还系统，进程 RSS 停在历史峰值。
    """
    libc = _get_glibc()
    if libc is None:
        return False
    try:
        return bool(libc.mallopt(_M_MMAP_THRESHOLD, _MMAP_THRESHOLD_BYTES))
    except Exception:
        return False


def trim_process_heap() -> bool:
    """尽力归还当前 Linux 进程的空闲堆页，不加载模型或执行垃圾回收。"""
    libc = _get_glibc()
    if libc is None:
        return False
    try:
        return bool(libc.malloc_trim(0))
    except Exception:
        # 回收失败不得覆盖解析或资源关闭阶段的原始异常。
        return False


def _optional_torch() -> tuple[Any | None, Any | None]:
    """惰性加载 torch 与可选 NPU 扩展，避免公共门面触发重依赖。"""
    try:
        import torch
    except ImportError:
        return None, None
    try:
        import torch_npu
    except ImportError:
        torch_npu = None
    return torch, torch_npu


def clean_memory(device: str = "cuda") -> None:
    """释放指定模型设备的框架缓存并执行 Python 垃圾回收。"""
    if str(device).startswith("cpu"):
        gc.collect()
        return
    torch, torch_npu = _optional_torch()
    if torch is None:
        gc.collect()
        return

    device_name = str(device)
    if device_name.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device_name.startswith("npu") and torch_npu is not None and torch_npu.npu.is_available():
        torch_npu.npu.empty_cache()
    elif device_name.startswith("mps"):
        torch.mps.empty_cache()
    else:
        for accelerator_name in PROBE_TORCH_DEVICE_APIS:
            if not device_name.startswith(accelerator_name):
                continue
            accelerator = getattr(torch, accelerator_name, None)
            if accelerator is not None and accelerator.is_available():
                accelerator.empty_cache()
            break
    gc.collect()


def get_vram(device: str) -> int:
    """返回指定设备的整数 GB 显存，无法探测时保守返回一。"""
    configured_vram = os.getenv("MINERU_VIRTUAL_VRAM_SIZE")
    if configured_vram is not None:
        try:
            total_memory = int(configured_vram)
            if total_memory > 0:
                return total_memory
            logger.warning(
                f"MINERU_VIRTUAL_VRAM_SIZE value '{configured_vram}' is not positive, falling back to auto-detection"
            )
        except ValueError:
            logger.warning(
                f"MINERU_VIRTUAL_VRAM_SIZE value '{configured_vram}' is not a valid integer, falling back to auto-detection"
            )

    if str(device).startswith("cpu"):
        return 1
    torch, torch_npu = _optional_torch()
    if torch is None:
        return 1

    device_name = str(device)
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.get_device_properties(device).total_memory / (1024**3))
    if device_name.startswith("npu") and torch_npu is not None and torch_npu.npu.is_available():
        return round(torch_npu.npu.get_device_properties(device).total_memory / (1024**3))
    for accelerator_name in PROBE_TORCH_DEVICE_APIS:
        if not device_name.startswith(accelerator_name):
            continue
        accelerator = getattr(torch, accelerator_name, None)
        if accelerator is not None and accelerator.is_available():
            return round(accelerator.get_device_properties(device).total_memory / (1024**3))
    return 1


__all__ = ["clean_memory", "configure_process_heap", "get_vram", "trim_process_heap"]
