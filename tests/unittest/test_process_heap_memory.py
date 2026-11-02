"""覆盖 CPU 堆回收与 mmap 阈值的能力检测、缓存与故障隔离。"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mineru.model.runtime import memory


@pytest.fixture(autouse=True)
def isolate_allocator(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """隔离每个用例的 libc 缓存与平台，确保不会调用真实系统分配器。"""
    memory._get_glibc.cache_clear()
    memory.configure_process_heap.cache_clear()
    monkeypatch.setattr(memory, "sys", SimpleNamespace(platform="linux"))
    yield
    memory._get_glibc.cache_clear()
    memory.configure_process_heap.cache_clear()


@pytest.mark.parametrize("released", [0, 1])
def test_trim_caches_signature_and_reports_release(monkeypatch: pytest.MonkeyPatch, released: int) -> None:
    """只缓存正确 ABI 的底层函数，每次调用都报告实际回收结果。"""
    library = SimpleNamespace(malloc_trim=Mock(return_value=released), mallopt=Mock(return_value=1))
    load = Mock(return_value=library)
    monkeypatch.setattr(ctypes, "CDLL", load)
    monkeypatch.setattr(memory.gc, "collect", Mock(side_effect=AssertionError("must not collect")))
    assert memory.trim_process_heap() is bool(released)
    assert memory.trim_process_heap() is bool(released)
    load.assert_called_once_with(None)
    assert library.malloc_trim.argtypes == [ctypes.c_size_t]
    assert library.malloc_trim.restype is ctypes.c_int
    assert library.mallopt.argtypes == [ctypes.c_int, ctypes.c_int]
    assert library.malloc_trim.call_count == 2
    library.malloc_trim.assert_called_with(0)


def test_mmap_threshold_is_fixed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """固定阈值只设置一次，避免 glibc 动态上调后把页图留在堆内。"""
    library = SimpleNamespace(malloc_trim=Mock(return_value=1), mallopt=Mock(return_value=1))
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=library))
    assert memory.configure_process_heap() is True
    assert memory.configure_process_heap() is True
    library.mallopt.assert_called_once_with(-3, 1024 * 1024)


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_unsupported_platform_does_not_load_libc(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    """非 Linux 平台不会加载 libc。"""
    monkeypatch.setattr(memory, "sys", SimpleNamespace(platform=platform))
    load = Mock(side_effect=AssertionError("must not load libc"))
    monkeypatch.setattr(ctypes, "CDLL", load)
    assert memory.trim_process_heap() is False
    assert memory.configure_process_heap() is False
    load.assert_not_called()


@pytest.mark.parametrize("failure", ["load", "symbol", "call"])
def test_allocator_failures_are_optional(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """libc 加载、符号缺失和底层调用失败都返回空操作结果。"""
    library = SimpleNamespace()
    if failure == "call":
        library.malloc_trim = Mock(side_effect=RuntimeError("allocator failed"))
        library.mallopt = Mock(side_effect=RuntimeError("allocator failed"))
    load = Mock(side_effect=OSError("no libc")) if failure == "load" else Mock(return_value=library)
    monkeypatch.setattr(ctypes, "CDLL", load)
    assert memory.trim_process_heap() is False
    assert memory.trim_process_heap() is False
    assert memory.configure_process_heap() is False
    load.assert_called_once_with(None)


def test_import_does_not_touch_allocator_or_torch() -> None:
    """在干净解释器中验证导入无副作用，CPU 回收不加载 Torch。"""
    code = """
import os
import sys
before = dict(os.environ)
from mineru.model.runtime.memory import trim_process_heap
assert dict(os.environ) == before
trim_process_heap()
assert 'torch' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], env=dict(os.environ), capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
