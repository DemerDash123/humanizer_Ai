"""Pick the local (Ollama) rewriting model that suits this computer.

The order comes from the Humanizer benchmark in docs/MODEL_SELECTION.md (quality judged on 50 rewrites per
model). On computers with less than 8 GB of RAM the smaller models go first: Windows, TextLens and a 4B
model together need more than 6 GB, and a model that does not fit is swapped to disk and becomes very slow.
"""
from __future__ import annotations

import ctypes
import os
import sys

RANKED = ("qwen3.5:4b", "qwen3.5:2b", "qwen2.5:3b", "phi4-mini")
RANKED_LOW_RAM = ("qwen2.5:3b", "qwen3.5:2b", "phi4-mini", "qwen3.5:4b")
LOW_RAM_GB = 8.0


def total_ram_gb() -> float | None:
    """Physical memory of this computer in GB, or None if it cannot be read."""
    try:
        if sys.platform == "win32":
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MemoryStatusEx()
            st.dwLength = ctypes.sizeof(MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return st.ullTotalPhys / 1024 ** 3
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    except (AttributeError, OSError, ValueError):
        return None


def _matches(installed: str, wanted: str) -> bool:
    """'qwen3.5:4b' matches qwen3.5:4b and qwen3.5:4b-q8_0; 'phi4-mini' matches phi4-mini:<any tag>."""
    base, _, tag = installed.partition(":")
    wbase, _, wtag = wanted.partition(":")
    if base != wbase:
        return False
    return not wtag or tag == wtag or tag.startswith(wtag + "-")


def choose_model(installed: list[str], configured: str, explicit: bool, ram_gb: float | None) -> str | None:
    """The model TextLens should use, or None to keep `configured`.

    installed  model names Ollama reports      configured  TEXTLENS_HUMANIZER_MODEL (or the default)
    explicit   the user set the model themselves: keep it whenever it is installed
    """
    names = [n for n in installed if "embed" not in n.lower()]
    if not names:
        return None
    if explicit and any(_matches(n, configured) for n in names):
        return None
    ranked = RANKED_LOW_RAM if ram_gb is not None and ram_gb < LOW_RAM_GB else RANKED
    for want in ranked:
        hit = next((n for n in names if _matches(n, want)), None)
        if hit:
            return None if hit == configured else hit
    if any(_matches(n, configured) for n in names):
        return None
    return next((n for n in names if "instruct" in n.lower()), names[0])
