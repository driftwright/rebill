"""Read Zstandard data without a third-party dependency.

rebill has no runtime dependencies, so compressed DeepSeek Harness logs are
decoded with whatever is already available: the standard library's
``compression.zstd`` (Python 3.14+), an installed ``zstandard`` or
``backports.zstd`` package, or the system ``libzstd`` through ``ctypes``.
All of them decode concatenated frames, the layout dsh writes (one frame for
the header, one per append batch).
"""

from __future__ import annotations

import ctypes
import ctypes.util
from collections.abc import Callable

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


class ZstdUnavailable(RuntimeError):
    """No Zstandard decoder is available in this Python or on this system."""


def _stdlib() -> Callable[[bytes], bytes] | None:
    try:
        from compression import zstd  # type: ignore[import-not-found]
    except ImportError:
        return None
    return zstd.decompress


def _package(name: str) -> Callable[[bytes], bytes] | None:
    try:
        module = __import__(name)
    except ImportError:
        return None
    if name == "zstandard":

        def decompress(data: bytes) -> bytes:
            reader = module.ZstdDecompressor().stream_reader(data, read_across_frames=True)
            return reader.read()

        return decompress
    return module.decompress


class _InBuffer(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class _OutBuffer(ctypes.Structure):
    _fields_ = [("dst", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def _libzstd() -> Callable[[bytes], bytes] | None:
    name = ctypes.util.find_library("zstd")
    if name is None:
        return None
    try:
        lib = ctypes.CDLL(name)
        lib.ZSTD_createDStream.restype = ctypes.c_void_p
        lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_decompressStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_OutBuffer),
            ctypes.POINTER(_InBuffer),
        ]
        lib.ZSTD_decompressStream.restype = ctypes.c_size_t
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
    except (OSError, AttributeError):
        return None

    def decompress(data: bytes) -> bytes:
        stream = lib.ZSTD_createDStream()
        lib.ZSTD_initDStream(stream)
        source = ctypes.create_string_buffer(data, len(data))
        in_buf = _InBuffer(ctypes.cast(source, ctypes.c_void_p), len(data), 0)
        chunk = ctypes.create_string_buffer(1 << 17)
        out = bytearray()
        try:
            while in_buf.pos < in_buf.size:
                out_buf = _OutBuffer(ctypes.cast(chunk, ctypes.c_void_p), len(chunk), 0)
                before = in_buf.pos
                code = lib.ZSTD_decompressStream(
                    stream, ctypes.byref(out_buf), ctypes.byref(in_buf)
                )
                out += chunk.raw[: out_buf.pos]
                # A torn last frame (a crash mid-append) stops here; what was
                # decoded before it is still good.
                if lib.ZSTD_isError(code) or (in_buf.pos == before and out_buf.pos == 0):
                    break
        finally:
            lib.ZSTD_freeDStream(stream)
        return bytes(out)

    return decompress


def decoder() -> Callable[[bytes], bytes]:
    for find in (
        _stdlib,
        lambda: _package("zstandard"),
        lambda: _package("backports.zstd"),
        _libzstd,
    ):
        found = find()
        if found is not None:
            return found
    raise ZstdUnavailable(
        "no Zstandard decoder found; install the 'zstandard' package, "
        "or set dsh's session compression to 'none'"
    )
