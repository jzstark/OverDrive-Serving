"""Artifact store（spec §5.4）。

大对象（tensor、相似度向量、完整激活、L3 输出）不进 payload JSON，写
``artifacts/<kind>/<content_hash>.<ext>``：**先写临时文件、校验后原子 rename**，
因此不存在半截文件；同内容天然去重。

run 结束时由 core 侧 :func:`avh.artifacts.verify` 校验全部引用、孤儿文件与 checksum；
缺失 artifact 使依赖该数据的指标 invalid。
"""

import hashlib
import io
import os

CHUNK = 1 << 20


def _serialize(data, fmt):
    """返回 (bytes, format, ext, dtype, shape)。"""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data), fmt or "bin", fmt or "bin", None, None
    if hasattr(data, "dtype") and hasattr(data, "shape"):  # numpy，不硬依赖
        import numpy as np

        buf = io.BytesIO()
        np.save(buf, data, allow_pickle=False)
        return buf.getvalue(), "npy", "npy", str(data.dtype), list(data.shape)
    raise TypeError(
        "artifact 只接受 bytes 或 numpy array，收到 %s；其他类型请自行序列化"
        % type(data).__name__
    )


def write_artifact(root, kind, data, metadata=None, *, fmt=None, compression=None):
    """落盘一个 artifact，返回可直接进 ``artifact_ref`` payload 的 ref dict。"""
    blob, fmt, ext, dtype, shape = _serialize(data, fmt)
    digest = hashlib.sha256(blob).hexdigest()
    rel = os.path.join("artifacts", kind, "%s.%s" % (digest, ext))
    final = os.path.join(root, rel)
    os.makedirs(os.path.dirname(final), exist_ok=True)

    if not os.path.exists(final):  # 内容寻址：同内容不重复写
        tmp = final + ".tmp-%d" % os.getpid()
        with open(tmp, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        if hashlib.sha256(open(tmp, "rb").read()).hexdigest() != digest:
            os.unlink(tmp)
            raise IOError("artifact 落盘后校验不一致：%s" % rel)
        os.rename(tmp, final)  # 同文件系统内 rename 是原子的

    ref = {
        "relative_path": rel,
        "content_hash": digest,
        "byte_size": len(blob),
        "format": fmt,
        "dtype": dtype,
        "shape": shape,
        "compression": compression,
        "kind": kind,
    }
    if metadata:
        ref["metadata"] = metadata
    return ref


def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()
