"""Validation of worker output and of the stored clip. No Houdini dependency."""

import hashlib
import numpy as np


def validate_result(data, result, limit_mm):
    """Reject incomplete or unsafe worker output before publishing anything."""
    points = data["P"]
    count, n, _ = points.shape
    for key, shape in (
        ("repaired", points.shape),
        ("mask", (count, n)),
        ("before", (count, n)),
        ("after", (count, n)),
        ("pairs", (count, 2)),
        ("new_self", (count,)),
    ):
        x = result.get(key)
        if not isinstance(x, np.ndarray) or x.shape != shape:
            raise ValueError(f"Expected {key} of shape {shape}")
        if key in ("pairs", "new_self"):
            if x.dtype.kind not in "iu" or (x < 0).any():
                raise ValueError(f"Invalid count: {key}")
        elif (
            x.dtype.kind != "f"
            or not np.isfinite(x).all()
            or np.any(np.abs(x) > np.finfo("f").max)
        ):
            raise ValueError(f"Invalid or non-finite values: {key}")
    if "log" not in result:
        raise ValueError("Missing report")
    allowed = np.clip(data["allow"], 0, 1)
    for i, t in enumerate(data["times"]):
        mask = result["mask"][i]
        x = result["repaired"][i].astype("f", copy=False)
        if (mask < 0).any() or (mask > allowed).any():
            raise ValueError(f"Mask exceeds permission at frame {t}")
        if not np.array_equal(x[mask == 0], points[i, mask == 0]):
            raise ValueError(f"Protected positions changed at frame {t}")
        if limit_mm > 0:
            delta = x.astype("d") - points[i]
            if np.any(np.linalg.norm(delta, axis=1) > limit_mm * 0.001):
                raise ValueError(f"Displacement exceeds limit at frame {t}")


def clip_digest(manifest_text, report_text):
    return hashlib.sha256(
        (manifest_text + "\0" + report_text).encode("utf8")
    ).hexdigest()


def fingerprint(*arrays):
    h = hashlib.blake2s(digest_size=16)
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode())
        if a.dtype.kind == "f":
            # Houdini can store a constant page of zeros without sign bits.
            # Do not round nonzero values or change the caller's arrays.
            a = np.where(a == 0, a.dtype.type(0), a)
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()
