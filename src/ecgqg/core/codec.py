"""Lead-input codec: how a LeadInput tensor is stored in shards (B5), and the exact pixels the
model sees at build time and at run time (ADR-026).

Section 3 (B5) stores the RGB channels as JPEG and the three overlay channels as PNG. JPEG is
lossy, so a model trained and calibrated on decoded shards would see slightly different
pixels from a raw render at run time, and the calibrated threshold would no longer describe
the live system exactly. The model input is therefore defined as the codec round trip of the
render: the shard writer stores encode(render), the trainer and scorer decode it, and the
runtime inspector (D4) feeds canonical(render) = decode(encode(render)). Both are
deterministic for a given OpenCV build, and canonical() is byte-identical to what a shard
decodes to (tested).

    RGB      JPEG, quality 95, 4:4:4 chroma (thin coloured traces survive)
    overlay  channels 3, 4, 5 as one 3-channel PNG (lossless)
"""

from __future__ import annotations

import cv2
import numpy as np

from ecgqg.contracts.versions import LEAD_INPUT_SHAPE

CODEC_VERSION = "1.0"
JPEG_QUALITY = 95
PNG_COMPRESSION = 3

_JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
_PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]


def encode(tensor: np.ndarray) -> tuple[bytes, bytes]:
    """(rgb.jpg bytes, ovl.png bytes) for one 6 x H x W uint8 lead-input tensor."""
    if tensor.dtype != np.uint8 or tensor.ndim != 3 or tensor.shape[0] != 6:
        raise ValueError(f"expected a 6 x H x W uint8 tensor, got {tensor.dtype} {tensor.shape}")
    rgb = np.ascontiguousarray(tensor[:3].transpose(1, 2, 0)[..., ::-1])        # RGB -> BGR for OpenCV
    ok1, jpg = cv2.imencode(".jpg", rgb, _JPEG_PARAMS)
    ovl = np.ascontiguousarray(tensor[3:6].transpose(1, 2, 0))                  # stored as-is, no colour meaning
    ok2, png = cv2.imencode(".png", ovl, _PNG_PARAMS)
    if not (ok1 and ok2):
        raise RuntimeError("lead-input encode failed")
    return jpg.tobytes(), png.tobytes()


def decode(rgb_jpg: bytes, ovl_png: bytes) -> np.ndarray:
    """The 6 x H x W uint8 tensor stored by encode()."""
    rgb = cv2.imdecode(np.frombuffer(rgb_jpg, np.uint8), cv2.IMREAD_COLOR)
    ovl = cv2.imdecode(np.frombuffer(ovl_png, np.uint8), cv2.IMREAD_UNCHANGED)
    if rgb is None or ovl is None or ovl.ndim != 3 or ovl.shape[2] != 3 or rgb.shape != ovl.shape:
        raise ValueError("lead-input decode failed")
    out = np.empty((6, *rgb.shape[:2]), np.uint8)
    out[:3] = rgb[..., ::-1].transpose(2, 0, 1)
    out[3:] = ovl.transpose(2, 0, 1)
    if out.shape != LEAD_INPUT_SHAPE:
        raise ValueError(f"decoded shape {out.shape} != {LEAD_INPUT_SHAPE}")
    return out


def canonical(tensor: np.ndarray) -> np.ndarray:
    """What the model sees for this render: exactly what a shard holding it decodes to."""
    return decode(*encode(tensor))
