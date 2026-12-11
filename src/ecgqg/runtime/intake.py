"""D2 Intake: accept or reject an input file before any model runs (design contract, section 3 D2).

    intake(path) -> InputImage | ImageFailure

Accepts JPEG, PNG and TIFF, recognised by their first bytes rather than the file name. Anything
else, and any file that does not decode, is rejected with UNREADABLE; an image under 1000 px on
its short side with LOW_RESOLUTION (the same rule B1 applied to the dataset). The image id is the
first 16 hex digits of the file's sha256, as everywhere else.
"""

from __future__ import annotations

from pathlib import Path

from ecgqg.build.index import MIN_SHORT_SIDE
from ecgqg.contracts import ImageFailure
from ecgqg.core.adapter import InputImage, image_id_of, load_image

_MAGIC = {b"\xff\xd8\xff": "jpeg", b"\x89PNG\r\n\x1a\n": "png", b"II*\x00": "tiff", b"MM\x00*": "tiff"}


def image_format(head: bytes) -> str | None:
    for magic, name in _MAGIC.items():
        if head.startswith(magic):
            return name
    return None


def intake(path: str | Path) -> InputImage | ImageFailure:
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
    except OSError as exc:
        return ImageFailure(image_id="0" * 16, reason="UNREADABLE", message=f"{path.name}: {exc}")
    if image_format(head) is None:
        try:
            iid = image_id_of(path.read_bytes())
        except OSError:
            iid = "0" * 16
        return ImageFailure(image_id=iid, reason="UNREADABLE",
                            message=f"{path.name}: not a JPEG, PNG or TIFF file")
    img = load_image(path)
    if isinstance(img, ImageFailure):
        return img
    h, w = img.rgb.shape[:2]
    if min(h, w) < MIN_SHORT_SIDE:
        return ImageFailure(image_id=img.image_id, reason="LOW_RESOLUTION",
                            message=f"{w}x{h} px; the short side must be at least {MIN_SHORT_SIDE} px")
    return img
