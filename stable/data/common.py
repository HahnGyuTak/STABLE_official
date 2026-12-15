from dataclasses import dataclass
import io
from pathlib import Path
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

@dataclass
class Unit:
    unit_id: str
    images: tuple
    captions: tuple
    matrix: bool = False

def open_image(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            with Image.open(io.BytesIO(value["bytes"])) as im:
                return im.convert("RGB")
        value = value["path"]
    with Image.open(value) as im:
        return im.convert("RGB")

def contexts(unit):
    # Resize original RGB images before checkpoint preprocessing.
    images = [open_image(value).resize((94, 94)) for value in unit.images]
    if unit.matrix:
        for i, image in enumerate(images):
            for j, caption in enumerate(unit.captions):
                yield f"S{i}{j}", image, caption
    else:
        for name, caption in zip(("correct", "incorrect"), unit.captions):
            yield name, images[0], caption

def image_path(root, name):
    name = Path(str(name)).name
    root = Path(root)
    candidates = [root / name]
    if name.isdigit():
        candidates += [root / (name + ext) for ext in (".jpg", ".png")]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Image {name!r} not found under {root}")
