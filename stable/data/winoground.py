import json
from pathlib import Path
from .common import Unit, image_path

def load(root, images=None):
    path = Path(root)
    if path.is_dir():
        path = path / "examples.jsonl"
    images = images or path.parent / "images"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    def filename(value):
        return value if Path(value).suffix else value + ".png"
    return [Unit(str(r["id"]), (image_path(images, filename(r["image_0"])), image_path(images, filename(r["image_1"]))),
                 (r["caption_0"], r["caption_1"]), True) for r in sorted(rows, key=lambda r: int(r["id"]))]
