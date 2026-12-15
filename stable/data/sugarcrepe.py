from pathlib import Path
from .common import Unit, image_path
from ..config import read_json

def load(root, images):
    path = Path(root)
    if path.is_dir():
        path = path / "swap_att.json"
    if images is None:
        raise ValueError("Set image_root in configs/benchmarks/sugarcrepe.json")
    rows = read_json(path)
    return [Unit(f"swap_att_{key}", (image_path(images, row["filename"]),),
                 (row["caption"], row["negative_caption"])) for key, row in rows.items()]
