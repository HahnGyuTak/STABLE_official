from pathlib import Path
from .common import Unit

def load(root, images=None, split="test"):
    import pyarrow.parquet as pq
    if split not in {"train", "test"}:
        raise ValueError("ColorSwap split must be train or test")
    path = Path(root)
    paths = [path] if path.is_file() else sorted(path.glob(f"{split}-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"Expected ColorSwap {split}-*.parquet files in the downloaded ColorSwap snapshot")
    rows = []
    for path in paths:
        for row in pq.read_table(path).to_pylist():
            for name in ("image_1", "image_2"):
                image = row[name]
                if not image.get("bytes") and image.get("path"):
                    image["path"] = str(Path(images or path.parent) / image["path"])
            rows.append(row)
    return [Unit(str(r["id"]), (r["image_1"], r["image_2"]),
                 (r["caption_1"], r["caption_2"]), True) for r in sorted(rows, key=lambda r: int(r["id"]))]
