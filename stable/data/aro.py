import hashlib
import json
from pathlib import Path
from .common import Unit, image_path
from ..config import ROOT, read_json

def load(root, images):
    path = Path(root)
    if path.is_dir():
        path = path / "visual_genome_attribution.json"
    rows = read_json(path)
    identities = [[str(r.get("image_id", "")), r["true_caption"], r["false_caption"]] for r in rows]
    digest = hashlib.sha256(json.dumps(identities, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    if digest != read_json(ROOT / "assets/manifest.json")["aro_identity_sha256"]:
        raise ValueError("ARO annotation order/content differs from the fixed held-out manifest")
    images = images or path.parent / "images"
    return [Unit(f"attribute_{i:05d}", (image_path(images, r.get("image_path", str(r["image_id"]) + ".jpg")),),
                 (r["true_caption"], r["false_caption"])) for i, r in enumerate(rows)]
