from importlib import import_module
from ..config import asset_path

def load_units(benchmark, config, root, images=None, limit=None):
    units = import_module(f"{__name__}.{benchmark}").load(root, images)
    ids = [u.unit_id for u in units]
    if len(ids) != len(set(ids)) or len(ids) != config["full_count"]:
        raise ValueError(f"Expected {config['full_count']} unique source units, got {len(ids)}")
    if config.get("heldout_ids"):
        heldout = set(asset_path(config["heldout_ids"]).read_text().splitlines())
        if not heldout.issubset(set(ids)):
            raise ValueError("Dataset does not contain all required held-out IDs")
        units = [u for u in units if u.unit_id in heldout]
    if len(units) != config["strict_heldout_count"]:
        raise ValueError("Unexpected held-out sample count")
    if limit is not None:
        if limit < 1:
            raise ValueError("--max-samples must be positive")
        units = units[:limit]
    return units


def load_calibration_units(benchmark, config, root, images=None, limit=None):
    """Use train or the exact complement of the shipped held-out IDs."""
    if benchmark not in {"aro", "colorswap", "sugarcrepe"}:
        raise ValueError("Winoground has no calibration split; use a ColorSwap direction")
    calibration = config["calibration"]
    loader = import_module(f"{__name__}.{benchmark}")
    units = loader.load(root, images, split="train") if benchmark == "colorswap" else loader.load(root, images)
    ids = [u.unit_id for u in units]
    expected = calibration["count"] if benchmark == "colorswap" else config["full_count"]
    if len(ids) != len(set(ids)) or len(ids) != expected:
        raise ValueError(f"Expected {expected} unique source units, got {len(ids)}")
    if benchmark != "colorswap":
        heldout = set(asset_path(config["heldout_ids"]).read_text().splitlines())
        if len(heldout) != config["strict_heldout_count"] or not heldout.issubset(set(ids)):
            raise ValueError("Held-out IDs do not match the calibration source")
        units = [u for u in units if u.unit_id not in heldout]
    if len(units) != calibration["count"]:
        raise ValueError("Unexpected calibration sample count")
    if limit is not None:
        if limit < 1:
            raise ValueError("--max-samples must be positive")
        units = units[:limit]
    return units


def resolve_data_paths(benchmark, config, calibration=False):
    """Fetch ColorSwap from HF; use configured local paths for other datasets."""
    from pathlib import Path
    from ..config import ROOT

    if benchmark == "colorswap":
        from huggingface_hub import snapshot_download
        split = "train" if calibration else "test"
        snapshot = snapshot_download(
            repo_id=config["hf_dataset_id"],
            repo_type="dataset",
            revision=config["hf_revision"],
            allow_patterns=[f"data/{split}-*.parquet"],
            max_workers=4,
        )
        return Path(snapshot) / "data", None

    config_name = f"configs/benchmarks/{benchmark}.json"
    value = config.get("dataset_path")
    if not value or not str(value).strip():
        raise ValueError(f"Download {benchmark} and set dataset_path in {config_name}")

    def local_path(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else ROOT / path

    root = local_path(value)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path from {config_name} does not exist: {root}")
    value = config.get("image_root")
    images = local_path(value) if value and str(value).strip() else None
    if images is not None and not images.is_dir():
        raise FileNotFoundError(f"Image directory from {config_name} does not exist: {images}")
    if benchmark == "sugarcrepe" and images is None:
        raise ValueError(f"Set image_root in {config_name}")
    return root, images
