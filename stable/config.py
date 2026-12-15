import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen2_vl_7b", "llava1_5_7b")
BENCHMARKS = ("aro", "colorswap", "sugarcrepe", "winoground")


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def asset_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("An internal asset must stay inside this repository")
    return path


def load_config(model, benchmark):
    if model not in MODELS or benchmark not in BENCHMARKS:
        raise ValueError("Unsupported model or benchmark")
    m = read_json(ROOT / "configs/models" / f"{model}.json")
    b = read_json(ROOT / "configs/benchmarks" / f"{benchmark}.json")
    s = read_json(ROOT / "configs/scoring.json")
    return m, b, s
