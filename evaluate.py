#!/usr/bin/env python
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from stable.config import MODELS, BENCHMARKS, load_config


def main():
    p = argparse.ArgumentParser(description="STABLE evaluation")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    p.add_argument("--direction", type=Path, required=True, help="Calibration direction .pt file")
    p.add_argument("--checkpoint", help="Local checkpoint or Hugging Face model ID")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--max-samples", type=int, help="Smoke-test limit; output explicitly marked partial")
    p.add_argument("--num-shards", type=int, default=1,
                   help="Split the selected samples into deterministic interleaved shards")
    p.add_argument("--shard-index", type=int, default=0,
                   help="Zero-based shard index; requires --num-shards")
    p.add_argument("--cpu-threads", type=int, default=1)
    args = p.parse_args()
    if args.cpu_threads < 1 or (args.max_samples is not None and args.max_samples < 1):
        p.error("--cpu-threads and --max-samples must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        p.error("--num-shards must be positive and --shard-index must be in [0, num-shards)")
    path = args.direction.expanduser()
    if not path.is_file():
        p.error(f"Direction file does not exist: {path}")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.cpu_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from tqdm import tqdm
    from stable.data import load_units, resolve_data_paths
    from stable.data.common import contexts
    from stable.metrics import summarize
    from stable.model_adapters import load_model
    from stable.parser import BindingParser
    from stable.steering import STABLE
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    direction = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.is_tensor(direction) or direction.ndim != 1 or not bool(torch.isfinite(direction).all()):
        raise ValueError("--direction must contain a finite one-dimensional tensor")
    m, b, scoring = load_config(args.model, args.benchmark)
    dataset_root, image_root = resolve_data_paths(args.benchmark, b)
    selected_units = load_units(args.benchmark, b, dataset_root, image_root, args.max_samples)
    selected_samples = len(selected_units)
    units = selected_units[args.shard_index::args.num_shards]
    if not units:
        p.error("The selected shard contains no samples")
    output = args.output_root / args.model / args.benchmark
    if args.num_shards > 1:
        output = output / f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}"
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                "model_config": m, "benchmark_config": b, "scoring": scoring,
                "checkpoint": args.checkpoint or m["checkpoint"],
                "direction_path": str(path.resolve()),
                "direction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "dataset_root": str(dataset_root), "image_root": str(image_root) if image_root else None,
                "expected_samples": b["strict_heldout_count"],
                "selected_samples_before_sharding": selected_samples,
                "selected_samples": len(units),
                "num_shards": args.num_shards, "shard_index": args.shard_index,
                "shard_policy": "selected_unit_index_modulo_num_shards",
                "preprocessing": "RGB -> Pillow resize(94,94) -> checkpoint processor",
                "versions": {key: importlib.metadata.version(key) for key in ("torch", "transformers", "stanza", "Pillow")}}
    def save_manifest():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    save_manifest()
    engine = None
    rows = []
    try:
        backend = load_model(m, args.checkpoint, args.device)
        engine = STABLE(backend, BindingParser(), direction, scoring)
        with (output / "context_rows.jsonl").open("w", encoding="utf-8") as f:
            for unit in tqdm(units, desc=f"{args.model} {args.benchmark}"):
                for context_id, image, caption in contexts(unit):
                    row = {"unit_id": unit.unit_id, "context_id": context_id, **engine.score(image, caption)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    rows.append(row)
        summary = summarize(rows, units[0].matrix)
        if args.num_shards > 1:
            summary["status"] = "shard_complete"
        else:
            summary["status"] = "complete" if len(units) == b["strict_heldout_count"] else "partial_complete"
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        manifest["status"] = summary["status"]
        print(json.dumps(summary, indent=2))
        print(f"Saved to {output}")
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        if engine is not None:
            engine.close()
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_manifest()


if __name__ == "__main__":
    main()
