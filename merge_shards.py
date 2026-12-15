#!/usr/bin/env python
"""Validate and merge deterministic evaluate.py shards."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from stable.config import BENCHMARKS, MODELS, load_config
from stable.data import load_units, resolve_data_paths
from stable.metrics import summarize


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(description="Merge completed STABLE evaluation shards")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    if args.num_shards < 2:
        parser.error("--num-shards must be at least 2")

    model_config, benchmark_config, scoring = load_config(args.model, args.benchmark)
    dataset_root, image_root = resolve_data_paths(args.benchmark, benchmark_config)
    units = load_units(args.benchmark, benchmark_config, dataset_root, image_root)
    unit_order = {unit.unit_id: index for index, unit in enumerate(units)}
    expected_contexts = ("S00", "S01", "S10", "S11") if units[0].matrix else ("correct", "incorrect")
    context_order = {name: index for index, name in enumerate(expected_contexts)}

    base = args.output_root / args.model / args.benchmark
    manifests, rows = [], []
    reference = None
    for index in range(args.num_shards):
        shard = base / f"shard_{index:02d}_of_{args.num_shards:02d}"
        manifest = read_json(shard / "manifest.json")
        if manifest.get("status") != "shard_complete":
            raise RuntimeError(f"Shard {index} is not complete: {manifest.get('status')}")
        if manifest.get("num_shards") != args.num_shards or manifest.get("shard_index") != index:
            raise RuntimeError(f"Shard identity mismatch: {shard}")
        identity = {
            "model_config": manifest["model_config"],
            "benchmark_config": manifest["benchmark_config"],
            "scoring": manifest["scoring"],
            "checkpoint": manifest["checkpoint"],
            "direction_sha256": manifest["direction_sha256"],
        }
        if reference is None:
            reference = identity
        elif identity != reference:
            raise RuntimeError(f"Protocol mismatch in shard {index}")
        with (shard / "context_rows.jsonl").open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
        manifests.append(manifest)

    seen = set()
    for row in rows:
        key = (row["unit_id"], row["context_id"])
        if key in seen:
            raise RuntimeError(f"Duplicate merged context: {key}")
        if row["unit_id"] not in unit_order or row["context_id"] not in context_order:
            raise RuntimeError(f"Unexpected merged context: {key}")
        seen.add(key)
    expected = {(unit.unit_id, context) for unit in units for context in expected_contexts}
    if seen != expected:
        missing = sorted(expected - seen)[:10]
        extra = sorted(seen - expected)[:10]
        raise RuntimeError(f"Merged context mismatch: missing={missing}, extra={extra}")
    rows.sort(key=lambda row: (unit_order[row["unit_id"]], context_order[row["context_id"]]))

    output = base / "merged"
    output.mkdir(parents=True, exist_ok=False)
    rows_path = output / "context_rows.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = summarize(rows, units[0].matrix)
    summary["status"] = "complete"
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    merged_manifest = {
        "status": "complete",
        "merged_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "benchmark": args.benchmark,
        "num_shards": args.num_shards,
        "samples": len(units),
        "contexts": len(rows),
        "context_rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "source_shards": [
            {
                "shard_index": manifest["shard_index"],
                "selected_samples": manifest["selected_samples"],
                "direction_sha256": manifest["direction_sha256"],
            }
            for manifest in manifests
        ],
        **reference,
    }
    (output / "manifest.json").write_text(json.dumps(merged_manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Merged shards into {output}")


if __name__ == "__main__":
    main()
