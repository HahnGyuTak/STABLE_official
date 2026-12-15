#!/usr/bin/env python
"""Generate a new CommonCorr direction without replacing bundled assets."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from stable.config import MODELS, ROOT, load_config


def main():
    p = argparse.ArgumentParser(description="STABLE offline calibration and direction extraction")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--benchmark", choices=("aro", "colorswap", "sugarcrepe"), required=True)
    p.add_argument("--checkpoint", help="Local checkpoint or Hugging Face model ID")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-root", type=Path, default=Path("artifacts/calibration"))
    p.add_argument("--max-samples", type=int, help="Smoke subset; its direction is not accepted for full evaluation")
    p.add_argument("--cpu-threads", type=int, default=1)
    args = p.parse_args()
    if args.cpu_threads < 1 or (args.max_samples is not None and args.max_samples < 1):
        p.error("--cpu-threads and --max-samples must be positive")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.cpu_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from tqdm import tqdm
    from stable.calibration import CalibrationCapture, sample_direction, global_direction
    from stable.data import load_calibration_units, resolve_data_paths
    from stable.data.common import contexts
    from stable.model_adapters import load_model
    from stable.parser import BindingParser
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    m, b, scoring = load_config(args.model, args.benchmark)
    dataset_root, image_root = resolve_data_paths(args.benchmark, b, calibration=True)
    units = load_calibration_units(args.benchmark, b, dataset_root, image_root, args.max_samples)
    output = args.output_root / args.model / args.benchmark
    output.mkdir(parents=True, exist_ok=False)
    ids = [u.unit_id for u in units]
    manifest = {
        "format_version": 1, "purpose": "calibration", "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "benchmark": args.benchmark,
        "model_config": m, "benchmark_config": b, "scoring": scoring,
        "checkpoint": args.checkpoint or m["checkpoint"],
        "dataset_root": str(dataset_root),
        "image_root": str(image_root) if image_root else None,
        "expected_samples": b["calibration"]["count"], "selected_samples": len(units),
        "unit_ids": ids, "unit_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "token_mapping_sha256": hashlib.sha256((ROOT / "stable/token_mapping.py").read_bytes()).hexdigest(),
        "preprocessing": "RGB -> Pillow resize(94,94) -> checkpoint processor",
        "pseudo_label_rule": "syntax_mcBC_agreement", "caption_label_used": False,
        "normalization_before_mean": False, "direction_source": "new_calibration",
        "reproduction_validated": False,
        "versions": {key: importlib.metadata.version(key) for key in ("torch", "transformers", "stanza", "Pillow")},
    }
    def save_manifest():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    def write_row(handle, row):
        handle.write(json.dumps(row) + "\n")
        handle.flush()
    save_manifest()
    engine = None
    sample_values = []
    processed, total_positive, total_negative = 0, 0, 0
    try:
        backend = load_model(m, args.checkpoint, args.device)
        engine = CalibrationCapture(backend, BindingParser(), scoring)
        with (output / "pseudo_pair_rows.jsonl").open("w", encoding="utf-8") as pairs_file, \
             (output / "calibration_context_rows.jsonl").open("w", encoding="utf-8") as context_file, \
             (output / "sample_rows.jsonl").open("w", encoding="utf-8") as sample_file:
            for unit in tqdm(units, desc=f"{args.model} {args.benchmark} calibration"):
                manifest["current_unit_id"] = unit.unit_id
                positive, negative = [], []
                for context_id, image, caption in contexts(unit):
                    rows, metadata = engine.context(image, caption)
                    identity = {"benchmark": args.benchmark, "unit_id": unit.unit_id, "context_id": context_id}
                    write_row(context_file, {**identity, **metadata})
                    for row in rows:
                        feature = row.pop("feature")
                        (positive if row["pseudo_label"] else negative).append(feature)
                        write_row(pairs_file, {**identity, **row, "caption_label_used": False,
                                             "pseudo_label_rule": "syntax_mcBC_agreement",
                                             "evidence_map": "commoncorr", "evidence_aggregation": "score_mean"})
                eligible = bool(positive and negative)
                counts = {"benchmark": args.benchmark, "unit_id": unit.unit_id,
                          "num_positive": len(positive), "num_negative": len(negative)}
                if eligible:
                    sample_values.append({**counts, "direction": sample_direction(positive, negative)})
                write_row(sample_file, {**counts, "eligible": eligible,
                                       "reason": "both_pseudo_classes" if eligible else "missing_pseudo_class"})
                processed += 1
                total_positive += len(positive)
                total_negative += len(negative)
        direction = global_direction([row["direction"].float() for row in sample_values])
        if direction.shape != (backend.hidden_size,) or not bool(torch.isfinite(direction).all()):
            raise RuntimeError("Invalid global direction")
        name = f"{args.benchmark}_image_only_L{m['direction_steering_layer']}.pt"
        path = output / name
        torch.save(direction, path)
        manifest["direction"] = {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "shape": list(direction.shape), "norm": float(direction.norm())}
        manifest["status"] = "complete" if len(units) == b["calibration"]["count"] else "partial_complete"
        print(json.dumps({"status": manifest["status"], "samples": processed,
                          "eligible_samples": len(sample_values), "direction": str(path)}, indent=2))
        print(f"Use with evaluate.py: --direction {path}")
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        if engine is not None:
            engine.close()
        torch.save(sample_values, output / "sample_directions.pt")
        manifest.update({"processed_samples": processed, "eligible_samples": len(sample_values),
                         "num_positive_pairs": total_positive, "num_negative_pairs": total_negative,
                         "caption_forwards": engine.caption_forwards if engine else 0,
                         "pair_forwards": engine.pair_forwards if engine else 0,
                         "finished_at": datetime.now(timezone.utc).isoformat()})
        save_manifest()


if __name__ == "__main__":
    main()
