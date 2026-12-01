#!/usr/bin/env python3
"""Convert one ONNX model to FP16 while preserving its FP32 I/O contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx

from deployment_paths import default_artifact_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=default_artifact_dir())
    parser.add_argument("--source-model", default="model.onnx")
    parser.add_argument("--output-model", default="model_fp16.onnx")
    parser.add_argument("--source-metadata", default="metadata.json")
    parser.add_argument("--output-metadata", default="metadata_fp16.json")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    artifact_dir = args.artifact_dir.resolve()
    source_model = artifact_dir / args.source_model
    output_model = artifact_dir / args.output_model
    source_metadata = artifact_dir / args.source_metadata
    output_metadata = artifact_dir / args.output_metadata
    if not source_model.is_file():
        raise FileNotFoundError(source_model)
    if not source_metadata.is_file():
        raise FileNotFoundError(source_metadata)
    if source_model == output_model:
        raise SystemExit("source and output model paths must differ")

    try:
        from onnxconverter_common import float16
    except ImportError as exc:
        raise SystemExit(
            "FP16 export requires onnxconverter-common>=1.16"
        ) from exc

    model = onnx.load(source_model)
    converted = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
    )
    temporary = output_model.with_suffix(output_model.suffix + ".tmp")
    onnx.save(converted, temporary)
    onnx.checker.check_model(onnx.load(temporary))
    temporary.replace(output_model)

    metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
    metadata.update(
        {
            "modelFile": output_model.name,
            "precision": "fp16_weights_and_internal_tensors",
            "ioPrecision": "fp32",
            "sourceModelFile": source_model.name,
            "sourceModelSha256": sha256(source_model),
            "modelSha256": sha256(output_model),
            "createdBy": "export_fp16_onnx.py",
        }
    )
    output_metadata.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"FP16 model:    {output_model}")
    print(f"Metadata:      {output_metadata}")
    print(f"Model SHA-256: {metadata['modelSha256']}")


if __name__ == "__main__":
    main()
