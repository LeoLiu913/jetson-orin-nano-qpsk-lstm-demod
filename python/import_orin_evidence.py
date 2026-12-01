#!/usr/bin/env python3
"""Verify, safely extract, and summarize an Orin evidence archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_PROVIDERS = {
    "CPUExecutionProvider",
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--checksum",
        type=Path,
        help="SHA-256 sidecar; defaults to <archive>.sha256",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT
        / "baseband_deployment/artifacts/orin_returned_evidence",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_digest(path: Path, archive: Path) -> str:
    fields = path.read_text(encoding="ascii").strip().split()
    if len(fields) != 2:
        raise ValueError(f"malformed SHA-256 sidecar: {path}")
    digest, filename = fields
    if filename.lstrip("*") != archive.name:
        raise ValueError(
            f"checksum names {filename!r}, but archive is {archive.name!r}"
        )
    if len(digest) != 64:
        raise ValueError(f"malformed SHA-256 digest in {path}")
    return digest.lower()


def safe_members(handle: tarfile.TarFile, destination: Path):
    root = destination.resolve()
    for member in handle.getmembers():
        target = (destination / member.name).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"archive path escapes output directory: {member.name}")
        if member.issym() or member.islnk():
            raise ValueError(f"archive contains a link: {member.name}")
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"archive contains a special file: {member.name}")
        yield member


def one_file(root: Path, name: str, *, required: bool = True) -> Path | None:
    candidates = list(root.rglob(name))
    if len(candidates) == 1:
        return candidates[0]
    if required:
        raise FileNotFoundError(
            f"expected exactly one {name} below {root}, found {len(candidates)}"
        )
    return None


def read_json(path: Path | None) -> dict | None:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    archive = args.archive.resolve()
    checksum = (
        args.checksum.resolve()
        if args.checksum is not None
        else Path(str(archive) + ".sha256")
    )
    if not archive.is_file():
        raise SystemExit(f"archive not found: {archive}")
    if not checksum.is_file():
        raise SystemExit(f"checksum not found: {checksum}")
    expected = expected_digest(checksum, archive)
    observed = sha256(archive)
    if observed != expected:
        raise SystemExit(
            f"archive SHA-256 mismatch: expected {expected}, observed {observed}"
        )

    run_name = archive.name
    if run_name.endswith(".tar.gz"):
        run_name = run_name[:-7]
    output_root = args.output_root.resolve()
    destination = output_root / run_name
    if destination.exists():
        raise SystemExit(f"refusing to overwrite existing import: {destination}")
    destination.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(destination, members=safe_members(handle, destination))

    manifest = read_json(one_file(destination, "manifest_check.json"))
    environment = read_json(one_file(destination, "environment.json"))
    metadata = read_json(one_file(destination, "run_metadata.json"))
    acceptance = read_json(
        one_file(destination, "professor_acceptance_summary.json")
    )
    benchmark = read_json(
        one_file(destination, "provider_benchmark.json", required=False)
    )

    machine = str((environment or {}).get("machine", ""))
    requested_providers = set(
        (benchmark or {}).get(
            "requested_providers",
            (acceptance or {})
            .get("latency_benchmark_protocol", {})
            .get("providers", []),
        )
    )
    gates = {
        "archive_sha256_matches": observed == expected,
        "bundle_manifest_was_valid": bool((manifest or {}).get("ok", False)),
        "acceptance_process_succeeded": (
            (metadata or {}).get("acceptance_return_code") == 0
        ),
        "correctness_gates_passed": bool(
            (acceptance or {})
            .get("acceptance", {})
            .get("all_correctness_gates_passed", False)
        ),
        "host_is_aarch64": machine == "aarch64",
        "all_target_providers_measured": EXPECTED_PROVIDERS.issubset(
            requested_providers
        ),
        "fixed_and_acceleration_benchmarks_complete": bool(
            (acceptance or {})
            .get("latency_benchmark_protocol", {})
            .get("completed", False)
        ),
    }
    report = {
        "schema_version": 1,
        "archive": str(archive),
        "archive_sha256": observed,
        "extracted_to": str(destination),
        "gates": gates,
        "complete_orin_evidence": all(gates.values()),
        "host": {
            "machine": machine,
            "platform": (environment or {}).get("platform"),
            "nv_tegra_release": (environment or {}).get("nv_tegra_release"),
        },
        "providers": sorted(requested_providers),
        "run_id": (metadata or {}).get("run_id"),
        "elapsed_seconds": (metadata or {}).get("elapsed_seconds"),
    }
    report_path = destination / "import_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Archive SHA-256: {observed} (verified)")
    print(f"Extracted:       {destination}")
    print(f"Summary:         {report_path}")
    print(f"Complete Orin evidence: {report['complete_orin_evidence']}")


if __name__ == "__main__":
    main()
