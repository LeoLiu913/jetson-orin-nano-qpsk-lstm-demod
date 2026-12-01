#!/usr/bin/env python3
"""Drive the full Baseband receiver at a fixed arrival rate and count drops."""

from __future__ import annotations

import argparse
import json
import platform
import queue
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from benchmark_baseband_pipeline import infer, preprocess, summarize
from profile_baseband_pipeline import (
    DEFAULT_MODEL,
    DEFAULT_REPLAY,
    TARGET_SYMBOL_RATE_HZ,
    create_session,
    load_replay,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "baseband_deployment"
    / "artifacts"
    / "local_completion"
    / "stream_drop"
    / "stream_drop.json"
)
STOP = (-1, -1, -1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--symbol-rate", type=float, default=TARGET_SYMBOL_RATE_HZ)
    parser.add_argument("--duration-seconds", type=float, default=5.0)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument(
        "--frontend",
        choices=("numpy-reference", "numpy-vectorized"),
        default="numpy-vectorized",
    )
    parser.add_argument("--ort-intra-threads", type=int, default=1)
    parser.add_argument("--ort-inter-threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def worker_error(result_queue: queue.Queue, stage: str) -> None:
    result_queue.put(
        {"error": True, "stage": stage, "traceback": traceback.format_exc()}
    )


def preprocessing_worker(
    *,
    raw_slots: np.ndarray,
    feature_slots: np.ndarray,
    replay: dict,
    frontend: str,
    raw_free: queue.Queue,
    raw_ready: queue.Queue,
    feature_free: queue.Queue,
    feature_ready: queue.Queue,
    result_queue: queue.Queue,
) -> None:
    try:
        while True:
            raw_slot, frame_index, scheduled_ns = raw_ready.get()
            if raw_slot < 0:
                feature_ready.put(STOP)
                return
            feature_slot = feature_free.get()
            started = time.perf_counter_ns()
            feature_slots[feature_slot] = preprocess(
                raw_slots[raw_slot], replay, frontend
            )
            preprocess_ms = (time.perf_counter_ns() - started) / 1e6
            raw_free.put(raw_slot)
            feature_ready.put(
                (feature_slot, frame_index, scheduled_ns, preprocess_ms)
            )
    except Exception:
        worker_error(result_queue, "preprocessing")


def inference_worker(
    *,
    session,
    feature_slots: np.ndarray,
    replay: dict,
    feature_free: queue.Queue,
    feature_ready: queue.Queue,
    result_queue: queue.Queue,
) -> None:
    try:
        while True:
            item = feature_ready.get()
            if item[0] < 0:
                return
            feature_slot, frame_index, scheduled_ns, preprocess_ms = item
            started = time.perf_counter_ns()
            prediction = infer(session, feature_slots[feature_slot])
            inference_ms = (time.perf_counter_ns() - started) / 1e6
            done_ns = time.perf_counter_ns()
            feature_free.put(feature_slot)
            result_queue.put(
                {
                    "frame_index": frame_index,
                    "scheduled_ns": scheduled_ns,
                    "done_ns": done_ns,
                    "preprocess_ms": preprocess_ms,
                    "inference_ms": inference_ms,
                    "prediction_mismatches": int(
                        np.count_nonzero(
                            prediction != replay["expected_prediction"]
                        )
                    ),
                }
            )
    except Exception:
        worker_error(result_queue, "inference")


def wait_until(target_ns: int) -> None:
    while True:
        remaining_ns = target_ns - time.perf_counter_ns()
        if remaining_ns <= 0:
            return
        if remaining_ns > 200_000:
            time.sleep((remaining_ns - 100_000) / 1e9)


def main() -> None:
    args = parse_args()
    if args.symbol_rate <= 0 or args.duration_seconds <= 0:
        raise SystemExit("symbol rate and duration must be positive")
    if args.slots < 2:
        raise SystemExit("slots must be at least 2")
    replay = load_replay(args.replay.resolve(), args.frame_index)
    session = create_session(
        args.model.resolve(),
        "CPUExecutionProvider",
        args.ort_intra_threads,
        args.ort_inter_threads,
        False,
        args.output.parent / "unused_profile",
    )
    for _ in range(args.warmup_frames):
        features = preprocess(np.array(replay["raw"], copy=True), replay, args.frontend)
        prediction = infer(session, features)
        if np.count_nonzero(prediction != replay["expected_prediction"]):
            raise RuntimeError("warmup changed golden decisions")

    raw_slots = np.empty((args.slots, replay["raw"].size), dtype=np.complex128)
    feature_slots = np.empty(
        (args.slots, replay["sequence_len"], replay["feature_dim"]),
        dtype=np.float32,
    )
    raw_free: queue.Queue = queue.Queue(maxsize=args.slots)
    raw_ready: queue.Queue = queue.Queue(maxsize=args.slots)
    feature_free: queue.Queue = queue.Queue(maxsize=args.slots)
    feature_ready: queue.Queue = queue.Queue(maxsize=args.slots)
    result_queue: queue.Queue = queue.Queue()
    for slot in range(args.slots):
        raw_free.put(slot)
        feature_free.put(slot)

    workers = (
        threading.Thread(
            target=preprocessing_worker,
            kwargs={
                "raw_slots": raw_slots,
                "feature_slots": feature_slots,
                "replay": replay,
                "frontend": args.frontend,
                "raw_free": raw_free,
                "raw_ready": raw_ready,
                "feature_free": feature_free,
                "feature_ready": feature_ready,
                "result_queue": result_queue,
            },
            daemon=True,
        ),
        threading.Thread(
            target=inference_worker,
            kwargs={
                "session": session,
                "feature_slots": feature_slots,
                "replay": replay,
                "feature_free": feature_free,
                "feature_ready": feature_ready,
                "result_queue": result_queue,
            },
            daemon=True,
        ),
    )
    for worker in workers:
        worker.start()

    frame_interval_seconds = replay["sequence_len"] / args.symbol_rate
    frame_interval_ns = int(round(frame_interval_seconds * 1e9))
    scheduled_frames = int(np.floor(args.duration_seconds / frame_interval_seconds))
    accepted_frames = 0
    dropped_frames = 0
    max_raw_ready = 0
    max_feature_ready = 0
    stream_start_ns = time.perf_counter_ns() + 10_000_000
    for frame_index in range(scheduled_frames):
        scheduled_ns = stream_start_ns + frame_index * frame_interval_ns
        wait_until(scheduled_ns)
        try:
            slot = raw_free.get_nowait()
        except queue.Empty:
            dropped_frames += 1
            continue
        np.copyto(raw_slots[slot], replay["raw"])
        raw_ready.put((slot, frame_index, scheduled_ns))
        accepted_frames += 1
        max_raw_ready = max(max_raw_ready, raw_ready.qsize())
        max_feature_ready = max(max_feature_ready, feature_ready.qsize())

    producer_done_ns = time.perf_counter_ns()
    raw_ready.put(STOP)
    results: list[dict] = []
    while len(results) < accepted_frames:
        try:
            item = result_queue.get(timeout=120.0)
        except queue.Empty as exc:
            raise RuntimeError("stream receiver timed out while draining") from exc
        if item.get("error"):
            raise RuntimeError(f"{item['stage']} failed:\n{item['traceback']}")
        results.append(item)
    for worker in workers:
        worker.join(timeout=30.0)
        if worker.is_alive():
            raise RuntimeError("stream worker did not terminate cleanly")
    drain_done_ns = time.perf_counter_ns()

    results.sort(key=lambda row: row["frame_index"])
    frame_latency_ms = [
        (row["done_ns"] - row["scheduled_ns"]) / 1e6 for row in results
    ]
    mismatch = sum(int(row["prediction_mismatches"]) for row in results)
    scheduled_symbols = scheduled_frames * replay["sequence_len"]
    processed_symbols = accepted_frames * replay["sequence_len"]
    producer_elapsed = (producer_done_ns - stream_start_ns) / 1e9
    total_elapsed = (drain_done_ns - stream_start_ns) / 1e9
    report = {
        "schema_version": 1,
        "experiment": "baseband_fixed_rate_bounded_stream_drop",
        "status": "complete",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "contract": {
            "input_arrival": "fixed periodic frame arrivals",
            "drop_policy": "drop newest arrival when no preallocated raw slot is free",
            "state": "AGC and LSTM reset for every frame",
            "queue_slots": args.slots,
            "scope": "local x86 reference; not an Orin real-time claim",
        },
        "configuration": {
            "symbol_rate_hz": args.symbol_rate,
            "frame_symbols": replay["sequence_len"],
            "frame_interval_ms": frame_interval_seconds * 1e3,
            "requested_duration_seconds": args.duration_seconds,
            "warmup_frames": args.warmup_frames,
            "frontend": args.frontend,
            "provider": "CPUExecutionProvider",
            "slots": args.slots,
            "replay": str(args.replay.resolve()),
            "model": str(args.model.resolve()),
        },
        "result": {
            "scheduled_frames": scheduled_frames,
            "accepted_frames": accepted_frames,
            "processed_frames": len(results),
            "dropped_frames": dropped_frames,
            "drop_rate": dropped_frames / scheduled_frames,
            "scheduled_symbols": scheduled_symbols,
            "processed_symbols": processed_symbols,
            "producer_elapsed_seconds": producer_elapsed,
            "total_elapsed_with_drain_seconds": total_elapsed,
            "drain_seconds": (drain_done_ns - producer_done_ns) / 1e9,
            "processed_symbols_per_second_during_arrival_window": (
                processed_symbols / producer_elapsed
            ),
            "prediction_mismatches": mismatch,
            "all_decisions_match": mismatch == 0,
            "frame_latency": summarize(frame_latency_ms),
            "preprocessing": summarize([row["preprocess_ms"] for row in results]),
            "inference": summarize([row["inference_ms"] for row in results]),
            "max_observed_raw_ready_depth": max_raw_ready,
            "max_observed_feature_ready_depth": max_feature_ready,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"rate={args.symbol_rate/1e6:.3f} Msym/s slots={args.slots} "
        f"scheduled={scheduled_frames} processed={accepted_frames} "
        f"dropped={dropped_frames} ({100*dropped_frames/scheduled_frames:.2f}%), "
        f"p99={report['result']['frame_latency']['p99_ms']:.3f} ms, "
        f"mismatch={mismatch}"
    )
    print(f"wrote: {args.output.resolve()}")


if __name__ == "__main__":
    main()
