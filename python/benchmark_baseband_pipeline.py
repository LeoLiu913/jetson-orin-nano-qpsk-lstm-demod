#!/usr/bin/env python3
"""Benchmark sequential, threaded, and shared-memory receiver pipelines.

The threaded and multiprocess modes use bounded slot pools.  Queues carry only
slot IDs and metadata; raw I/Q and feature tensors stay in preallocated memory.
Each replay frame resets receiver and LSTM state, matching the current golden
contract.  Continuous-state streaming must not use multiple inference workers.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import queue
import threading
import time
import traceback
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np

from baseband_runtime import (
    CausalPowerAgc,
    FixedGridFeatureAssembler,
    FixedGridWindowConfig,
    pre_mf_cfo_filter_decimate,
)
from baseband_runtime_optimized import (
    causal_power_agc_numpy,
    fixed_grid_features_numpy,
)
from onnx_runtime_utils import probabilities_from_output
from profile_baseband_pipeline import (
    DEFAULT_MODEL,
    DEFAULT_REPLAY,
    TARGET_SYMBOL_RATE_HZ,
    create_session,
    load_replay,
)


STOP = (-1, -1, -1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--mode", choices=("sequential", "threaded", "multiprocess"), default="sequential"
    )
    parser.add_argument(
        "--frontend",
        choices=("numpy-reference", "numpy-vectorized"),
        default="numpy-vectorized",
    )
    parser.add_argument(
        "--provider",
        choices=(
            "CPUExecutionProvider",
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
        ),
        default="CPUExecutionProvider",
    )
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--measured-frames", type=int, default=100)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--ort-intra-threads", type=int, default=1)
    parser.add_argument("--ort-inter-threads", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "baseband_deployment/artifacts/orin_pipeline_optimization/pipeline.json"
        ),
    )
    return parser.parse_args()


def preprocess(raw: np.ndarray, replay: dict, frontend: str) -> np.ndarray:
    pre_agc = pre_mf_cfo_filter_decimate(
        raw,
        replay["taps"],
        replay["sample_rate_hz"],
        replay["cfo_hz"],
        replay["decimation"],
    )
    if frontend == "numpy-reference":
        post_agc = CausalPowerAgc(
            replay["agc_update_rate"], replay["agc_power_floor"]
        ).process(pre_agc)
        grid = replay["grid"]
        assembler = FixedGridFeatureAssembler(
            FixedGridWindowConfig(
                grid.first_window_start_sample,
                grid.window_samples,
                grid.step_samples,
                grid.max_windows,
            )
        )
        return assembler.append(post_agc)
    post_agc, _ = causal_power_agc_numpy(
        pre_agc, replay["agc_update_rate"], replay["agc_power_floor"]
    )
    return fixed_grid_features_numpy(post_agc, replay["grid"])


def infer(session, features: np.ndarray) -> np.ndarray:
    tensor = np.ascontiguousarray(features[None, :, :], dtype=np.float32)
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    probabilities = probabilities_from_output(output, expected_len=features.shape[0])
    return np.argmax(probabilities, axis=1).astype(np.int32)


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(array)),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "p99_ms": float(np.percentile(array, 99)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
    }


def measured_report(results: list[dict], replay: dict, warmup_frames: int) -> dict:
    measured = sorted(
        (row for row in results if row["frame_index"] >= warmup_frames),
        key=lambda row: row["frame_index"],
    )
    if not measured:
        raise RuntimeError("pipeline produced no measured frames")
    expected_indices = list(range(warmup_frames, warmup_frames + len(measured)))
    actual_indices = [row["frame_index"] for row in measured]
    if actual_indices != expected_indices:
        raise RuntimeError(
            f"pipeline lost or duplicated frames: expected {expected_indices}, got {actual_indices}"
        )
    first_start = min(row["rx_start_ns"] for row in measured)
    last_end = max(row["done_ns"] for row in measured)
    elapsed_seconds = (last_end - first_start) / 1e9
    symbols = len(measured) * replay["sequence_len"]
    mismatches = sum(row["prediction_mismatches"] for row in measured)
    return {
        "measured_frames": len(measured),
        "measured_symbols": symbols,
        "elapsed_seconds": elapsed_seconds,
        "symbols_per_second": symbols / elapsed_seconds,
        "fraction_of_target": (symbols / elapsed_seconds) / TARGET_SYMBOL_RATE_HZ,
        "meets_realtime_target": symbols / elapsed_seconds >= TARGET_SYMBOL_RATE_HZ,
        "prediction_mismatches": mismatches,
        "all_decisions_match": mismatches == 0,
        "frame_latency": summarize(
            [(row["done_ns"] - row["rx_start_ns"]) / 1e6 for row in measured]
        ),
        "preprocessing": summarize([row["preprocess_ms"] for row in measured]),
        "inference": summarize([row["inference_ms"] for row in measured]),
    }


def run_sequential(args: argparse.Namespace, replay: dict) -> list[dict]:
    session = create_session(
        args.model.resolve(),
        args.provider,
        args.ort_intra_threads,
        args.ort_inter_threads,
        False,
        args.output.parent / "unused_profile",
    )
    results = []
    total_frames = args.warmup_frames + args.measured_frames
    for frame_index in range(total_frames):
        rx_started = time.perf_counter_ns()
        raw = np.array(replay["raw"], copy=True)
        started = time.perf_counter_ns()
        features = preprocess(raw, replay, args.frontend)
        preprocess_ms = (time.perf_counter_ns() - started) / 1e6
        started = time.perf_counter_ns()
        prediction = infer(session, features)
        inference_ms = (time.perf_counter_ns() - started) / 1e6
        results.append(
            {
                "frame_index": frame_index,
                "rx_start_ns": rx_started,
                "done_ns": time.perf_counter_ns(),
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "prediction_mismatches": int(
                    np.count_nonzero(prediction != replay["expected_prediction"])
                ),
            }
        )
    return results


def thread_worker_wrapper(result_queue: queue.Queue, stage: str, function, *args) -> None:
    try:
        function(*args)
    except Exception:
        result_queue.put(
            {
                "error": True,
                "stage": stage,
                "traceback": traceback.format_exc(),
            }
        )


def threaded_producer(
    raw_slots: np.ndarray,
    raw_template: np.ndarray,
    total_frames: int,
    raw_free: queue.Queue,
    raw_ready: queue.Queue,
) -> None:
    for frame_index in range(total_frames):
        slot = raw_free.get()
        started = time.perf_counter_ns()
        np.copyto(raw_slots[slot], raw_template)
        raw_ready.put((slot, frame_index, started))
    raw_ready.put(STOP)


def threaded_preprocessor(
    raw_slots: np.ndarray,
    feature_slots: np.ndarray,
    replay: dict,
    frontend: str,
    raw_free: queue.Queue,
    raw_ready: queue.Queue,
    feature_free: queue.Queue,
    feature_ready: queue.Queue,
) -> None:
    while True:
        raw_slot, frame_index, rx_start_ns = raw_ready.get()
        if raw_slot < 0:
            feature_ready.put(STOP)
            return
        feature_slot = feature_free.get()
        started = time.perf_counter_ns()
        feature_slots[feature_slot] = preprocess(raw_slots[raw_slot], replay, frontend)
        preprocess_ms = (time.perf_counter_ns() - started) / 1e6
        raw_free.put(raw_slot)
        feature_ready.put(
            (feature_slot, frame_index, rx_start_ns, preprocess_ms)
        )


def threaded_inference(
    feature_slots: np.ndarray,
    replay: dict,
    args: argparse.Namespace,
    feature_free: queue.Queue,
    feature_ready: queue.Queue,
    result_queue: queue.Queue,
) -> None:
    session = create_session(
        args.model.resolve(),
        args.provider,
        args.ort_intra_threads,
        args.ort_inter_threads,
        False,
        args.output.parent / "unused_profile",
    )
    while True:
        item = feature_ready.get()
        if item[0] < 0:
            return
        feature_slot, frame_index, rx_start_ns, preprocess_ms = item
        started = time.perf_counter_ns()
        prediction = infer(session, feature_slots[feature_slot])
        inference_ms = (time.perf_counter_ns() - started) / 1e6
        feature_free.put(feature_slot)
        result_queue.put(
            {
                "frame_index": frame_index,
                "rx_start_ns": rx_start_ns,
                "done_ns": time.perf_counter_ns(),
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "prediction_mismatches": int(
                    np.count_nonzero(prediction != replay["expected_prediction"])
                ),
            }
        )


def run_threaded(args: argparse.Namespace, replay: dict) -> list[dict]:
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
    total_frames = args.warmup_frames + args.measured_frames
    workers = (
        threading.Thread(
            target=thread_worker_wrapper,
            args=(
                result_queue,
                "producer",
                threaded_producer,
                raw_slots,
                replay["raw"],
                total_frames,
                raw_free,
                raw_ready,
            ),
            daemon=True,
        ),
        threading.Thread(
            target=thread_worker_wrapper,
            args=(
                result_queue,
                "preprocessor",
                threaded_preprocessor,
                raw_slots,
                feature_slots,
                replay,
                args.frontend,
                raw_free,
                raw_ready,
                feature_free,
                feature_ready,
            ),
            daemon=True,
        ),
        threading.Thread(
            target=thread_worker_wrapper,
            args=(
                result_queue,
                "inference",
                threaded_inference,
                feature_slots,
                replay,
                args,
                feature_free,
                feature_ready,
                result_queue,
            ),
            daemon=True,
        ),
    )
    for worker in workers:
        worker.start()
    results = []
    while len(results) < total_frames:
        item = result_queue.get()
        if item.get("error"):
            raise RuntimeError(f"{item['stage']} thread failed:\n{item['traceback']}")
        results.append(item)
    for worker in workers:
        worker.join(timeout=10.0)
        if worker.is_alive():
            raise RuntimeError("threaded pipeline did not terminate cleanly")
    return results


def attach_array(name: str, shape: tuple[int, ...], dtype: str):
    memory = shared_memory.SharedMemory(name=name)
    array = np.ndarray(shape, dtype=np.dtype(dtype), buffer=memory.buf)
    return memory, array


def process_failure(result_queue: Any, stage: str) -> None:
    result_queue.put(
        {
            "error": True,
            "stage": stage,
            "traceback": traceback.format_exc(),
        }
    )


def process_producer(
    raw_memory_name: str,
    raw_shape: tuple[int, ...],
    raw_dtype: str,
    raw_template: np.ndarray,
    total_frames: int,
    raw_free,
    raw_ready,
    ready_queue,
    start_event,
    result_queue,
) -> None:
    memory = None
    try:
        memory, slots = attach_array(raw_memory_name, raw_shape, raw_dtype)
        ready_queue.put("producer")
        start_event.wait()
        for frame_index in range(total_frames):
            slot = raw_free.get()
            started = time.perf_counter_ns()
            np.copyto(slots[slot], raw_template)
            raw_ready.put((slot, frame_index, started))
        raw_ready.put(STOP)
    except Exception:
        process_failure(result_queue, "producer")
    finally:
        if memory is not None:
            memory.close()


def process_preprocessor(
    raw_memory_name: str,
    raw_shape: tuple[int, ...],
    raw_dtype: str,
    feature_memory_name: str,
    feature_shape: tuple[int, ...],
    feature_dtype: str,
    replay: dict,
    frontend: str,
    raw_free,
    raw_ready,
    feature_free,
    feature_ready,
    ready_queue,
    start_event,
    result_queue,
) -> None:
    raw_memory = feature_memory = None
    try:
        raw_memory, raw_slots = attach_array(raw_memory_name, raw_shape, raw_dtype)
        feature_memory, feature_slots = attach_array(
            feature_memory_name, feature_shape, feature_dtype
        )
        ready_queue.put("preprocessor")
        start_event.wait()
        while True:
            raw_slot, frame_index, rx_start_ns = raw_ready.get()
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
                (feature_slot, frame_index, rx_start_ns, preprocess_ms)
            )
    except Exception:
        process_failure(result_queue, "preprocessor")
    finally:
        if raw_memory is not None:
            raw_memory.close()
        if feature_memory is not None:
            feature_memory.close()


def process_inference(
    feature_memory_name: str,
    feature_shape: tuple[int, ...],
    feature_dtype: str,
    expected_prediction: np.ndarray,
    model: str,
    provider: str,
    intra_threads: int,
    inter_threads: int,
    profile_prefix: str,
    feature_free,
    feature_ready,
    ready_queue,
    start_event,
    result_queue,
) -> None:
    feature_memory = None
    try:
        feature_memory, feature_slots = attach_array(
            feature_memory_name, feature_shape, feature_dtype
        )
        session = create_session(
            Path(model),
            provider,
            intra_threads,
            inter_threads,
            False,
            Path(profile_prefix),
        )
        ready_queue.put("inference")
        start_event.wait()
        while True:
            item = feature_ready.get()
            if item[0] < 0:
                return
            feature_slot, frame_index, rx_start_ns, preprocess_ms = item
            started = time.perf_counter_ns()
            prediction = infer(session, feature_slots[feature_slot])
            inference_ms = (time.perf_counter_ns() - started) / 1e6
            feature_free.put(feature_slot)
            result_queue.put(
                {
                    "frame_index": frame_index,
                    "rx_start_ns": rx_start_ns,
                    "done_ns": time.perf_counter_ns(),
                    "preprocess_ms": preprocess_ms,
                    "inference_ms": inference_ms,
                    "prediction_mismatches": int(
                        np.count_nonzero(prediction != expected_prediction)
                    ),
                }
            )
    except Exception:
        process_failure(result_queue, "inference")
    finally:
        if feature_memory is not None:
            feature_memory.close()


def run_multiprocess(args: argparse.Namespace, replay: dict) -> list[dict]:
    context = mp.get_context("spawn")
    raw_shape = (args.slots, replay["raw"].size)
    feature_shape = (args.slots, replay["sequence_len"], replay["feature_dim"])
    raw_dtype = np.dtype(np.complex128)
    feature_dtype = np.dtype(np.float32)
    raw_memory = shared_memory.SharedMemory(
        create=True, size=int(np.prod(raw_shape)) * raw_dtype.itemsize
    )
    feature_memory = shared_memory.SharedMemory(
        create=True, size=int(np.prod(feature_shape)) * feature_dtype.itemsize
    )
    raw_free = context.Queue(maxsize=args.slots)
    raw_ready = context.Queue(maxsize=args.slots)
    feature_free = context.Queue(maxsize=args.slots)
    feature_ready = context.Queue(maxsize=args.slots)
    ready_queue = context.Queue()
    result_queue = context.Queue()
    start_event = context.Event()
    for slot in range(args.slots):
        raw_free.put(slot)
        feature_free.put(slot)
    total_frames = args.warmup_frames + args.measured_frames
    common = (ready_queue, start_event, result_queue)
    workers = (
        context.Process(
            target=process_producer,
            args=(
                raw_memory.name,
                raw_shape,
                raw_dtype.str,
                replay["raw"],
                total_frames,
                raw_free,
                raw_ready,
                *common,
            ),
            name="baseband-rx",
        ),
        context.Process(
            target=process_preprocessor,
            args=(
                raw_memory.name,
                raw_shape,
                raw_dtype.str,
                feature_memory.name,
                feature_shape,
                feature_dtype.str,
                replay,
                args.frontend,
                raw_free,
                raw_ready,
                feature_free,
                feature_ready,
                *common,
            ),
            name="baseband-preprocess",
        ),
        context.Process(
            target=process_inference,
            args=(
                feature_memory.name,
                feature_shape,
                feature_dtype.str,
                replay["expected_prediction"],
                str(args.model.resolve()),
                args.provider,
                args.ort_intra_threads,
                args.ort_inter_threads,
                str(args.output.parent / "unused_profile"),
                feature_free,
                feature_ready,
                *common,
            ),
            name="baseband-inference",
        ),
    )
    try:
        for worker in workers:
            worker.start()
        ready = set()
        ready_deadline = time.monotonic() + 120.0
        while len(ready) < len(workers):
            try:
                ready.add(ready_queue.get(timeout=0.25))
            except queue.Empty:
                try:
                    failure = result_queue.get_nowait()
                except queue.Empty:
                    failure = None
                if failure is not None and failure.get("error"):
                    raise RuntimeError(
                        f"{failure['stage']} process failed during startup:\n"
                        f"{failure['traceback']}"
                    )
                failed = {
                    worker.name: worker.exitcode
                    for worker in workers
                    if worker.exitcode not in (None, 0)
                }
                if failed:
                    raise RuntimeError(f"workers failed during startup: {failed}")
                if time.monotonic() >= ready_deadline:
                    states = {worker.name: worker.exitcode for worker in workers}
                    raise RuntimeError(f"worker startup timed out: {states}")
        if ready != {"producer", "preprocessor", "inference"}:
            raise RuntimeError(f"unexpected worker readiness set: {ready}")
        start_event.set()
        results = []
        while len(results) < total_frames:
            try:
                item = result_queue.get(timeout=120.0)
            except queue.Empty as exc:
                states = {worker.name: worker.exitcode for worker in workers}
                raise RuntimeError(f"multiprocess pipeline timed out: {states}") from exc
            if item.get("error"):
                raise RuntimeError(
                    f"{item['stage']} process failed:\n{item['traceback']}"
                )
            results.append(item)
        for worker in workers:
            worker.join(timeout=20.0)
            if worker.is_alive():
                raise RuntimeError(f"{worker.name} did not terminate cleanly")
            if worker.exitcode != 0:
                raise RuntimeError(f"{worker.name} exited with code {worker.exitcode}")
        return results
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5.0)
        raw_memory.close()
        raw_memory.unlink()
        feature_memory.close()
        feature_memory.unlink()


def main() -> None:
    args = parse_args()
    if args.warmup_frames < 0 or args.measured_frames <= 0:
        raise SystemExit("warmup_frames must be non-negative and measured_frames positive")
    if args.slots < 2:
        raise SystemExit("slots must be at least 2")
    if args.ort_intra_threads <= 0 or args.ort_inter_threads <= 0:
        raise SystemExit("pipeline benchmark requires positive ORT thread counts")
    replay = load_replay(args.replay.resolve(), args.frame_index)
    if args.mode == "sequential":
        results = run_sequential(args, replay)
    elif args.mode == "threaded":
        results = run_threaded(args, replay)
    else:
        results = run_multiprocess(args, replay)
    measured = measured_report(results, replay, args.warmup_frames)
    report = {
        "schema_version": 1,
        "experiment": "baseband_bounded_pipeline_benchmark",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "contract": {
            "frame_state": "AGC and LSTM reset for every replay frame",
            "queue_payload": "slot IDs and scalar metadata only",
            "raw_storage": "preallocated bounded slot pool",
            "feature_storage": "preallocated bounded slot pool",
            "multiprocessing_start_method": "spawn",
        },
        "configuration": {
            "mode": args.mode,
            "frontend": args.frontend,
            "provider": args.provider,
            "provider_session_created_inside_inference_worker": args.mode
            in {"threaded", "multiprocess"},
            "warmup_frames": args.warmup_frames,
            "measured_frames": args.measured_frames,
            "slots": args.slots,
            "ort_intra_threads": args.ort_intra_threads,
            "ort_inter_threads": args.ort_inter_threads,
            "replay": str(args.replay.resolve()),
            "frame_index": args.frame_index,
            "model": str(args.model.resolve()),
        },
        "result": measured,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.mode:12s} {args.frontend:18s} "
        f"{measured['symbols_per_second'] / 1e6:.3f} Msym/s, "
        f"p95 {measured['frame_latency']['p95_ms']:.3f} ms, "
        f"mismatch {measured['prediction_mismatches']}"
    )
    print(f"wrote: {args.output}")


if __name__ == "__main__":
    main()
