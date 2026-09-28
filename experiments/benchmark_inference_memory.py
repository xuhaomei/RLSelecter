#!/usr/bin/env python3
"""
Measure GPU memory differences between LLaVA token-reduction methods.

The script reports two complementary metrics:

1. Absolute peak allocated memory (GiB):
   Total PyTorch tensor memory at the inference peak, including model weights.

2. Dynamic peak allocated memory (MiB):
   Peak allocated memory during generation minus the memory occupied by the
   model and current input immediately before generation. This is substantially
   more sensitive to sequence-length, KV-cache, and activation-memory changes.

Important design choices:
  - Input batches are cached on CPU, never all on GPU.
  - Only one batch is moved to GPU at a time.
  - By default, one token is generated to isolate prefill/TTFT memory.
  - Every method is loaded and destroyed in an isolated benchmark case.


python benchmark_inference_memory.py \
  --base-model /anvme/workspace/b270dd10-rlselector_new/b270dd10-rlselector-1783653062/hf/llava-v1.5-7b \
  --methods fastv visionzip divprune flowcut visionselector tokenselector \
  --keep-tokens 64 32 24 16 \
  --device cuda:0 \
  --data-path /path/to/llava_v1_5_mix665k.json \
  --image-folder /path/to/images \
  --tokenselector-bin-path /path/to/token_selector.bin \
  --visionselector-bin-path /path/to/visionselector_checkpoint \
  --warmup-iters 20 \
  --measure-iters 100 \
  --max-new-tokens 1 \
  --continue-on-error \
  --output memory_all_budgets.json
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

import numpy as np
import torch

from utils import get_model_and_dataloader_for_method


GIB = 1024**3
MIB = 1024**2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark absolute and dynamic GPU inference memory."
    )
    parser.add_argument(
        "--base-model",
        default="liuhaotian/llava-v1.5-7b",
        help="Base model identifier passed to utils.py.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        required=True,
        help=(
            "Method identifiers accepted by "
            "get_model_and_dataloader_for_method(), e.g. "
            "vanilla fastv visionzip flowcut visionselector tokenselector."
        ),
    )
    parser.add_argument(
        "--keep-tokens",
        nargs="+",
        type=int,
        default=[64],
        help="Retained-token budgets. Methods are evaluated at every value.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="CUDA device, e.g. cuda:0.",
    )
    parser.add_argument(
        "--data-path",
        default="playground/data/llava_v1_5_mix665k.json",
        help="LLaVA training-style JSON used to construct benchmark inputs.",
    )
    parser.add_argument(
        "--image-folder",
        default="playground/data",
        help="Root directory for image paths referenced by --data-path.",
    )
    parser.add_argument(
        "--tokenselector-bin-path",
        help="TokenSelector/RLSelector .bin checkpoint.",
    )
    parser.add_argument(
        "--visionselector-bin-path",
        help="VisionSelector checkpoint directory.",
    )
    parser.add_argument(
        "--visionselector-hidden-dim",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=10,
        help="Warm-up iterations before measurement.",
    )
    parser.add_argument(
        "--measure-iters",
        type=int,
        default=50,
        help="Number of per-example memory measurements.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1,
        help=(
            "Number of generated tokens. Use 1 to isolate prefill memory. "
            "Use a larger fixed value only for full-generation memory."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("memory_benchmark_results.json"),
        help="JSON output path.",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Save all per-example measurements in the JSON output.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record failed cases and continue with the remaining methods.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def map_tensors(value: Any, fn) -> Any:
    """Apply fn recursively to tensors in common Python containers."""
    if torch.is_tensor(value):
        return fn(value)
    if isinstance(value, dict):
        return {key: map_tensors(item, fn) for key, item in value.items()}
    if isinstance(value, list):
        return [map_tensors(item, fn) for item in value]
    if isinstance(value, tuple):
        return tuple(map_tensors(item, fn) for item in value)
    return value


def move_to_device(batch: Any, device: torch.device | str) -> Any:
    return map_tensors(
        batch,
        lambda tensor: tensor.to(device=device, non_blocking=False),
    )


def cast_floating_tensors(value: Any, dtype: torch.dtype) -> Any:
    """Cast only floating-point tensors, preserving integer token tensors."""
    return map_tensors(
        value,
        lambda tensor: tensor.to(dtype=dtype)
        if tensor.is_floating_point()
        else tensor,
    )


def model_dtype(model: torch.nn.Module) -> torch.dtype:
    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        return dtype
    return next(model.parameters()).dtype


def prepare_generate_inputs(
    model: torch.nn.Module,
    cpu_batch: Any,
    device: torch.device,
) -> dict[str, Any]:
    """
    Create a fresh GPU input dictionary without mutating the cached CPU batch.
    """
    gpu_batch = move_to_device(cpu_batch, device)
    if not isinstance(gpu_batch, dict):
        raise TypeError(
            f"Expected dataloader batch to be a dict, got {type(gpu_batch)!r}."
        )

    model_inputs = dict(gpu_batch)
    dtype = model_dtype(model)

    # LLaVA commonly uses "images"; other VLMs may use "pixel_values".
    if "images" in model_inputs:
        model_inputs["images"] = cast_floating_tensors(
            model_inputs["images"], dtype
        )
    if "pixel_values" in model_inputs:
        model_inputs["pixel_values"] = cast_floating_tensors(
            model_inputs["pixel_values"], dtype
        )

    # LLaVA generate() expects the text ids under "inputs".
    if "input_ids" in model_inputs and "inputs" not in model_inputs:
        model_inputs["inputs"] = model_inputs.pop("input_ids")

    return model_inputs


@torch.inference_mode()
def generate_once(
    model: torch.nn.Module,
    model_inputs: dict[str, Any],
    generate_kwargs: dict[str, Any],
) -> Any:
    return model.generate(**model_inputs, **generate_kwargs)


def cuda_cleanup(device: torch.device, reset_peak: bool = False) -> None:
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    if reset_peak:
        torch.cuda.reset_peak_memory_stats(device)


def cache_cpu_batches(
    dataloader,
    required_batches: int,
) -> list[Any]:
    """
    Cache inputs on CPU only.

    Keeping GPU batches in a Python list would make all cached images and text
    tensors live throughout the benchmark and obscure method-level differences.
    """
    batches: list[Any] = []
    for batch in dataloader:
        batches.append(move_to_device(batch, "cpu"))
        if len(batches) >= required_batches:
            break

    if len(batches) < required_batches:
        raise ValueError(
            f"Not enough dataloader batches: need {required_batches}, "
            f"got {len(batches)}."
        )
    return batches


def summarize(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(mean(values)),
        "std": float(stdev(values)) if len(values) > 1 else 0.0,
        "median": float(median(values)),
        "p95": float(np.percentile(array, 95)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


@torch.inference_mode()
def measure_memory(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    generate_kwargs: dict[str, Any],
    warmup_iters: int,
    measure_iters: int,
    save_raw: bool,
) -> dict[str, Any]:
    model.eval()
    required_batches = max(warmup_iters, measure_iters)
    cpu_batches = cache_cpu_batches(dataloader, required_batches)

    # Warm up lazy kernels, attention implementations, and allocator blocks.
    for index in range(warmup_iters):
        model_inputs = prepare_generate_inputs(
            model, cpu_batches[index], device
        )
        outputs = generate_once(model, model_inputs, generate_kwargs)
        torch.cuda.synchronize(device)
        del outputs
        del model_inputs

    cuda_cleanup(device)

    absolute_peak_gib: list[float] = []
    dynamic_peak_mib: list[float] = []
    baseline_allocated_gib: list[float] = []
    peak_reserved_gib: list[float] = []

    for index in range(measure_iters):
        # Move only the current sample to GPU.
        model_inputs = prepare_generate_inputs(
            model, cpu_batches[index], device
        )

        # Remove unused allocator blocks left from previous iterations.
        cuda_cleanup(device)

        # The baseline includes model weights and the current input.
        baseline_allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

        outputs = generate_once(model, model_inputs, generate_kwargs)
        torch.cuda.synchronize(device)

        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)

        absolute_peak_gib.append(peak_allocated / GIB)
        dynamic_peak_mib.append(
            max(0, peak_allocated - baseline_allocated) / MIB
        )
        baseline_allocated_gib.append(baseline_allocated / GIB)
        peak_reserved_gib.append(peak_reserved / GIB)

        del outputs
        del model_inputs

    cuda_cleanup(device)

    result: dict[str, Any] = {
        "absolute_peak_allocated_gib": summarize(absolute_peak_gib),
        "dynamic_peak_allocated_mib": summarize(dynamic_peak_mib),
        "baseline_allocated_gib": summarize(baseline_allocated_gib),
        "peak_reserved_gib": summarize(peak_reserved_gib),
    }

    if save_raw:
        result["raw"] = {
            "absolute_peak_allocated_gib": absolute_peak_gib,
            "dynamic_peak_allocated_mib": dynamic_peak_mib,
            "baseline_allocated_gib": baseline_allocated_gib,
            "peak_reserved_gib": peak_reserved_gib,
        }

    return result


def benchmark_case(
    base_model: str,
    method: str,
    keep_tokens: int,
    device: torch.device,
    generate_kwargs: dict[str, Any],
    warmup_iters: int,
    measure_iters: int,
    seed: int,
    save_raw: bool,
    loader_kwargs: dict[str, Any],
) -> dict[str, Any]:
    model = None
    dataloader = None

    try:
        cuda_cleanup(device, reset_peak=True)
        set_seed(seed)

        model, dataloader = get_model_and_dataloader_for_method(
            base_model,
            method,
            keep_tokens,
            **loader_kwargs,
        )

        # Reset the seed again so dataloader iteration is reproducible even if
        # model construction consumed random numbers.
        set_seed(seed)

        metrics = measure_memory(
            model=model,
            dataloader=dataloader,
            device=device,
            generate_kwargs=generate_kwargs,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            save_raw=save_raw,
        )

        return {
            "method": method,
            "keep_tokens": keep_tokens,
            "status": "ok",
            **metrics,
        }
    finally:
        if dataloader is not None:
            del dataloader
        if model is not None:
            del model
        cuda_cleanup(device, reset_peak=True)


def print_case_result(result: dict[str, Any]) -> None:
    if result.get("status") != "ok":
        print(
            f"{result['method']:<20} "
            f"{result['keep_tokens']:>6}  ERROR: {result['error']}"
        )
        return

    absolute = result["absolute_peak_allocated_gib"]
    dynamic = result["dynamic_peak_allocated_mib"]
    reserved = result["peak_reserved_gib"]

    print(
        f"{result['method']:<20} "
        f"{result['keep_tokens']:>6}  "
        f"{absolute['mean']:>8.3f} ± {absolute['std']:<7.3f}  "
        f"{absolute['max']:>8.3f}  "
        f"{dynamic['mean']:>8.1f} ± {dynamic['std']:<7.1f}  "
        f"{dynamic['max']:>8.1f}  "
        f"{reserved['max']:>8.3f}"
    )


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this memory benchmark.")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    set_seed(args.seed)

    generate_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "use_cache": True,
    }

    report: dict[str, Any] = {
        "config": {
            "base_model": args.base_model,
            "methods": args.methods,
            "keep_tokens": args.keep_tokens,
            "device": str(device),
            "data_path": args.data_path,
            "image_folder": args.image_folder,
            "gpu": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "warmup_iters": args.warmup_iters,
            "measure_iters": args.measure_iters,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "metric_definition": {
                "absolute_peak_allocated_gib": (
                    "Maximum PyTorch tensor memory during generation, "
                    "including model weights and current input."
                ),
                "dynamic_peak_allocated_mib": (
                    "Peak allocated memory minus memory occupied by the model "
                    "and current input immediately before generation."
                ),
            },
        },
        "results": [],
    }

    print(
        "\n"
        f"{'Method':<20} {'Tokens':>6}  "
        f"{'Abs mean GiB':>18}  {'Abs max':>8}  "
        f"{'Dyn mean MiB':>18}  {'Dyn max':>8}  {'Res max':>8}"
    )
    print("-" * 108)

    for keep_tokens in args.keep_tokens:
        for method in args.methods:
            try:
                result = benchmark_case(
                    base_model=args.base_model,
                    method=method,
                    keep_tokens=keep_tokens,
                    device=device,
                    generate_kwargs=generate_kwargs,
                    warmup_iters=args.warmup_iters,
                    measure_iters=args.measure_iters,
                    seed=args.seed,
                    save_raw=args.save_raw,
                    loader_kwargs={
                        "device": str(device),
                        "data_path": args.data_path,
                        "image_folder": args.image_folder,
                        "tokenselector_bin_path": args.tokenselector_bin_path,
                        "visionselector_bin_path": args.visionselector_bin_path,
                        "visionselector_hidden_dim": args.visionselector_hidden_dim,
                    },
                )
            except Exception as error:
                result = {
                    "method": method,
                    "keep_tokens": keep_tokens,
                    "status": "error",
                    "error": repr(error),
                }
                print_case_result(result)
                report["results"].append(result)
                if not args.continue_on_error:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(
                        json.dumps(report, indent=2),
                        encoding="utf-8",
                    )
                    raise
                continue

            print_case_result(result)
            report["results"].append(result)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
