import time
import random
from types import SimpleNamespace
import numpy as np
import torch
from statistics import mean, stdev

from utils import get_model_and_dataloader_for_method

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_to_device(batch, device):
    """
    Recursively move tensors in a dict/list/tuple to device.
    """
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    elif isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, list):
        return [move_to_device(v, device) for v in batch]
    elif isinstance(batch, tuple):
        return tuple(move_to_device(v, device) for v in batch)
    else:
        return batch


def clear_cuda():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


@torch.no_grad()
def run_generate_once(
    model,
    batch,
    generate_kwargs,
):
    """
    One full inference pass.
    Assumes batch is already on the correct device.
    """
    batch["images"] = batch["images"].to(dtype=model.dtype)
    if "input_ids" in batch:
        batch["inputs"] = batch.pop("input_ids") # For LLaVA's generate() which expects "inputs" key
    outputs = model.generate(**batch, **generate_kwargs)
    return outputs


@torch.no_grad()
def measure_latency(
    model,
    dataloader,
    device,
    generate_kwargs,
    warmup_iters=20,
    measure_iters=100,
):
    """
    Measure end-to-end latency of full generation.
    """
    latencies = []
    model.eval()

    # Collect batches first so that data loading time is excluded
    cached_batches = []
    for i, batch in enumerate(dataloader):
        cached_batches.append(move_to_device(batch, device))
        if len(cached_batches) >= max(warmup_iters, measure_iters):
            break

    if len(cached_batches) < max(warmup_iters, measure_iters):
        raise ValueError(
            f"Not enough batches from dataloader. Need at least "
            f"{max(warmup_iters, measure_iters)}, got {len(cached_batches)}."
        )

    # Warm-up
    for i in range(warmup_iters):
        _ = run_generate_once(model, cached_batches[i], generate_kwargs)
    torch.cuda.synchronize()

    # Formal measurement
    for i in range(measure_iters):
        batch = cached_batches[i]

        torch.cuda.synchronize()
        start = time.perf_counter()

        _ = run_generate_once(model, batch, generate_kwargs)

        torch.cuda.synchronize()
        end = time.perf_counter()

        latencies.append((end - start) * 1000.0)  # ms

    return {
        "mean_ms": mean(latencies),
        "std_ms": stdev(latencies) if len(latencies) > 1 else 0.0,
        "raw_ms": latencies,
    }


@torch.no_grad()
def measure_ttft(
    model,
    dataloader,
    device,
    base_generate_kwargs,
    warmup_iters=20,
    measure_iters=100,
):
    """
    Measure TTFT by generating only 1 new token.
    This approximates:
        image encoding + selector + multimodal fusion + prefill + first decode step
    """
    ttft_kwargs = dict(base_generate_kwargs)
    ttft_kwargs["max_new_tokens"] = 1

    ttfts = []
    model.eval()

    cached_batches = []
    for i, batch in enumerate(dataloader):
        cached_batches.append(move_to_device(batch, device))
        if len(cached_batches) >= max(warmup_iters, measure_iters):
            break

    if len(cached_batches) < max(warmup_iters, measure_iters):
        raise ValueError(
            f"Not enough batches from dataloader. Need at least "
            f"{max(warmup_iters, measure_iters)}, got {len(cached_batches)}."
        )

    # Warm-up
    for i in range(warmup_iters):
        _ = run_generate_once(model, cached_batches[i], ttft_kwargs)
    torch.cuda.synchronize()

    # Formal measurement
    for i in range(measure_iters):
        batch = cached_batches[i]

        torch.cuda.synchronize()
        start = time.perf_counter()

        _ = run_generate_once(model, batch, ttft_kwargs)

        torch.cuda.synchronize()
        end = time.perf_counter()

        ttfts.append((end - start) * 1000.0)  # ms

    return {
        "mean_ms": mean(ttfts),
        "std_ms": stdev(ttfts) if len(ttfts) > 1 else 0.0,
        "raw_ms": ttfts,
    }


@torch.no_grad()
def measure_peak_memory(
    model,
    dataloader,
    device,
    generate_kwargs,
    warmup_iters=20,
    measure_iters=30,
):
    """
    Measure peak GPU memory during full generation.
    Reports max_memory_allocated in GB.
    """
    peak_memories = []
    model.eval()

    cached_batches = []
    for i, batch in enumerate(dataloader):
        cached_batches.append(move_to_device(batch, device))
        if len(cached_batches) >= max(warmup_iters, measure_iters):
            break

    if len(cached_batches) < max(warmup_iters, measure_iters):
        raise ValueError(
            f"Not enough batches from dataloader. Need at least "
            f"{max(warmup_iters, measure_iters)}, got {len(cached_batches)}."
        )

    # Warm-up
    for i in range(warmup_iters):
        _ = run_generate_once(model, cached_batches[i], generate_kwargs)
    torch.cuda.synchronize()

    # Formal measurement
    for i in range(measure_iters):
        batch = cached_batches[i]

        clear_cuda()

        _ = run_generate_once(model, batch, generate_kwargs)

        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated(device=device)
        peak_gb = peak_bytes / (1024 ** 3)
        peak_memories.append(peak_gb)

    return {
        "mean_gb": mean(peak_memories),
        "std_gb": stdev(peak_memories) if len(peak_memories) > 1 else 0.0,
        "raw_gb": peak_memories,
    }


def print_metrics(title, latency_result, ttft_result, memory_result):
    print(f"\n===== {title} =====")
    print(
        f"Latency: {latency_result['mean_ms']:.2f} ± "
        f"{latency_result['std_ms']:.2f} ms"
    )
    print(
        f"TTFT:    {ttft_result['mean_ms']:.2f} ± "
        f"{ttft_result['std_ms']:.2f} ms"
    )
    print(
        f"Memory:  {memory_result['mean_gb']:.2f} ± "
        f"{memory_result['std_gb']:.2f} GB"
    )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("This script is intended for GPU latency measurement.")
    set_seed(42)

    base_model = "liuhaotian/llava-v1.5-7b"
    keep_token_list = [64]
    methods = ["tokenselector"]
    for method in methods:
        for keep_tokens in keep_token_list:
            model, dataloader = get_model_and_dataloader_for_method(base_model, method, keep_tokens) 

            generate_kwargs = {
                "max_new_tokens": 32,
                "do_sample": False,
                "use_cache": True,
            }

            latency_result = measure_latency(
                model=model,
                dataloader=dataloader,
                device=device,
                generate_kwargs=generate_kwargs,
                warmup_iters=20,
                measure_iters=200,
            )

            ttft_result = measure_ttft(
                model=model,
                dataloader=dataloader,
                device=device,
                base_generate_kwargs=generate_kwargs,
                warmup_iters=20,
                measure_iters=200,
            )

            memory_result = measure_peak_memory(
                model=model,
                dataloader=dataloader,
                device=device,
                generate_kwargs=generate_kwargs,
                warmup_iters=20,
                measure_iters=200,
            )

            print_metrics(
                title=f"method={method} keep_tokens={keep_tokens}",
                latency_result=latency_result,
                ttft_result=ttft_result,
                memory_result=memory_result,
            )


if __name__ == "__main__":
    main()