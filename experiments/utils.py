from collections import deque
from pathlib import Path
import sys
import torch

from types import SimpleNamespace
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path
from llava.train.train import LazySupervisedDataset, DataCollatorForSupervisedDataset

LLAVA15_ROOT = Path(__file__).resolve().parents[1] / "llava-1.5-7b"
SUPPORTED_METHODS = {
    "vanilla",
    "tokenselector",
    "rlselector",
    "visionzip",
    "flowcut",
    "fastv",
    "divprune",
    "visionselector",
    "prumerge",
    "prumerge_base",
    "prumerge_plus",
    "holov",
    "dart",
}


def _enable_llava15_compression_methods():
    """Make this repository's LLaVA-1.5 compression package importable."""
    root = str(LLAVA15_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _require_path(path, option):
    if path is None:
        raise ValueError(f"{option} is required for this method")
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{option} does not exist: {path}")
    return str(path)


def load_model_with_method(
    base_model,
    method,
    keep_tokens,
    *,
    device="cuda:0",
    tokenselector_bin_path=None,
    visionselector_bin_path=None,
    visionselector_hidden_dim=2048,
):
    method = method.lower()
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported method {method!r}; supported: "
            f"{', '.join(sorted(SUPPORTED_METHODS))}"
        )

    tokenizer, model, image_processor, _ = load_pretrained_model(
        base_model,
        None,
        get_model_name_from_path(base_model),
        device_map=str(device),
    )
    model.eval()

    if method == "vanilla":
        pass
    elif method in {"tokenselector", "rlselector"}:
        from tokenselector.loader_llava import (
            init_token_selector,
            load_token_selector,
        )
        model = init_token_selector(model, mode=0, k=keep_tokens)
        model = load_token_selector(
            model,
            _require_path(tokenselector_bin_path, "--tokenselector-bin-path"),
        )
    elif method == "visionzip":
        from visionzip import visionzip
        print("Applying visionzip to the model...")
        if keep_tokens == 64:
            ## VisoinZip retains 54 dominant tokens and 10 contextual tokens
            model = visionzip(model, dominant=54, contextual=10)
        elif keep_tokens == 128:
            model = visionzip(model, dominant=108, contextual=20)
        elif keep_tokens == 192:
            model = visionzip(model, dominant=162, contextual=30)
        else:
            assert keep_tokens > 5, "keep_tokens must greater than 5 in visionzip!"
            print("!!!!WARNING!!!!")
            print(f"keep_tokens = {keep_tokens} which is not clear configed in visionzip, use contextual=5, dominant=keep_tokens-5")
            model = visionzip(model, dominant=keep_tokens-5, contextual=5)
    elif method == "flowcut":
        from flowcut import flowcut
        print("Applying flowcut to the model...")
        model = flowcut(model, target_num=keep_tokens)
    else:
        _enable_llava15_compression_methods()
        if method == "fastv":
            from compression_method.fastv import apply_fastv_to_llava
            model = apply_fastv_to_llava(model, keep_ratio=keep_tokens / 576)
        elif method == "divprune":
            from compression_method.divprune import apply_divprune_to_llava
            model = apply_divprune_to_llava(model, k=keep_tokens)
        elif method in {"prumerge", "prumerge_base", "prumerge_plus"}:
            from compression_method.prumerge import apply_prumerge_to_llava
            model = apply_prumerge_to_llava(
                model,
                k=keep_tokens,
                adaptive=False,
                plus=method != "prumerge_base",
            )
        elif method == "holov":
            from compression_method.holov import apply_holov_to_llava
            model = apply_holov_to_llava(model, k=keep_tokens)
        elif method == "dart":
            from compression_method.dart import apply_dart_to_llava
            model = apply_dart_to_llava(model, k=keep_tokens)
        elif method == "visionselector":
            from compression_method.selector_model import (
                init_vision_selector,
                load_vision_selector,
            )
            model = init_vision_selector(
                model,
                hidden_dim=visionselector_hidden_dim,
                budgets=keep_tokens / 576,
            )
            model = load_vision_selector(
                model,
                _require_path(
                    visionselector_bin_path, "--visionselector-bin-path"
                ),
            )

    model.eval()
    return model, image_processor, tokenizer

def get_dataset(tokenizer, image_processor, *, data_path, image_folder):
    data_args = SimpleNamespace(
        image_folder=str(image_folder),
        image_processor=image_processor,
        image_aspect_ratio="pad",
        is_multimodal=True,
        mm_use_im_start_end=False
    )
    dataset = LazySupervisedDataset(tokenizer=tokenizer,
                                data_path=str(data_path),
                                data_args=data_args)
    return dataset

def get_model_and_dataloader_for_method(
    base_model,
    method,
    keep_tokens,
    *,
    data_path="playground/data/llava_v1_5_mix665k.json",
    image_folder="playground/data",
    **method_kwargs,
):
    data_path = _require_path(data_path, "--data-path")
    image_folder = _require_path(image_folder, "--image-folder")
    model, image_processor, tokenizer = load_model_with_method(
        base_model, method, keep_tokens, **method_kwargs
    )
    dataset = get_dataset(
        tokenizer,
        image_processor,
        data_path=data_path,
        image_folder=image_folder,
    )
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        num_workers=0,
        pin_memory=False,
        collate_fn=data_collator
    )
    return model, dataloader

class EntropyEarlyStopper:
    def __init__(self, window_size=50, delta=0.01):
        self.window_size = window_size
        self.delta = delta
        self.history = deque(maxlen=window_size)

    def update(self, value):
        self.history.append(value)

        if len(self.history) < self.window_size:
            return False

        first = self.history[0]
        last = self.history[-1]

        relative_change = abs(first - last) / (abs(first) + 1e-8)

        if relative_change < self.delta:
            return True

        return False
    
class EMAMeter:
    def __init__(self, momentum=0.9):
        self.momentum = momentum
        self.value = None

    def update(self, x):
        if self.value is None:
            self.value = x
        else:
            self.value = self.momentum * self.value + (1 - self.momentum) * x
        return self.value
    
def compute_policy_entropy(probs, eps=1e-8):
    """
    Compute the average policy entropy given action probabilities.

    Args:
        probs (torch.Tensor): Tensor of shape (B, N) representing action probabilities.
        eps (float): Small value to avoid log(0).

    Returns:
        float: Average policy entropy.
    """

    p_safe = torch.clamp(probs, min=eps)
    entropy = (-p_safe * torch.log(p_safe)).sum(dim=1).mean().item()
    return entropy
