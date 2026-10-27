import argparse
import sys
import os
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from llava.train.train_qwen import train
import torch
from transformers import set_seed


def parse_seed():
    """Read --seed early while leaving all arguments for the HF parser."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()
    return args.seed


if __name__ == "__main__":
    torch.autograd.set_detect_anomaly(True)
    seed = parse_seed()
    set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train(attn_implementation="flash_attention_2")
