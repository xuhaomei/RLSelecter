# RLSelector

**RLSelector: Downstream-Aligned Discrete Visual Token Selection for Efficient Large Vision-Language Models**

Haomei Xu, Jinhe Bi, Wei Liu, Yixiong Zou, Zhiying Deng, Debin Liu, and Ruixuan Li · *Knowledge-Based Systems*

RLSelector learns which visual tokens to retain before they enter the language model. During training, a lightweight linear scorer samples hard, fixed-size subsets with Gumbel Top-k. The negative autoregressive loss of the frozen backbone provides the reward for updating the scorer. At inference, deterministic top-k selection lets the same checkpoint run at different token budgets.

| Backbone | Selector placement | Training budget | Base weights |
| --- | --- | --- | --- |
| LLaVA-1.5-7B | After the vision encoder, before the multimodal projector | 32 tokens per image | [Hugging Face](https://huggingface.co/liuhaotian/llava-v1.5-7b) |
| Qwen2.5-VL-7B-Instruct | After the vision merger, before the language model | 10% of visual tokens per image | [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |

## Installation

Run the examples from the repository root on Linux with a CUDA GPU. The package pins PyTorch 2.4.0 and Transformers 4.50.0. The selector imports Decord for its data utilities. Training and the Qwen inference example use FlashAttention 2.

```bash
git clone https://github.com/xuhaomei/LLaVA.git
cd LLaVA
conda create -n rlselector python=3.10 -y
conda activate rlselector
python -m pip install -e . 'numpy<2' decord

# For training
python -m pip install -e '.[train]'

# For training or the Qwen inference example
python -m pip install ninja wheel
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Inference

Each example takes a backbone-specific `token_selector.bin` checkpoint. The backbone weights come from Hugging Face. To produce a selector checkpoint, follow [Training](#training).

### LLaVA-1.5-7B

Use the included example image and retain 32 visual tokens. Replace `LLAVA_SELECTOR` with the path to your trained LLaVA selector.

```bash
LLAVA_SELECTOR=/path/to/llava/token_selector.bin
test -s "$LLAVA_SELECTOR" && \
mkdir -p outputs && \
printf '%s\n' '{"question_id":1,"image":"waterview.jpg","text":"Describe this image briefly."}' > outputs/questions.jsonl && \
CUDA_VISIBLE_DEVICES=0 python -m llava.eval.model_vqa \
  --model-path liuhaotian/llava-v1.5-7b \
  --tokenselector-bin-path "$LLAVA_SELECTOR" --tokenselector-k 32 \
  --image-folder llava/serve/examples --question-file outputs/questions.jsonl \
  --answers-file outputs/llava_answers.jsonl --conv-mode vicuna_v1 --temperature 0
```

### Qwen2.5-VL-7B-Instruct

Set the path to your trained Qwen selector. This example retains 10% of the visual tokens and generates one token as a quick check.

```bash
QWEN_SELECTOR=/path/to/qwen/token_selector.bin
CUDA_VISIBLE_DEVICES=0 python - "$QWEN_SELECTOR" <<'PY'
from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from tokenselector import init_token_selector_qwen, load_token_selector_qwen

selector_path = Path(sys.argv[1])
if not selector_path.is_file():
    raise FileNotFoundError(selector_path)

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2",
    device_map={"": "cuda:0"},
)
init_token_selector_qwen(model, mode=0, keep_ratio=0.10)
load_token_selector_qwen(model, str(selector_path))
model.eval()

processor = AutoProcessor.from_pretrained(model_id)
image = Image.open("llava/serve/examples/waterview.jpg").convert("RGB")
messages = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "Describe this image briefly."},
]}]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, do_sample=False, max_new_tokens=1)
generated = output[:, inputs.input_ids.shape[1]:]
print(processor.batch_decode(generated, skip_special_tokens=True)[0])
PY
```

## Training

The main paper setting uses `--mode 0`, seed `42`, 50 sampled subsets per input, and one epoch with a frozen backbone. The examples use four GPUs with a per-device batch size of 16 and two gradient accumulation steps for an effective batch size of 128. For fewer GPUs, adjust `--nproc_per_node` and `--gradient_accumulation_steps` together.

Prepare the annotations and images locally. Filter out examples with missing images before subsampling. The LLaVA command samples 15% of the provided [LLaVA-1.5 instruction mixture](https://github.com/haotian-liu/LLaVA#visual-instruction-tuning). The Qwen dataset name `cambrian_737k%15` samples 15% of the configured [Cambrian-737K annotations](https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/tree/main/jsons).

### Train the LLaVA selector

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 torchrun --standalone --nproc_per_node=4 \
  llava/train/train_token_selector.py \
  --model_name_or_path liuhaotian/llava-v1.5-7b \
  --vision_tower openai/clip-vit-large-patch14-336 \
  --mm_projector_type mlp2x_gelu --mm_vision_select_layer -2 \
  --mm_use_im_start_end False --mm_use_im_patch_token False \
  --version v1 --image_aspect_ratio pad --lazy_preprocess True \
  --group_by_modality_length True \
  --data_path /path/to/llava_images_only.json --image_folder /path/to/llava/images \
  --data_usage 0.15 --output_dir checkpoints/rlselector-llava \
  --mode 0 --k 32 --seed 42 --sample_num 50 --learning_rate 2e-2 \
  --num_train_epochs 1 --per_device_train_batch_size 16 --gradient_accumulation_steps 2 \
  --lr_scheduler_type cosine --warmup_ratio 0.01 --weight_decay 0 \
  --bf16 True --tf32 True --gradient_checkpointing True --model_max_length 2048 \
  --eval_strategy no --save_strategy epoch --report_to none
```

### Train the Qwen selector

Set `CAMBRIAN_737K["annotation_path"]` and `CAMBRIAN_737K["data_path"]` in [`tokenselector/data_qwen.py`](tokenselector/data_qwen.py) to the filtered annotation file and image root. The dataset loader reads those paths from the `cambrian_737k` entry.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 torchrun --standalone --nproc_per_node=4 \
  llava/train/train_token_selector_qwen.py \
  --model_name_or_path Qwen/Qwen2.5-VL-7B-Instruct \
  --dataset_use 'cambrian_737k%15' --data_flatten True --tune_selector True \
  --output_dir checkpoints/rlselector-qwen \
  --mode 0 --selector_mode linear --keep_ratio 0.10 --seed 42 \
  --sample_num 50 --learning_rate 2e-3 --num_train_epochs 1 \
  --per_device_train_batch_size 16 --gradient_accumulation_steps 2 \
  --lr_scheduler_type cosine --warmup_ratio 0.01 --weight_decay 0 \
  --bf16 True --tf32 True --gradient_checkpointing True --model_max_length 2048 \
  --eval_strategy no --save_strategy epoch --report_to none
```

Use the `token_selector.bin` file inside the final `checkpoint-*` directory under the corresponding output path. For the exact Plackett–Luce ablation, rerun training with `--mode 3`.

## Evaluation

For local LLaVA evaluation, pass a benchmark question file and image directory to the inference command above. The [LLaVA evaluation guide](docs/Evaluation.md) describes dataset preparation and scoring for the included scripts. Set `--tokenselector-k` for LLaVA or `keep_ratio` when initializing the Qwen selector to evaluate different inference budgets with the same checkpoint.

The paper uses [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). Running the full paper benchmark suite requires an lmms-eval adapter that calls the RLSelector loaders in [`tokenselector/loader.py`](tokenselector/loader.py).

## Citation

```bibtex
@unpublished{xu_rlselector,
  title  = {{RLSelector}: Downstream-Aligned Discrete Visual Token Selection for Efficient Large Vision-Language Models},
  author = {Xu, Haomei and Bi, Jinhe and Liu, Wei and Zou, Yixiong and Deng, Zhiying and Liu, Debin and Li, Ruixuan},
  note   = {Accepted for publication in Knowledge-Based Systems}
}
```

## Acknowledgments and license

The LLaVA implementation is based on [LLaVA](https://github.com/haotian-liu/LLaVA). See the [original LLaVA README](README_LLaVA.md) for the upstream documentation and citations. The Qwen implementation uses [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) through Transformers.

See [LICENSE](LICENSE) for Apache-2.0 code licensing. Datasets and pretrained model weights are subject to their respective upstream terms.
