#!/bin/bash
# nohup bash script_qwen.sh > /mnt/hdd/weiliu/student/xhm/Qwen_logs/visionselector_dataset%50-2e-3-sn100-k0.1-seed42.out &
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SEED="${SEED:-42}"
MODE="${MODE:-0}"
# Use four GPUs by default. Override when launching, for example:
# GPU_IDS=2,3 bash tokenselector/script_qwen.sh
GPU_IDS="${GPU_IDS:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
IFS=',' read -r -a GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS="${#GPU_ARRAY[@]}"

# Keep the original effective batch size (64 * 2 = 128) when possible.
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-32}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-$(((4 + NUM_GPUS - 1) / NUM_GPUS))}"

echo "Launching Qwen token-selector training on GPUs: $CUDA_VISIBLE_DEVICES"
echo "Per-device batch size: $PER_DEVICE_TRAIN_BATCH_SIZE; gradient accumulation: $GRADIENT_ACCUMULATION_STEPS"
export HF_HOME="/scratch/weiliu87/student/xhm/hf"

sample_num=50
lr=2e-3
# 0:gumbel top k 1:bernoulli 2:multinomial
mode=$MODE
keep_ratio=0.1
lambda_r=0.01
data_json=cambrian_737k%15
selector_mode=linear
other_cfg=seed$SEED

echo "Start time: $(date)"
torchrun --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" \
        /scratch/weiliu87/student/xhm/LLaVA/llava/train/train_token_selector_qwen.py \
        --seed $SEED \
        --mode $mode \
        --keep_ratio $keep_ratio \
        --sample_num $sample_num \
        --alpha_pg_loss 1.0 \
        --lambda_r $lambda_r \
        --learning_rate $lr \
        --logging_dir "/scratch/weiliu87/student/xhm/LLaVA/logs/qwen-token-selector-$data_json-k$keep_ratio-lambda$lambda_r-sn$sample_num-$lr-mode$mode-$selector_mode$other_cfg" \
        --output_dir "/scratch/weiliu87/student/xhm/LLaVA/checkpoints/qwen-v2.5-7b-$data_json-k$keep_ratio-lambda$lambda_r-sn$sample_num-$lr-mode$mode-$selector_mode$other_cfg" \
        --weight_decay 0. \
        --warmup_ratio 0.01 \
        --local_rank 0 \
        --save_steps 10 \
        --eval_steps 10 \
        --model_name_or_path "Qwen/Qwen2.5-VL-7B-Instruct" \
        --data_flatten True \
        --data_path "/scratch/weiliu87/student/xhm/LLaVA/playground/Cambrian737k_images_only.jsonl" \
        --dataset_use "cambrian_737k%15" \
        --image_folder "/scratch/weiliu87/student/xhm/LLaVA/playground/data" \
        --bf16 True \
        --tune_selector True \
        --num_train_epochs 1 \
        --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
        --per_device_eval_batch_size 4 \
        --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
        --eval_strategy "no" \
        --save_strategy "steps" \
        --save_total_limit 1 \
        --lr_scheduler_type "cosine" \
        --logging_steps 1 \
        --tf32 True \
        --model_max_length 2048 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --report_to "none"

echo "End time: $(date)"