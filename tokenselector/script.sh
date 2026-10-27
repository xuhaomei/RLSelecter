#!/bin/bash
# nohup bash script.sh > /mnt/hdd/weiliu/student/xhm/LLaVA_logs/mix665k-shuffled-2e-2-sn50-k16-seed42.out &
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SEED="${SEED:-42}"
MODE="${MODE:-0}"
# Use four GPUs by default. Override when launching, for example:
# GPU_IDS=2,3 bash tokenselector/script.sh
GPU_IDS="${GPU_IDS:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
IFS=',' read -r -a GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS="${#GPU_ARRAY[@]}"

# Keep the original effective batch size (16 * 8 = 128) when possible.
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-16}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-$(((8 + NUM_GPUS - 1) / NUM_GPUS))}"

echo "Launching token-selector training on GPUs: $CUDA_VISIBLE_DEVICES"
echo "Per-device batch size: $PER_DEVICE_TRAIN_BATCH_SIZE; gradient accumulation: $GRADIENT_ACCUMULATION_STEPS"
export HF_HOME="/scratch/weiliu87/student/xhm/hf"

sample_num=50
lr=2e-2
# 0:gumbel top k 1:bernoulli 2:multinomial
mode=$MODE
k=32
lambda_r=0.01
# data_json=Cambrian737k
# data_path="/mnt/hdd/weiliu/student/xhm/data/cambrian_737k/Cambrian737k_shuffled.json"
# image_folder="/mnt/hdd/weiliu/student/xhm/data/cambrian_737k"
data_json=mix665k
data_path="/scratch/weiliu87/student/xhm/LLaVA/playground/llava_v1_5_mix665k_images_only.json"
image_folder="/scratch/weiliu87/student/xhm/LLaVA/playground/data"
selector_mode=linear
other_cfg=seed$SEED

echo "Start time: $(date)"
# --tokenselector_bin_path "/home/weiliu/student/xhm/LLaVA/checkpoints/llava-v1.5-7b-mix665k_shuffled-k32-lambda0.01-sn50-2e-2-mode0-linearseed3/checkpoint-990/token_selector.bin" \
torchrun --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" \
        /scratch/weiliu87/student/xhm/LLaVA/llava/train/train_token_selector.py \
        --seed $SEED \
        --mode $mode\
        --k $k\
        --sample_num $sample_num \
        --alpha_pg_loss 1.0 \
        --lambda_r $lambda_r \
        --learning_rate $lr \
        --logging_dir "/scratch/weiliu87/student/xhm/LLaVA/logs/llava-token-selector-$data_json-k$k-lambda$lambda_r-sn$sample_num-$lr-mode$mode-$selector_mode$other_cfg" \
        --output_dir "/scratch/weiliu87/student/xhm/LLaVA/checkpoints/llava-v1.5-7b-$data_json-k$k-lambda$lambda_r-sn$sample_num-$lr-mode$mode-$selector_mode$other_cfg" \
        --weight_decay 0. \
        --warmup_ratio 0.01 \
        --local_rank 0 \
        --save_steps 10 \
        --eval_steps 20 \
        --model_name_or_path "liuhaotian/llava-v1.5-7b" \
        --vision_tower "openai/clip-vit-large-patch14-336" \
        --pretrain_mm_mlp_adapter "/scratch/weiliu87/student/xhm/LLaVA/checkpoints/mm_projector.bin" \
        --version "v1" \
        --data_path $data_path \
        --data-usage 0.15 \
        --image_folder $image_folder \
        --mm_projector_type "mlp2x_gelu" \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --image_aspect_ratio "pad" \
        --group_by_modality_length True \
        --bf16 True \
        --num_train_epochs 1 \
        --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
        --per_device_eval_batch_size 4 \
        --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
        --evaluation_strategy "no" \
        --save_strategy "steps" \
        --save_total_limit 1 \
        --lr_scheduler_type "cosine" \
        --logging_steps 1 \
        --tf32 True \
        --model_max_length 2048 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --lazy_preprocess True \
        --report_to "none"

echo "End time: $(date)"