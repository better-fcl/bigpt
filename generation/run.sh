#!/bin/bash
# env 35bigpt

export CUDA_VISIBLE_DEVICES=4,5,6,7
NUM_PER_NODE=4
SCRIPT_DIR=$(dirname "$(realpath "$0")")
WORKSPACE=/data/wp/2024_35wp/workspace/241227/LLaMA-Factory
CUTOFF_LEN=1024
BATCH_SIZE=4
EPOCH=10
SAVE_STEP=100
LOG_STEP=20
PREPROCESSING=8
TRAIN_TYPE=sft
START_MODEL=/data/wp/2024_35wp/workspace/241227/LLaMA-Factory/from/pt_model_20241216_1708/checkpoint-11000
DATASET_DIR=/data/wp/2024_35wp/workspace/241227/LLaMA-Factory/data/tabmwp/sft_250115_bi
TRAINSET=train
VALSET=val
CURRENT_DATETIME=$(date +"%Y%m%d_%H%M")
SAVE_DIR=${SCRIPT_DIR}/saves
LOG_DIR=${SCRIPT_DIR}/log
mkdir -p "${LOG_DIR}"
mkdir -p "${SAVE_DIR}"
LOG_FILE=${LOG_DIR}/${TRAIN_TYPE}_model_${CURRENT_DATETIME}.log
CACHE_DIR=${WORKSPACE}/cache
TRAIN_FILE=/data/wp/2024_35wp/workspace/241227/LLaMA-Factory/src/train.py
TEMPLATE=default

nohup torchrun --nproc_per_node ${NUM_PER_NODE} \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr 127.0.0.1 \
    --master_port 26881 \
    ${TRAIN_FILE} \
    --stage ${TRAIN_TYPE} \
    --do_train \
    --model_name_or_path ${START_MODEL} \
    --dataset ${TRAINSET} \
    --eval_dataset ${VALSET} \
    --dataset_dir ${DATASET_DIR} \
    --template ${TEMPLATE} \
    --finetuning_type lora \
    --lora_target all \
    --output_dir ${SAVE_DIR} \
    --cache_dir ${CACHE_DIR} \
    --overwrite_cache \
    --overwrite_output_dir \
    --cutoff_len ${CUTOFF_LEN} \
    --max_samples 1000000000000 \
    --preprocessing_num_workers ${PREPROCESSING} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --per_device_eval_batch_size ${BATCH_SIZE} \
    --gradient_accumulation_steps 1 \
    --lr_scheduler_type cosine \
    --logging_steps ${LOG_STEP} \
    --warmup_steps 20 \
    --warmup_ratio 0.1 \
    --save_steps ${SAVE_STEP} \
    --eval_steps ${SAVE_STEP} \
    --eval_strategy steps \
    --learning_rate 1.0e-5 \
    --num_train_epochs ${EPOCH} \
    --ddp_timeout 180000000 \
    --plot_loss \
    --bf16 > ${LOG_FILE} 2>&1 &
