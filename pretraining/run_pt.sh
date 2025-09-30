#!/bin/bash
# conda env protein
# 8b-reversed-/mnt/nvme0n1/fcl/pt_model_20241214_2231/checkpoint-11000        shaungxiang text
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
WORKSPACE=/mnt/nvme2n1/fcl
SAVE_SPACE=/mnt/nvme0n1/fcl
CUTOFF_LEN=3072
BATCH_SIZE=2
SAVE_STEP=1000
EPOCH=1
PREPROCESSING=32
TRAIN_TYPE=pt

# send.sh
START_MODEL=/mnt/nvme0n1/fcl/pt_model_20241214_2231/checkpoint-11000
# send.sh
DATASET_DIR=/mnt/nvme1n1/fcl/dataset/pt_241216
TRAINSET=241216_train
VALSET=241216_val


CURRENT_DATETIME=$(date +"%Y%m%d_%H%M")
SAVE_DIR=$SAVE_SPACE/${TRAIN_TYPE}_model_${CURRENT_DATETIME}
LOG_FILE=${WORKSPACE}/log/${TRAIN_TYPE}_model_${CURRENT_DATETIME}.log
CACHE_DIR=${WORKSPACE}/cache
HOST_FILE=${WORKSPACE}/bash/hostfile
TRAIN_FILE=/mnt/nvme2n1/fcl/src/LLaMA-Factory/src/train.py
DEEPSPEED=/mnt/nvme2n1/fcl/src/LLaMA-Factory/examples/deepspeed/ds_z3_config.json

deepspeed --num_nodes=4 --hostfile=${HOST_FILE} ${TRAIN_FILE} \
    --deepspeed ${DEEPSPEED} \
    --stage ${TRAIN_TYPE} \
    --do_train \
    --model_name_or_path ${START_MODEL} \
    --dataset ${TRAINSET} \
    --eval_dataset ${VALSET} \
    --dataset_dir ${DATASET_DIR} \
    --finetuning_type full \
    --output_dir ${SAVE_DIR} \
    --cache_dir ${CACHE_DIR} \
    --overwrite_cache \
    --overwrite_output_dir \
    --cutoff_len ${CUTOFF_LEN} \
    --max_samples 900000000 \
    --preprocessing_num_workers ${PREPROCESSING} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --per_device_eval_batch_size ${BATCH_SIZE} \
    --gradient_accumulation_steps 1 \
    --lr_scheduler_type cosine \
    --logging_steps 200 \
    --warmup_steps 20 \
    --warmup_ratio 0.1 \
    --save_steps ${SAVE_STEP} \
    --eval_steps ${SAVE_STEP} \
    --eval_strategy steps \
    --learning_rate 1.0e-5 \
    --num_train_epochs ${EPOCH} \
    --ddp_timeout 180000000 \
    --plot_loss \
    --fp16 > ${LOG_FILE} 2>&1 &
