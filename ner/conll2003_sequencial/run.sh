#!/bin/bash

# conda env reversible
CURRENT_TIME=$(date +"%Y-%m-%d_%H-%M")
SCRIPT_DIR="$(dirname "$(realpath "$0")")"

export CUDA_VISIBLE_DEVICES=2

TRAIN_DATA="${SCRIPT_DIR}/eng.train"
VALIDATION_DATA="${SCRIPT_DIR}/eng.testa"
TEST_DATA="${SCRIPT_DIR}/eng.testb"

MODEL_PATH="/data1/fcl/workspace/from_71/241211_reversible_llm/pt_qwen3_17b/saves/checkpoint-129113"
# MODEL_TYPE="llama321b_reversible-pt_sft-qa"
MODEL_TYPE="qwen3_bidirectional_ner"
FINETUNING_WAY="lora_qv"
# FINETUNING_WAY="only_score"

EVAL_STEPS=200
SAVE_STEPS=200
METRIC_FOR_BEST_MODEL="f1"
BATCH_SIZE=16

PYTHON_FILE="${SCRIPT_DIR}/ner_with_sequence_qwen3.py"

WORKSPACE="${SCRIPT_DIR}/${CURRENT_TIME}_${MODEL_TYPE}_bsz${BATCH_SIZE}_${FINETUNING_WAY}"
SAVE_PATH="${WORKSPACE}/saves"
FINAL_SAVE_PATH="${WORKSPACE}/best_model"
mkdir -p "$SAVE_PATH"
mkdir -p "$FINAL_SAVE_PATH"

LOG_FILE="${WORKSPACE}/training_log_${CURRENT_TIME}.log"
mkdir -p "$(dirname "$LOG_FILE")"
ls -ld $(dirname "$LOG_FILE") >> "$LOG_FILE" 2>&1

# # Ensure the log file is created
# touch "$LOG_FILE"
echo "=== Script Content ===" >> "$LOG_FILE"
cat "$0" >> "$LOG_FILE"
echo "======================" >> "$LOG_FILE"

nohup python $PYTHON_FILE \
  --train_data $TRAIN_DATA \
  --validation_data $VALIDATION_DATA \
  --test_data $TEST_DATA \
  --model_path $MODEL_PATH \
  --save_path $SAVE_PATH \
  --final_save_path $FINAL_SAVE_PATH \
  --eval_steps $EVAL_STEPS \
  --save_steps $SAVE_STEPS \
  --metric_for_best_model $METRIC_FOR_BEST_MODEL \
  --finetuning_way $FINETUNING_WAY \
  --learning_rate 2e-4 \
  --batch_size $BATCH_SIZE \
  --num_train_epochs 10 \
  --seed 331  >> "$LOG_FILE" 2>&1 &  # Append nohup output to the same log file

echo "Training started. Log is being saved to $LOG_FILE"