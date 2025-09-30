#!/bin/bash
export CUDA_VISIBLE_DEVICES=7
SCRIPT_DIR=$(dirname "$0")

DATA_PATH="/data1/fcl/workspace/2024_71/241211_reversible_llm/250425_mcqs/mmlu/all/test-00000-of-00001_format.jsonl"

MODEL_PATHS=(
    "/data1/fcl/workspace/2024_71/241211_reversible_llm/model/1216/checkpoint-11000"
)

OUT_PATHS=(
    "$SCRIPT_DIR/eval_result_mmlu/mmlu_1216_bayesian2.jsonl"
)

if [ ${#MODEL_PATHS[@]} -ne ${#OUT_PATHS[@]} ]; then
    echo "错误：模型路径和输出路径数量不匹配！"
    exit 1
fi

echo "开始批量评估所有模型..."
for i in "${!MODEL_PATHS[@]}"; do
    MODEL_PATH="${MODEL_PATHS[$i]}"
    OUT_PATH="${OUT_PATHS[$i]}"
    
    echo -e "\n=================================================="
    echo "正在评估模型: $MODEL_PATH"
    echo "输出将保存到: $OUT_PATH"
    
    OUT_DIR=$(dirname "$OUT_PATH")
    mkdir -p "$OUT_DIR"
    
    python "$SCRIPT_DIR/auto_eval_bigpt_bayesian2.py" \
        --model_path "$MODEL_PATH" \
        --data_path "$DATA_PATH" \
        --out_path "$OUT_PATH"
    
    if [ $? -eq 0 ]; then
        echo "成功完成评估: $MODEL_PATH"
    else
        echo "评估失败: $MODEL_PATH"
    fi
done

echo -e "\n所有评估完成！"