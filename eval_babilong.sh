#!/usr/bin/env bash
# CUDA_VISIBLE_DEVICES=0 ./script_name.sh
export CUDA_VISIBLE_DEVICES='0'
set -e

DATASET_NAME="RMT-team/babilong"
RESULTS_FOLDER="./experiments/babilong/"
MODEL_NAME="meta-llama/Llama-3.2-1B-Instruct"
TASKS=("qa2" "qa3")
LENGTHS=("0k" "1k" "2k" "4k" "8k")

attn_mlp_checkpoint_path='xxx_distill.pt'
finetune_checkpoint_path='xxx_ft.pt'

# USE_CHAT_TEMPLATE=false
# USE_INSTRUCTION=false
# USE_EXAMPLES=false
# USE_POST_PROMPT=false
# API_URL=""

USE_CHAT_TEMPLATE=true
USE_INSTRUCTION=true
USE_EXAMPLES=true
USE_POST_PROMPT=true
API_URL=""

echo running $MODEL_NAME on "${TASKS[@]}" with "${LENGTHS[@]}"

python experiments/run_model_on_babilong.py \
    --results_folder "$RESULTS_FOLDER" \
    --dataset_name "$DATASET_NAME" \
    --model_name "$MODEL_NAME" \
    --tasks "${TASKS[@]}" \
    --lengths "${LENGTHS[@]}" \
    $( [ "$USE_CHAT_TEMPLATE" == true ] && echo "--use_chat_template" ) \
    $( [ "$USE_INSTRUCTION" == true ] && echo "--use_instruction" ) \
    $( [ "$USE_EXAMPLES" == true ] && echo "--use_examples" ) \
    $( [ "$USE_POST_PROMPT" == true ] && echo "--use_post_prompt" ) \
    --api_url "$API_URL" \
    --attn_mlp_checkpoint_path $attn_mlp_checkpoint_path \
    --finetune_checkpoint_path $finetune_checkpoint_path \
    --system_prompt "You are a helpful AI assistant." \