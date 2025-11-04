attn_mlp_checkpoint_path='xxx_distill.pt'
finetune_checkpoint_path='xxxx_ft.pt'
export CUDA_VISIBLE_DEVICES='0'
export TOKENIZERS_PARALLELISM=false
python3 experiments/passkey_retrivial.py \
        --context_size 32768 \
        --base_model meta-llama/Meta-Llama-3-8B \
        --max_tokens 32768 \
        --interval 1024 \
        --num_tests 100 \
        --attn_mlp_checkpoint_path $attn_mlp_checkpoint_path \
        --finetune_checkpoint_path $finetune_checkpoint_path \