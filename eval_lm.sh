export CUDA_VISIBLE_DEVICES='0'
attn_mlp_checkpoint_path='xxx_distill.pt'
finetune_checkpoint_path='xxxx_ft.pt'
TASKS=("piqa" "arc_easy" "arc_challenge" "hellaswag" "winogrande")

for task in ${TASKS[@]}; do
echo $task
python eval_lm_harness.py \
    --model_type lolcats_ckpt \
    --attn_mlp_checkpoint_path $attn_mlp_checkpoint_path \
    --finetune_checkpoint_path $finetune_checkpoint_path \
    --task $task --num_shots 0  --no_cache --verbose --no_wandb
done 