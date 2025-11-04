# For passkey retrieval task
export CUDA_VISIBLE_DEVICES='0'
python distill_llama.py --model_config distill_llama3_2_1b_wsw0_fd32_gla_woCV_rep1_woSiLU_map2_idt_norm_ins_QK \
--distill_config distill_passkey_1208_xent0_mse1000_lr1e-2 \
--finetune_config finetune_lora_qkvo_passkey_1208 \
--eval_config eval_alpaca_clean \
--lk_zero_init \
--verbose --seed 0 --replicate 0 \
--no_init_eval \


# For NIAH task
export CUDA_VISIBLE_DEVICES='0'
python distill_llama.py --model_config distill_llama3_2_1b_wsw0_fd32_gla_woCV_rep1_woSiLU_map2_idt_norm_ins_QK \
--distill_config distill_niah3_mix1_1k_1208_xent0_mse1000_lr1e-2 \
--finetune_config finetune_lora_qkvo_niah3_mix1_1k_1k \
--eval_config eval_alpaca_clean \
--lk_zero_init \
--verbose --seed 0 --replicate 0 \
--no_init_eval \


# For Babilong task
export CUDA_VISIBLE_DEVICES='0'
python distill_llama.py --model_config distill_llama3_2_1b_wsw0_fd32_gla_woCV_rep1_woSiLU_map2_idt_norm_ins_QK \
--distill_config distill_babi_w_q23_1k_lr1e-2_b2 \
--finetune_config finetune_lora_qkvo_babi_w_q23_1k \
--eval_config eval_alpaca_clean \
--lk_zero_init \
--verbose --seed 0 --replicate 0 \
--no_init_eval \