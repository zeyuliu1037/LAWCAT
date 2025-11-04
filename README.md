![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)
[![arxiv](http://img.shields.io/badge/arxiv-2509.18467-yellow.svg)](https://arxiv.org/abs/2509.18467)
## [EMNLP 2025 Findings] LAWCAT: Efficient Distillation from Quadratic to Linear Attention with Convolution across Tokens for Long Context Modeling
This is the official repository of LAWCAT, accepted in EMNLP 2025 Findings.
## Schematic comparison of Softmax Attention, LAWCAT, Vanilla Linear Attention

<p align="center">
  <img src="figs/overall.png" alt="figs/overall.png" style="width:80%;"/>
</p>

## Requirements

- Python 3.10
- [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)
- Please check environment.yaml for other dependencies.
   
## Directory Structure (Adapted from [LoLCATs](https://github.com/HazyResearch/lolcats))

### configs
- Config files for models and experiments.

### datasets
- Constructed passkey retrieval and NIAH datasets

### experiments
- For NIAH (RULER) and BABILong benchmark
- Adapted from [MInference](https://github.com/microsoft/MInference).

### src
- Main code
- We add dataloaders for passkey retrieval, NIAH, and BABILong task in `src/dataloaders`.
- We add `src/model/linear_attention/linear_window_attention_sw_gla.py` as the main implementation of the LAWCAT.

### distill_ft_example.py 
- We show some example scripts for training

```
export CUDA_VISIBLE_DEVICES='0'
python distill_llama.py \
--model_config distill_llama3_2_1b_wsw0_fd32_gla_woCV_rep1_woSiLU_map2_idt_norm_ins_QK \ # Model config name
--distill_config distill_passkey_1208_xent0_mse1000_lr1e-2 \                             # Distillation config name
--finetune_config finetune_lora_qkvo_passkey_1208 \                                      # Fine-tuning config name
--eval_config eval_alpaca_clean \
--lk_zero_init \
--verbose --seed 0 --replicate 0 \
--no_init_eval \
```

## Main Results

<p align="center">
  <img src="figs/passkey_retrieval_accuracy_llama.png" alt="figs/passkey_retrieval_accuracy_llama.png" style="width:80%;"/>
</p>

<p align="center">
  <img src="figs/passkey_retrieval_accuracy_mistral.png" alt="figs/passkey_retrieval_accuracy_mistral.png" style="width:80%;"/>
</p>

<p align="center">
  <img src="figs/fig.png" alt="figs/fig.png" style="width:50%;"/>
</p>

## Citing
Please consider citing our paper if you find this repository useful.
```
@misc{liu2025lawcatefficientdistillationquadratic,
      title={LAWCAT: Efficient Distillation from Quadratic to Linear Attention with Convolution across Tokens for Long Context Modeling}, 
      author={Zeyu Liu and Souvik Kundu and Lianghao Jiang and Anni Li and Srikanth Ronanki and Sravan Bodapati and Gourav Datta and Peter A. Beerel},
      year={2025},
      eprint={2509.18467},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2509.18467}, 
}
```
## Acknowledgments
The code for this project references the following previous work:

[LoLCATs](https://github.com/HazyResearch/lolcats)

[MInference](https://github.com/microsoft/MInference)

[FLA](https://github.com/fla-org/flash-linear-attention).
