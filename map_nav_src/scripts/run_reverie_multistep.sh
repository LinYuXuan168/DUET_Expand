#!/usr/bin/env bash

DATA_ROOT=../datasets

train_alg=dagger

features=vitbase
ft_dim=768
obj_features=vitbase
obj_ft_dim=768

ngpus=1
seed=0

pred_horizon=3
multistep_loss_gamma=0.8
world_model_beta=3.0
vae_ckpt_file=${DATA_ROOT}/REVERIE/pretrain_cvae/vae_latent_768.pth
bert_ckpt_file=${DATA_ROOT}/REVERIE/exprs_map/pretrain/cmt-vitbase-mlm.mrc.sap.og-init.lxmert-aug.speaker/ckpts/model_step_24000.pt

name=${train_alg}-${features}
name=${name}-seed.${seed}
name=${name}-multistep-k${pred_horizon}-g${multistep_loss_gamma}-beta${world_model_beta}

outdir=${DATA_ROOT}/REVERIE/exprs_map/finetune/${name}

flag="--root_dir ${DATA_ROOT}
      --dataset reverie
      --output_dir ${outdir}
      --world_size ${ngpus}
      --seed ${seed}
      --tokenizer bert

      --enc_full_graph
      --graph_sprels
      --fusion dynamic
      --multi_endpoints

      --dagger_sample sample

      --train_alg ${train_alg}

      --num_l_layers 9
      --num_x_layers 4
      --num_pano_layers 2

      --max_action_len 15
      --max_instr_len 200
      --max_objects 20

      --batch_size 4
      --lr 1e-5
      --iters 200000
      --log_every 2000
      --optim adamW

      --features ${features}
      --obj_features ${obj_features}
      --image_feat_size ${ft_dim}
      --angle_feat_size 4
      --obj_feat_size ${obj_ft_dim}

      --ml_weight 0.2

      --feat_dropout 0.4
      --dropout 0.5

      --gamma 0.

      --use_world_model
      --vae_ckpt_file ${vae_ckpt_file}
      --pred_horizon ${pred_horizon}
      --multistep_loss_gamma ${multistep_loss_gamma}
      --world_model_beta ${world_model_beta}"

# train
CUDA_VISIBLE_DEVICES='1' python reverie/main_nav_obj.py $flag \
      --bert_ckpt_file ${bert_ckpt_file} \
      --eval_first

# test
CUDA_VISIBLE_DEVICES='1' python reverie/main_nav_obj.py $flag \
      --resume_file ${outdir}/ckpts/best_val_unseen \
      --test --submit
