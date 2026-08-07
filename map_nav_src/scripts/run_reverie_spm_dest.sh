#!/usr/bin/env bash

# Run this script from map_nav_src. Replace these paths for your environment.
DATA_ROOT=../datasets
DEST_ROOM_TYPE_FILE=${DATA_ROOT}/REVERIE/annotations/REVERIE_dest_room_type.json
ROOM_TYPE_FEAT_FILE=../RT-prompt-RecBERT-main/obj_stat/room_type_feat.tsv
BERT_CKPT_FILE=${DATA_ROOT}/REVERIE/exprs_map/pretrain/cmt-vitbase-mlm.mrc.sap.og-init.lxmert-aug.speaker/ckpts/model_step_24000.pt

mode=train  # train or test
gpu=0

train_alg=dagger

features=vitbase
ft_dim=768
obj_features=vitbase
obj_ft_dim=768

ngpus=1
seed=0
batch_size=4

pred_horizon=3
multistep_loss_gamma=0.8
world_model_beta=0.0

name=${train_alg}-${features}-spm-dest-seed.${seed}
name=${name}-k${pred_horizon}-g${multistep_loss_gamma}-beta${world_model_beta}
outdir=${DATA_ROOT}/REVERIE/exprs_map/finetune/${name}
resume_file=${outdir}/ckpts/best_val_unseen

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

      --batch_size ${batch_size}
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

      --use_spm_dest_room
      --dest_room_type_file ${DEST_ROOM_TYPE_FILE}
      --room_type_feat_file ${ROOM_TYPE_FEAT_FILE}
      --room_type_feat_size 2048
      --pred_horizon ${pred_horizon}
      --multistep_loss_gamma ${multistep_loss_gamma}
      --world_model_beta ${world_model_beta}
      --pre_action_loss_weight 1.0"

if [ "${mode}" = "train" ]; then
  CUDA_VISIBLE_DEVICES=${gpu} python reverie/main_nav_obj.py ${flag} \
        --bert_ckpt_file ${BERT_CKPT_FILE} \
        --eval_first
else
  CUDA_VISIBLE_DEVICES=${gpu} python reverie/main_nav_obj.py ${flag} \
        --resume_file ${resume_file} \
        --test --submit
fi
