#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${DATA_ROOT:-../datasets}
MODE=${MODE:-train}
CUDA_DEVICE=${CUDA_DEVICE:-0}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-8}
DEST_ROOM_TYPE_FILE=${DEST_ROOM_TYPE_FILE:-}
ROOM_TYPE_FEAT_FILE=${ROOM_TYPE_FEAT_FILE:-../RT-prompt-RecBERT-main/obj_stat/room_type_feat.tsv}
BERT_CKPT_FILE=${BERT_CKPT_FILE:-${DATA_ROOT}/R2R/exprs_map/pretrain/cmt-vitbase-mlm.mrc.sap-init.lxmert-aug.speaker/ckpts/model_step_82500.pt}

NAME=dagger-vitbase-spm-dest-seed.${SEED}
OUTDIR=${OUTDIR:-${DATA_ROOT}/R2R/exprs_map/finetune/${NAME}}

ARGS=(
  --root_dir "${DATA_ROOT}"
  --dataset r2r
  --output_dir "${OUTDIR}"
  --world_size 1
  --seed "${SEED}"
  --tokenizer bert
  --enc_full_graph
  --graph_sprels
  --fusion dynamic
  --expert_policy spl
  --train_alg dagger
  --num_l_layers 9
  --num_x_layers 4
  --num_pano_layers 2
  --max_action_len 15
  --max_instr_len 200
  --batch_size "${BATCH_SIZE}"
  --lr 1e-5
  --iters 200000
  --log_every 1000
  --optim adamW
  --features vitbase
  --image_feat_size 768
  --angle_feat_size 4
  --ml_weight 0.2
  --feat_dropout 0.4
  --dropout 0.5
  --gamma 0.0
  --use_spm_dest_room
  --room_type_feat_file "${ROOM_TYPE_FEAT_FILE}"
  --pred_horizon 1
  --multistep_loss_gamma 1.0
  --world_model_beta 0.0
  --pre_action_loss_weight 1.0
)

if [[ -n "${DEST_ROOM_TYPE_FILE}" ]]; then
  ARGS+=(--dest_room_type_file "${DEST_ROOM_TYPE_FILE}")
fi

if [[ "${MODE}" == "train" ]]; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" python r2r/main_nav.py "${ARGS[@]}" \
    --bert_ckpt_file "${BERT_CKPT_FILE}" \
    --eval_first
elif [[ "${MODE}" == "test" ]]; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" python r2r/main_nav.py "${ARGS[@]}" \
    --resume_file "${OUTDIR}/ckpts/best_val_unseen" \
    --test --submit
else
  echo "MODE must be train or test" >&2
  exit 2
fi
