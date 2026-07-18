#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAP_NAV_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
DUET_ROOT=$(cd "${MAP_NAV_DIR}/.." && pwd)

DATA_ROOT=${DATA_ROOT:-${DUET_ROOT}/../datasets}
MODE=${MODE:-train}
PYTHON_BIN=${PYTHON_BIN:-python}
CUDA_DEVICE=${CUDA_DEVICE:-0}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-4}
EVAL_FIRST=${EVAL_FIRST:-1}

DEST_ROOM_TYPE_FILE=${DEST_ROOM_TYPE_FILE:-${DATA_ROOT}/REVERIE/annotations/REVERIE_dest_room_type.json}
ROOM_TYPE_FEAT_FILE=${ROOM_TYPE_FEAT_FILE:-${DUET_ROOT}/RT-prompt-RecBERT-main/obj_stat/room_type_feat.tsv}
BERT_CKPT_FILE=${BERT_CKPT_FILE:-${DATA_ROOT}/REVERIE/exprs_map/pretrain/cmt-vitbase-mlm.mrc.sap.og-init.lxmert-aug.speaker/ckpts/model_step_24000.pt}

NAME=dagger-vitbase-spm-dest-seed.${SEED}
OUTDIR=${OUTDIR:-${DATA_ROOT}/REVERIE/exprs_map/finetune/${NAME}}
RESUME_FILE=${RESUME_FILE:-}

ARGS=(
  --root_dir "${DATA_ROOT}"
  --dataset reverie
  --output_dir "${OUTDIR}"
  --world_size 1
  --seed "${SEED}"
  --tokenizer bert
  --enc_full_graph
  --graph_sprels
  --fusion dynamic
  --multi_endpoints
  --dagger_sample sample
  --train_alg dagger
  --num_l_layers 9
  --num_x_layers 4
  --num_pano_layers 2
  --max_action_len 15
  --max_instr_len 200
  --max_objects 20
  --batch_size "${BATCH_SIZE}"
  --lr 1e-5
  --iters 200000
  --log_every 2000
  --optim adamW
  --features vitbase
  --obj_features vitbase
  --image_feat_size 768
  --angle_feat_size 4
  --obj_feat_size 768
  --ml_weight 0.2
  --feat_dropout 0.4
  --dropout 0.5
  --gamma 0.0
  --use_spm_dest_room
  --dest_room_type_file "${DEST_ROOM_TYPE_FILE}"
  --room_type_feat_file "${ROOM_TYPE_FEAT_FILE}"
  --room_type_feat_size 2048
  --pred_horizon 1
  --multistep_loss_gamma 1.0
  --world_model_beta 0.0
  --pre_action_loss_weight 1.0
)

cd "${MAP_NAV_DIR}"

if [[ "${MODE}" == "train" ]]; then
  TRAIN_ARGS=(--bert_ckpt_file "${BERT_CKPT_FILE}")
  if [[ "${EVAL_FIRST}" == "1" ]]; then
    TRAIN_ARGS+=(--eval_first)
  fi
  if [[ -n "${RESUME_FILE}" ]]; then
    TRAIN_ARGS+=(--resume_file "${RESUME_FILE}")
  fi
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" \
    reverie/main_nav_obj.py "${ARGS[@]}" "${TRAIN_ARGS[@]}"
elif [[ "${MODE}" == "test" ]]; then
  TEST_RESUME_FILE=${RESUME_FILE:-${OUTDIR}/ckpts/best_val_unseen}
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" \
    reverie/main_nav_obj.py "${ARGS[@]}" \
    --resume_file "${TEST_RESUME_FILE}" --test --submit
else
  echo "MODE must be train or test" >&2
  exit 2
fi
