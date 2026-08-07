# Think Global, Act Local: Dual-scale GraphTransformer for Vision-and-Language Navigation

This repository is the official implementation of [Think Global, Act Local: Dual-scale GraphTransformer for Vision-and-Language Navigation](https://arxiv.org/abs/2202.11742). 

Winner of the [ICCV 2021 Workshop Human Interaction for Robotic Navigation REVERIE & SOON Challenges](https://human-interaction4robotic-navigation.github.io/challenge.html).

Project webpage: [https://cshizhe.github.io/projects/vln_duet.html](https://cshizhe.github.io/projects/vln_duet.html).

Following language instructions to navigate in unseen environments is a challenging problem for autonomous embodied agents. The agent not only needs to ground languages in visual scenes, but also should explore the environment to reach its target. In this work, we propose a dual-scale graph transformer (DUET) for joint long-term action planning and fine-grained cross-modal understanding. We build a topological map on-the-fly to enable efficient exploration in global action space. To balance the complexity of large action space reasoning and fine-grained language grounding, we dynamically combine a fine-scale encoding over local observations and a coarse-scale encoding on a global map via graph transformers. The proposed approach, DUET, significantly outperforms state-of-the-art methods on goal-oriented vision-and-language navigation (VLN) benchmarks REVERIE and SOON. It also improves the success rate on the fine-grained VLN benchmark R2R.

![framework](files/teaser.png)


## Requirements

1. Install Matterport3D simulators: follow instructions [here](https://github.com/peteanderson80/Matterport3DSimulator). We use the latest version instead of v0.1.
```
export PYTHONPATH=Matterport3DSimulator/build:$PYTHONPATH
```

2. Install requirements:
```setup
conda create --name vlnduet python=3.8.5
conda activate vlnduet
pip install -r requirements.txt
```

3. Download data from [Dropbox](https://www.dropbox.com/sh/u3lhng7t2gq36td/AABAIdFnJxhhCg2ItpAhMtUBa?dl=0), including processed annotations, features and pretrained models of REVERIE, SOON, R2R and R4R datasets. Put the data in `datasets' directory.

4. Download pretrained lxmert
```
mkdir -p datasets/pretrained 
wget https://nlp.cs.unc.edu/data/model_LXRT.pth -P datasets/pretrained
```

## Pretraining

Combine behavior cloning and auxiliary proxy tasks in pretraining:
```pretrain
cd pretrain_src
bash run_reverie.sh # (run_soon.sh, run_r2r.sh, run_r4r.sh)
```

## Fine-tuning & Evaluation

Use pseudo interative demonstrator to fine-tune the model:
```finetune
cd map_nav_src
bash scripts/run_reverie.sh # (run_soon.sh, run_r2r.sh)
```

### R2R SPM + destination-room experiment

The DUET version of the destination-room experiment adds a semantic
perception module and a one-step conditional world model before the final
global action decision. Training conditions SPM on the visual feature of the
ground-truth destination; validation and test condition it on the 2048-D room
prototype selected from `dest_room_type`, `goal_room_type`, `room_type`, or an
external instruction-id mapping.

Generate optional room labels and an instruction-level mapping with:

```bash
python scripts/add_dest_room_type_to_r2r.py \
  datasets/R2R/annotations/R2R_train_enc.json \
  datasets/R2R/annotations/R2R_train_enc_with_dest_room_type.json
python scripts/build_r2r_pathlevel_dest_room_type_files.py \
  datasets/R2R/annotations/R2R_train_enc_with_dest_room_type.json \
  datasets/R2R/annotations/R2R_train_dest_room_type.json
```

Run from `map_nav_src`. `DEST_ROOM_TYPE_FILE` may be omitted when the fixed
annotation files already contain a supported room-type field.

```bash
DEST_ROOM_TYPE_FILE=../datasets/R2R/annotations/R2R_dest_room_type.json \
  bash scripts/run_r2r_spm_dest.sh
MODE=test bash scripts/run_r2r_spm_dest.sh
```

### REVERIE SPM + destination-room experiment

The REVERIE variant keeps DUET's object-grounding branch and adds the same
destination-semantic SPM before the final navigation action. During training,
SPM uses the mean 768-D panorama feature at the ground-truth destination.
Validation and test use a 2048-D destination-room prototype. The legacy
`--use_world_model` CVAE and `--use_spm_dest_room` are separate, mutually
exclusive experiments.

The REVERIE SPM launcher predicts three 768-D states in parallel. K1 is the
preselected graph node and is detached before it conditions the final action;
K2 and K3 are the next two nodes on the shortest path to the ground-truth
destination and are used only as auxiliary reconstruction targets. Their MSE
weights are `1`, `0.8`, and `0.64`, respectively. Missing future steps are
masked, and the launcher keeps the KL weight at zero while still logging it.
Single-step SPM checkpoints are expanded to three decoder outputs when loaded;
the migrated auxiliary optimizer state is intentionally not restored.

From the `duet` directory, build one external mapping for all official splits:

```bash
python scripts/build_reverie_dest_room_type_file.py
```

By default this reads the sibling `datasets/REVERIE/annotations` directory and
writes `REVERIE_dest_room_type.json` there without changing the source
annotations. Use `--annotation-dir`, `--output`, `--splits`, or
`--debug-jsonl` to override those paths or retain rule-level diagnostics.

Edit the paths and basic settings at the top of the launcher, then run it from
`map_nav_src`:

```bash
cd map_nav_src
bash scripts/run_reverie_spm_dest.sh
```

Set `mode=train` for training or `mode=test` for evaluation/submission. The
dataset root, destination-room mapping, room-type feature, pretrained model,
resume checkpoint, GPU, seed, and batch size can all be changed directly in
the script. The default experiment name includes `k3-g0.8-beta0.0` so that it
does not overwrite the earlier single-step experiment.
