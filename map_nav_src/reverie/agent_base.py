import json
import os
import sys
import numpy as np
import random
import math
import time
from collections import defaultdict

import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from utils.distributed import is_default_gpu
from utils.logger import print_progress


class BaseAgent(object):
    ''' Base class for an REVERIE agent to generate and save trajectories. '''

    def __init__(self, env):
        self.env = env
        self.results = {}

    def get_results(self, detailed_output=False):
        output = []
        for k, v in self.results.items():
            output.append({'instr_id': k, 'trajectory': v['path'], 'pred_objid': v['pred_objid']})
            if detailed_output:
                output[-1]['details'] = v['details']
        return output

    def rollout(self, **args):
        ''' Return a list of dicts containing instr_id:'xx', path:[(viewpointId, heading_rad, elevation_rad)]  '''
        raise NotImplementedError

    @staticmethod
    def get_agent(name):
        return globals()[name+"Agent"]

    def test(self, iters=None, **kwargs):
        self.env.reset_epoch(shuffle=(iters is not None))   # If iters is not none, shuffle the env batch
        self.losses = []
        self.results = {}
        # We rely on env showing the entire batch before repeating anything
        looped = False
        self.loss = 0
        if iters is not None:
            # For each time, it will run the first 'iters' iterations. (It was shuffled before)
            for i in range(iters):
                for traj in self.rollout(**kwargs):
                    self.loss = 0
                    self.results[traj['instr_id']] = traj
        else:   # Do a full round
            while True:
                for traj in self.rollout(**kwargs):
                    if traj['instr_id'] in self.results:
                        looped = True
                    else:
                        self.loss = 0
                        self.results[traj['instr_id']] = traj
                if looped:
                    break

    def test_viz(self, iters=None, **kwargs):
        self.env.reset_epoch(shuffle=(iters is not None))   # If iters is not none, shuffle the env batch
        self.losses = []
        self.results = {}
        # We rely on env showing the entire batch before repeating anything
        looped = False
        self.loss = 0
        if iters is not None:
            # For each time, it will run the first 'iters' iterations. (It was shuffled before)
            for i in range(iters):
                for traj in self.rollout(**kwargs):
                    self.loss = 0
                    self.results[traj['instr_id']] = traj
        else:   # Do a full round
            while True:
                for traj in self.rollout_viz(**kwargs):
                    if traj['instr_id'] in self.results:
                        looped = True
                    else:
                        self.loss = 0
                        self.results[traj['instr_id']] = traj
                if looped:
                    break

class Seq2SeqAgent(BaseAgent):
    env_actions = {
      'left': (0, -1, 0), # left
      'right': (0, 1, 0), # right
      'up': (0, 0, 1), # up
      'down': (0, 0, -1), # down
      'forward': (1, 0, 0), # forward
      '<end>': (0, 0, 0), # <end>
      '<start>': (0, 0, 0), # <start>
      '<ignore>': (0, 0, 0)  # <ignore>
    }
    for k, v in env_actions.items():
        env_actions[k] = [[vx] for vx in v]

    def __init__(self, args, env, rank=0):
        super().__init__(env)
        self.args = args

        self.default_gpu = is_default_gpu(self.args)
        self.rank = rank

        self.use_world_model = getattr(self.args, 'use_world_model', False)
        self.use_spm_dest_room = getattr(
            self.args, 'use_spm_dest_room', False
        )
        self.use_aux_world_model = \
            self.use_world_model or self.use_spm_dest_room
        # Kept as a compatibility alias for the legacy REVERIE rollout.
        self.cvae_pre_ns = self.use_world_model
        self.interval = getattr(self.args, 'interval', False)

        # Models
        self._build_model()

        if self.args.world_size > 1:
            self.vln_bert = DDP(self.vln_bert, device_ids=[self.rank], find_unused_parameters=True)
            self.critic = DDP(self.critic, device_ids=[self.rank], find_unused_parameters=True)
            if self.use_world_model:
                self.cvae = DDP(
                    self.cvae,
                    device_ids=[self.rank],
                    find_unused_parameters=True,
                )
            elif self.use_spm_dest_room:
                self.spm_cvae = DDP(
                    self.spm_cvae,
                    device_ids=[self.rank],
                    find_unused_parameters=True,
                )

        self.device = torch.device('cuda:%d'%self.rank) 
        if self.use_aux_world_model:
            self.models = (
                self.vln_bert, self.critic, self._get_aux_world_model()
            )
        else:
            self.models = (self.vln_bert, self.critic)

        self.total_iter = 200000
        self.now_iter = 0

        # Optimizers
        if self.args.optim == 'rms':
            optimizer = torch.optim.RMSprop
        elif self.args.optim == 'adam':
            optimizer = torch.optim.Adam
        elif self.args.optim == 'adamW':
            optimizer = torch.optim.AdamW
        elif self.args.optim == 'sgd':
            optimizer = torch.optim.SGD
        else:
            assert False
        if self.default_gpu:
            print('Optimizer: %s' % self.args.optim)

        self.vln_bert_optimizer = optimizer(self.vln_bert.parameters(), lr=self.args.lr)
        self.critic_optimizer = optimizer(self.critic.parameters(), lr=self.args.lr)
        
        if self.use_aux_world_model:
            aux_model = self._get_aux_world_model()
            self.aux_world_model_optimizer = optimizer(
                aux_model.parameters(), lr=self.args.lr
            )
            if self.use_spm_dest_room:
                self.spm_cvae_optimizer = self.aux_world_model_optimizer
            else:
                self.cvae_optimizer = self.aux_world_model_optimizer
            self.optimizers = (
                self.vln_bert_optimizer,
                self.critic_optimizer,
                self.aux_world_model_optimizer,
            )
        else:
            self.optimizers = (self.vln_bert_optimizer, self.critic_optimizer)

        # Evaluations
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.args.ignoreid, reduction='sum')

        # Logs
        sys.stdout.flush()
        self.logs = defaultdict(list)

    def _build_model(self):
        raise NotImplementedError('child class should implement _build_model: self.vln_bert & self.critic')

    def _get_aux_world_model(self):
        if self.use_spm_dest_room:
            return self.spm_cvae
        if self.use_world_model:
            return self.cvae
        return None

    def test(self, use_dropout=False, feedback='argmax', allow_cheat=False, iters=None, viz=False):
        ''' Evaluate once on each instruction in the current environment '''
        self.feedback = feedback
        if use_dropout:
            self.vln_bert.train()
            self.critic.train()
            if self.use_aux_world_model:
                self._get_aux_world_model().train()
        else:
            self.vln_bert.eval()
            self.critic.eval()
            if self.use_aux_world_model:
                self._get_aux_world_model().eval()
        if viz:
            super().test_viz(iters=iters)
        else:
            super().test(iters=iters)

    def _reset_world_model_loss(self):
        self.world_recon_numerator = 0.0
        self.world_recon_denominator = 0.0
        self.world_kl_numerator = 0.0
        self.world_kl_denominator = 0.0

    def _finalize_world_model_loss(self):
        if not torch.is_tensor(self.world_recon_numerator):
            return None

        recon_denominator = self.world_recon_denominator.clamp_min(1.0)
        kl_denominator = self.world_kl_denominator.clamp_min(1.0)
        recon_loss = self.world_recon_numerator / recon_denominator
        kl_loss = self.world_kl_numerator / kl_denominator
        world_model_loss = recon_loss + self.args.world_model_beta * kl_loss
        return world_model_loss, recon_loss, kl_loss

    def train(self, n_iters, feedback='teacher', **kwargs):
        ''' Train for a given number of iterations '''
        self.feedback = feedback

        self.vln_bert.train()
        self.critic.train()
        if self.use_aux_world_model:
            self._get_aux_world_model().train()

        self.losses = []
        for iter in range(1, n_iters + 1):
            self.now_iter += 1

            self.vln_bert_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            if self.use_aux_world_model:
                self.aux_world_model_optimizer.zero_grad()

            self.loss = 0
            self._reset_world_model_loss()

            if self.args.train_alg == 'imitation':
                self.feedback = 'teacher'
                self.rollout(
                    train_ml=1., train_rl=False, **kwargs
                )
            elif self.args.train_alg == 'dagger': 
                if self.args.ml_weight != 0:
                    self.feedback = 'teacher'
                    self.rollout(
                        train_ml=self.args.ml_weight, train_rl=False, **kwargs
                    )
                self.feedback = self.args.dagger_sample
                self.rollout(train_ml=1, train_rl=False, **kwargs)
            else:
                if self.args.ml_weight != 0:
                    self.feedback = 'teacher'
                    self.rollout(
                        train_ml=self.args.ml_weight, train_rl=False, **kwargs
                    )
                self.feedback = 'sample'
                self.rollout(train_ml=None, train_rl=True, **kwargs)

            total_loss = self.loss
            world_model_loss = None
            if self.use_aux_world_model:
                if not self.interval or (self.interval and (self.now_iter % 2000 < 200)):
                    world_model_result = self._finalize_world_model_loss()
                    if world_model_result is not None:
                        world_model_loss, recon_loss, kl_loss = world_model_result
                        total_loss = total_loss + world_model_loss
                        self.logs['world_model_loss'].append(
                            world_model_loss.detach().item()
                        )
                        self.logs['world_model_recon'].append(
                            recon_loss.detach().item()
                        )
                        self.logs['world_model_kl'].append(
                            kl_loss.detach().item()
                        )

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(self.vln_bert.parameters(), 40.)
            if world_model_loss is not None:
                torch.nn.utils.clip_grad_norm_(
                    self._get_aux_world_model().parameters(), 40.
                )

            self.vln_bert_optimizer.step()
            self.critic_optimizer.step()
            if world_model_loss is not None:
                self.aux_world_model_optimizer.step()
            
            if self.args.aug is None:
                print_progress(iter, n_iters+1, prefix='Progress:', suffix='Complete', bar_length=50)

    def save(self, epoch, path):
        ''' Snapshot models '''
        the_dir, _ = os.path.split(path)
        os.makedirs(the_dir, exist_ok=True)
        states = {}
        def create_state(name, model, optimizer):
            states[name] = {
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }
            if name == 'cvae':
                states[name]['pred_horizon'] = self.args.pred_horizon
        all_tuple = [("vln_bert", self.vln_bert, self.vln_bert_optimizer),
                     ("critic", self.critic, self.critic_optimizer)]
        if self.use_world_model:
            all_tuple.append(("cvae", self.cvae, self.cvae_optimizer))
        elif self.use_spm_dest_room:
            all_tuple.append((
                "spm_cvae", self.spm_cvae, self.spm_cvae_optimizer
            ))
        for param in all_tuple:
            create_state(*param)
        torch.save(states, path)

    def load(self, path):
        ''' Loads parameters (but not training state) '''
        states = torch.load(path, map_location=self.device)

        def align_module_prefix(state_dict, model_keys):
            model_uses_module = any(k.startswith('module.') for k in model_keys)
            state_uses_module = any(k.startswith('module.') for k in state_dict)
            if model_uses_module == state_uses_module:
                return state_dict
            if model_uses_module:
                return {'module.' + k: v for k, v in state_dict.items()}
            return {
                k[len('module.'):] if k.startswith('module.') else k: v
                for k, v in state_dict.items()
            }

        def migrate_cvae_horizon(state_dict, checkpoint_state, model_keys):
            prefix = 'module.' if any(
                k.startswith('module.') for k in model_keys
            ) else ''
            weight_key = prefix + 'decoder.7.weight'
            bias_key = prefix + 'decoder.7.bias'
            if weight_key not in state_dict or bias_key not in state_dict:
                raise RuntimeError(
                    'CVAE checkpoint is missing its final decoder parameters'
                )

            output_rows = state_dict[weight_key].shape[0]
            if output_rows % 768 != 0:
                raise RuntimeError(
                    'Cannot infer CVAE horizon from output dimension %d' % output_rows
                )
            inferred_horizon = output_rows // 768
            checkpoint_horizon = checkpoint_state.get(
                'pred_horizon', inferred_horizon
            )
            if checkpoint_horizon != inferred_horizon:
                raise RuntimeError(
                    'CVAE checkpoint metadata says horizon %d but its output layer '
                    'has horizon %d' % (checkpoint_horizon, inferred_horizon)
                )

            target_horizon = self.args.pred_horizon
            if checkpoint_horizon == target_horizon:
                return state_dict, False
            if checkpoint_horizon != 1:
                raise RuntimeError(
                    'Cannot load CVAE horizon %d into horizon %d; only legacy '
                    'single-step checkpoints can be expanded' % (
                        checkpoint_horizon, target_horizon
                    )
                )

            state_dict = dict(state_dict)
            state_dict[weight_key] = state_dict[weight_key].repeat(
                target_horizon, 1
            )
            state_dict[bias_key] = state_dict[bias_key].repeat(target_horizon)
            print(
                'Expanded legacy single-step CVAE output layer to horizon %d' %
                target_horizon
            )
            return state_dict, True

        def recover_state(name, model, optimizer):
            if name not in states:
                if name == 'spm_cvae':
                    print(
                        'Checkpoint has no spm_cvae state; initializing the '
                        'SPM-CVAE from scratch'
                    )
                    return
                raise RuntimeError(
                    "Checkpoint %s does not contain model '%s'" % (path, name)
                )
            state = model.state_dict()
            model_keys = set(state.keys())
            state_dict = align_module_prefix(
                states[name]['state_dict'], model_keys
            )
            migrated_horizon = False
            if name == 'cvae':
                state_dict, migrated_horizon = migrate_cvae_horizon(
                    state_dict, states[name], model_keys
                )

            load_keys = set(state_dict.keys())
            if model_keys != load_keys:
                print("NOTICE: DIFFERENT KEYS IN THE LISTEREN")
            same_state_dict = {}
            extra_keys = []
            shape_mismatches = []
            for k, v in state_dict.items():
                if k not in model_keys:
                    extra_keys.append(k)
                elif state[k].shape != v.shape:
                    shape_mismatches.append(
                        '%s: checkpoint %s, model %s' % (
                            k, tuple(v.shape), tuple(state[k].shape)
                        )
                    )
                else:
                    same_state_dict[k] = v
            if shape_mismatches:
                raise RuntimeError(
                    'Shape mismatch while loading %s:\n%s' % (
                        name, '\n'.join(shape_mismatches)
                    )
                )
            if extra_keys:
                print('Extra keys in state_dict: %s' % (', '.join(extra_keys)))
            missing_keys = sorted(model_keys - set(same_state_dict.keys()))
            if missing_keys:
                print('Missing keys in state_dict: %s' % (', '.join(missing_keys)))
            state.update(same_state_dict)
            model.load_state_dict(state)
            if self.args.resume_optimizer:
                if migrated_horizon:
                    print(
                        'Skipping CVAE optimizer restore after horizon migration'
                    )
                else:
                    optimizer.load_state_dict(states[name]['optimizer'])
        all_tuple = [("vln_bert", self.vln_bert, self.vln_bert_optimizer),
                     ("critic", self.critic, self.critic_optimizer)]
        
        if self.use_world_model:
            all_tuple.append(("cvae", self.cvae, self.cvae_optimizer))
        elif self.use_spm_dest_room:
            all_tuple.append((
                "spm_cvae", self.spm_cvae, self.spm_cvae_optimizer
            ))

        for param in all_tuple:
            recover_state(*param)
        return states['vln_bert']['epoch'] - 1
