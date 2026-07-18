import json
import os
import sys
import base64
import re
import numpy as np
import random
import math
import time
from collections import defaultdict
import line_profiler

import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F

from utils.distributed import is_default_gpu
from utils.ops import pad_tensors, gen_seq_masks
from torch.nn.utils.rnn import pad_sequence

from .agent_base import Seq2SeqAgent

from models.graph_utils import GraphMap
from models.model import VLNBert, Critic
from models.ops import pad_tensors_wgrad
from models.cvae import (
    AutoEncoderModel,
    ConditionalVAE,
    SPMConditionalVAE,
    extract_encoder_weights,
)


class GMapObjectNavAgent(Seq2SeqAgent):
    
    def _build_model(self):
        self.vln_bert = VLNBert(self.args).cuda()
        self.critic = Critic(self.args).cuda()
        # buffer
        self.scanvp_cands = {}

        if self.cvae_pre_ns:
            if not os.path.isfile(self.args.vae_ckpt_file):
                raise FileNotFoundError(
                    "VAE checkpoint does not exist: %s" % self.args.vae_ckpt_file
                )
            encoder_weights = extract_encoder_weights(self.args.vae_ckpt_file)
            self.freeze_encoder = AutoEncoderModel(in_channels=1, latent_dim=768).cuda()
            self.freeze_encoder.load_state_dict(encoder_weights, strict=True)
            self.freeze_encoder.eval()
            for param in self.freeze_encoder.parameters():
                param.requires_grad_(False)

            self.cvae = ConditionalVAE(pred_horizon=self.args.pred_horizon).cuda()
            self.future_state_cache = {}
        elif self.use_spm_dest_room:
            self.spm_cvae = SPMConditionalVAE(
                view_feat_size=self.args.image_feat_size,
                room_type_feat_size=self.args.room_type_feat_size,
                state_dim=768,
                semantic_dim=256,
                pred_horizon=self.args.pred_horizon,
            ).cuda()
            self._load_room_type_features()
            self._load_dest_room_type_map()
            self.target_visual_cache = {}

    @staticmethod
    def _normalize_room_type(value):
        return re.sub(r'[^a-z0-9]+', '', str(value).strip().lower())

    def _load_room_type_features(self):
        aliases = {
            'diningroom': 'diningroom',
            'livingroom': 'livingroom',
            'homeoffice': 'office',
            'garageindoor': 'garage',
            'libraryindoor': 'library',
            'recreationroom': 'rec',
            'utilityroom': 'utilityroom',
            'wetbar': 'bar',
            'entrancehall': 'entryway',
            'balconyinterior': 'balcony',
        }
        self.room_type_names = []
        self.room_type_features = []
        self.room_type_name_to_idx = {}

        with open(self.args.room_type_feat_file, 'r') as infile:
            for line_number, line in enumerate(infile, 1):
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 2:
                    raise ValueError(
                        'Malformed room feature row %d in %s' % (
                            line_number, self.args.room_type_feat_file
                        )
                    )
                name = parts[0].strip()
                try:
                    array = np.frombuffer(
                        base64.b64decode(parts[-1]), dtype=np.float32
                    )
                except Exception as exc:
                    raise ValueError(
                        'Invalid base64 feature at row %d in %s' % (
                            line_number, self.args.room_type_feat_file
                        )
                    ) from exc
                if array.size == 0 or \
                        array.size % self.args.room_type_feat_size != 0:
                    raise ValueError(
                        'Room feature %s has %d values; expected a multiple '
                        'of %d' % (
                            name, array.size, self.args.room_type_feat_size
                        )
                    )
                feature = array.reshape(
                    -1, self.args.room_type_feat_size
                ).mean(axis=0)
                idx = len(self.room_type_names)
                self.room_type_names.append(name)
                self.room_type_features.append(
                    torch.from_numpy(feature.copy()).float()
                )
                self.room_type_name_to_idx[
                    self._normalize_room_type(name)
                ] = idx

        if not self.room_type_features:
            raise ValueError(
                'No room-type features found in %s' %
                self.args.room_type_feat_file
            )
        for alias, canonical in aliases.items():
            canonical_idx = self.room_type_name_to_idx.get(
                self._normalize_room_type(canonical)
            )
            if canonical_idx is not None:
                self.room_type_name_to_idx[alias] = canonical_idx

        self.room_type_feature_tensor = torch.stack(
            self.room_type_features, dim=0
        )
        self.unknown_room_type_idx = self.room_type_name_to_idx.get('unk')

    def _load_dest_room_type_map(self):
        self.dest_room_type_map = {}
        if self.args.dest_room_type_file:
            with open(self.args.dest_room_type_file, 'r') as infile:
                mapping = json.load(infile)
            if not isinstance(mapping, dict):
                raise ValueError(
                    '--dest_room_type_file must contain a JSON object'
                )
            self.dest_room_type_map = mapping

    def _room_type_index(self, value):
        if isinstance(value, dict):
            for key in (
                'dest_room_type', 'goal_room_type', 'room_type', 'label',
                'cls_idx'
            ):
                if key in value:
                    idx = self._room_type_index(value[key])
                    if idx is not None:
                        return idx
            return None
        if isinstance(value, (list, tuple)):
            for item in value:
                idx = self._room_type_index(item)
                if idx is not None:
                    return idx
            return None
        if isinstance(value, (int, np.integer)):
            idx = int(value)
            return idx if 0 <= idx < len(self.room_type_names) else None
        if value is None:
            return None
        value_text = str(value).strip()
        if value_text.isdigit():
            idx = int(value_text)
            if 0 <= idx < len(self.room_type_names):
                return idx
        return self.room_type_name_to_idx.get(
            self._normalize_room_type(value_text)
        )

    def _observation_room_type_index(self, ob):
        for key in ('dest_room_type', 'goal_room_type', 'room_type'):
            idx = self._room_type_index(ob.get(key))
            if idx is not None:
                return idx

        lookup_keys = [
            ob.get('instr_id'),
            ob.get('path_id'),
            '%s_%s' % (ob['scan'], ob['gt_path'][-1]),
        ]
        for key in lookup_keys:
            if key is None:
                continue
            idx = self._room_type_index(
                self.dest_room_type_map.get(str(key))
            )
            if idx is not None:
                return idx
        return self.unknown_room_type_idx

    def _destination_room_type_features(self, obs):
        features = []
        for ob in obs:
            idx = self._observation_room_type_index(ob)
            if idx is None:
                features.append(torch.zeros(self.args.room_type_feat_size))
            else:
                features.append(self.room_type_feature_tensor[idx])
        return torch.stack(features, dim=0).to(self.device).unsqueeze(1)

    def _selected_view_features(self, gmaps, vpids):
        return torch.from_numpy(np.stack([
            gmap.get_node_img_fts(vpid)
            for gmap, vpid in zip(gmaps, vpids)
        ])).float().to(self.device)

    def _raw_panorama_feature(self, scan, viewpoint):
        cache_key = (scan, viewpoint)
        if cache_key not in self.target_visual_cache:
            feature = self.env.env.feat_db.get_image_feature(
                scan, viewpoint
            ).mean(axis=0)
            self.target_visual_cache[cache_key] = torch.from_numpy(
                feature.copy()
            ).float()
        return self.target_visual_cache[cache_key].to(self.device)

    def _destination_visual_features(self, obs):
        return torch.stack([
            self._raw_panorama_feature(ob['scan'], ob['gt_path'][-1])
            for ob in obs
        ], dim=0).unsqueeze(1)

    def _spm_future_state_targets(self, obs, pre_action_vpids, ended):
        batch_targets, batch_masks = [], []
        spm_module = self.spm_cvae.module \
            if hasattr(self.spm_cvae, 'module') else self.spm_cvae

        for i, ob in enumerate(obs):
            future_vpids = []
            pre_action_vpid = pre_action_vpids[i]
            if not ended[i] and pre_action_vpid is not None:
                future_vpids = self.env.shortest_paths[
                    ob['scan']
                ][pre_action_vpid][ob['gt_path'][-1]][
                    :self.args.pred_horizon
                ]

            step_targets, step_masks = [], []
            for step in range(self.args.pred_horizon):
                if step < len(future_vpids):
                    raw_target = self._raw_panorama_feature(
                        ob['scan'], future_vpids[step]
                    )
                    with torch.no_grad():
                        state_target = spm_module.encode_state_target(
                            raw_target.unsqueeze(0)
                        ).squeeze(0)
                    step_targets.append(state_target)
                    step_masks.append(1.0)
                else:
                    step_targets.append(
                        torch.zeros(768, device=self.device)
                    )
                    step_masks.append(0.0)
            batch_targets.append(torch.stack(step_targets, dim=0))
            batch_masks.append(torch.tensor(
                step_masks, dtype=torch.float32, device=self.device
            ))
        return torch.stack(batch_targets), torch.stack(batch_masks)

    def _language_variable(self, obs):
        seq_lengths = [len(ob['instr_encoding']) for ob in obs]
        
        seq_tensor = np.zeros((len(obs), max(seq_lengths)), dtype=np.int64)
        mask = np.zeros((len(obs), max(seq_lengths)), dtype=np.bool)
        for i, ob in enumerate(obs):
            seq_tensor[i, :seq_lengths[i]] = ob['instr_encoding']
            mask[i, :seq_lengths[i]] = True

        seq_tensor = torch.from_numpy(seq_tensor).long().cuda()
        mask = torch.from_numpy(mask).cuda()
        return {
            'txt_ids': seq_tensor, 'txt_masks': mask
        }

    def _panorama_feature_variable(self, obs):
        ''' Extract precomputed features into variable. '''
        batch_view_img_fts, batch_obj_img_fts, batch_loc_fts, batch_nav_types = [], [], [], []
        batch_view_lens, batch_obj_lens = [], []
        batch_cand_vpids, batch_objids = [], []
        
        for i, ob in enumerate(obs):
            view_img_fts, view_ang_fts, nav_types, cand_vpids = [], [], [], []
            # cand views
            used_viewidxs = set()
            for j, cc in enumerate(ob['candidate']):
                view_img_fts.append(cc['feature'][:self.args.image_feat_size])
                view_ang_fts.append(cc['feature'][self.args.image_feat_size:])
                nav_types.append(1)
                cand_vpids.append(cc['viewpointId'])
                used_viewidxs.add(cc['pointId'])
            # non cand views
            view_img_fts.extend([x[:self.args.image_feat_size] for k, x \
                in enumerate(ob['feature']) if k not in used_viewidxs])
            view_ang_fts.extend([x[self.args.image_feat_size:] for k, x \
                in enumerate(ob['feature']) if k not in used_viewidxs])
            nav_types.extend([0] * (36 - len(used_viewidxs)))
            # combine cand views and noncand views
            view_img_fts = np.stack(view_img_fts, 0)    # (n_views, dim_ft)
            view_ang_fts = np.stack(view_ang_fts, 0)
            view_box_fts = np.array([[1, 1, 1]] * len(view_img_fts)).astype(np.float32)
            view_loc_fts = np.concatenate([view_ang_fts, view_box_fts], 1)

            # object
            obj_loc_fts = np.concatenate([ob['obj_ang_fts'], ob['obj_box_fts']], 1)
            nav_types.extend([2] * len(obj_loc_fts))
            
            batch_view_img_fts.append(torch.from_numpy(view_img_fts))
            batch_obj_img_fts.append(torch.from_numpy(ob['obj_img_fts']))
            batch_loc_fts.append(torch.from_numpy(np.concatenate([view_loc_fts, obj_loc_fts], 0)))
            batch_nav_types.append(torch.LongTensor(nav_types))
            batch_cand_vpids.append(cand_vpids)
            batch_objids.append(ob['obj_ids'])
            batch_view_lens.append(len(view_img_fts))
            batch_obj_lens.append(len(ob['obj_img_fts']))

        # pad features to max_len
        batch_view_img_fts = pad_tensors(batch_view_img_fts).cuda()
        batch_obj_img_fts = pad_tensors(batch_obj_img_fts).cuda()
        batch_loc_fts = pad_tensors(batch_loc_fts).cuda()
        batch_nav_types = pad_sequence(batch_nav_types, batch_first=True, padding_value=0).cuda()
        batch_view_lens = torch.LongTensor(batch_view_lens).cuda()
        batch_obj_lens = torch.LongTensor(batch_obj_lens).cuda()

        return {
            'view_img_fts': batch_view_img_fts, 'obj_img_fts': batch_obj_img_fts, 
            'loc_fts': batch_loc_fts, 'nav_types': batch_nav_types,
            'view_lens': batch_view_lens, 'obj_lens': batch_obj_lens,
            'cand_vpids': batch_cand_vpids, 'obj_ids': batch_objids,
        }

    def _nav_gmap_variable(self, obs, gmaps):
        # [stop] + gmap_vpids
        batch_size = len(obs)
        
        batch_gmap_vpids, batch_gmap_lens = [], []
        batch_gmap_img_embeds, batch_gmap_step_ids, batch_gmap_pos_fts = [], [], []
        batch_gmap_pair_dists, batch_gmap_visited_masks = [], []
        batch_no_vp_left = []
        for i, gmap in enumerate(gmaps):
            visited_vpids, unvisited_vpids = [], []
            for k in gmap.node_positions.keys():
                if gmap.graph.visited(k):
                    visited_vpids.append(k)
                else:
                    unvisited_vpids.append(k)
            batch_no_vp_left.append(len(unvisited_vpids) == 0)
            if self.args.enc_full_graph:
                gmap_vpids = [None] + visited_vpids + unvisited_vpids
                gmap_visited_masks = [0] + [1] * len(visited_vpids) + [0] * len(unvisited_vpids)
            else:
                gmap_vpids = [None] + unvisited_vpids
                gmap_visited_masks = [0] * len(gmap_vpids)

            gmap_step_ids = [gmap.node_step_ids.get(vp, 0) for vp in gmap_vpids]
            gmap_img_embeds = [gmap.get_node_embed(vp) for vp in gmap_vpids[1:]]
            gmap_img_embeds = torch.stack(
                [torch.zeros_like(gmap_img_embeds[0])] + gmap_img_embeds, 0
            )   # cuda

            gmap_pos_fts = gmap.get_pos_fts(
                obs[i]['viewpoint'], gmap_vpids, obs[i]['heading'], obs[i]['elevation'],
            )

            gmap_pair_dists = np.zeros((len(gmap_vpids), len(gmap_vpids)), dtype=np.float32)
            for i in range(1, len(gmap_vpids)):
                for j in range(i+1, len(gmap_vpids)):
                    gmap_pair_dists[i, j] = gmap_pair_dists[j, i] = \
                        gmap.graph.distance(gmap_vpids[i], gmap_vpids[j])

            batch_gmap_img_embeds.append(gmap_img_embeds)
            batch_gmap_step_ids.append(torch.LongTensor(gmap_step_ids))
            batch_gmap_pos_fts.append(torch.from_numpy(gmap_pos_fts))
            batch_gmap_pair_dists.append(torch.from_numpy(gmap_pair_dists))
            batch_gmap_visited_masks.append(torch.BoolTensor(gmap_visited_masks))
            batch_gmap_vpids.append(gmap_vpids)
            batch_gmap_lens.append(len(gmap_vpids))

        # collate
        batch_gmap_lens = torch.LongTensor(batch_gmap_lens)
        batch_gmap_masks = gen_seq_masks(batch_gmap_lens).cuda()
        batch_gmap_img_embeds = pad_tensors_wgrad(batch_gmap_img_embeds)
        batch_gmap_step_ids = pad_sequence(batch_gmap_step_ids, batch_first=True).cuda()
        batch_gmap_pos_fts = pad_tensors(batch_gmap_pos_fts).cuda()
        batch_gmap_visited_masks = pad_sequence(batch_gmap_visited_masks, batch_first=True).cuda()

        max_gmap_len = max(batch_gmap_lens)
        gmap_pair_dists = torch.zeros(batch_size, max_gmap_len, max_gmap_len).float()
        for i in range(batch_size):
            gmap_pair_dists[i, :batch_gmap_lens[i], :batch_gmap_lens[i]] = batch_gmap_pair_dists[i]
        gmap_pair_dists = gmap_pair_dists.cuda()

        return {
            'gmap_vpids': batch_gmap_vpids, 'gmap_img_embeds': batch_gmap_img_embeds, 
            'gmap_step_ids': batch_gmap_step_ids, 'gmap_pos_fts': batch_gmap_pos_fts,
            'gmap_visited_masks': batch_gmap_visited_masks, 
            'gmap_pair_dists': gmap_pair_dists, 'gmap_masks': batch_gmap_masks,
            'no_vp_left': batch_no_vp_left,
        }

    def _nav_vp_variable(self, obs, gmaps, pano_embeds, cand_vpids, view_lens, obj_lens, nav_types):
        batch_size = len(obs)

        # add [stop] token
        vp_img_embeds = torch.cat(
            [torch.zeros_like(pano_embeds[:, :1]), pano_embeds], 1
        )

        batch_vp_pos_fts = []
        for i, gmap in enumerate(gmaps):
            cur_cand_pos_fts = gmap.get_pos_fts(
                obs[i]['viewpoint'], cand_vpids[i], 
                obs[i]['heading'], obs[i]['elevation']
            )
            cur_start_pos_fts = gmap.get_pos_fts(
                obs[i]['viewpoint'], [gmap.start_vp], 
                obs[i]['heading'], obs[i]['elevation']
            )                    
            # add [stop] token at beginning
            vp_pos_fts = np.zeros((vp_img_embeds.size(1), 14), dtype=np.float32)
            vp_pos_fts[:, :7] = cur_start_pos_fts
            vp_pos_fts[1:len(cur_cand_pos_fts)+1, 7:] = cur_cand_pos_fts
            batch_vp_pos_fts.append(torch.from_numpy(vp_pos_fts))

        batch_vp_pos_fts = pad_tensors(batch_vp_pos_fts).cuda()

        vp_nav_masks = torch.cat([torch.ones(batch_size, 1).bool().cuda(), nav_types == 1], 1)
        vp_obj_masks = torch.cat([torch.zeros(batch_size, 1).bool().cuda(), nav_types == 2], 1)

        return {
            'vp_img_embeds': vp_img_embeds,
            'vp_pos_fts': batch_vp_pos_fts,
            'vp_masks': gen_seq_masks(view_lens+obj_lens+1),
            'vp_nav_masks': vp_nav_masks,
            'vp_obj_masks': vp_obj_masks,
            'vp_cand_vpids': [[None]+x for x in cand_vpids],
        }

    def _teacher_action(self, obs, vpids, ended, visited_masks=None):
        """
        Extract teacher actions into variable.
        :param obs: The observation.
        :param ended: Whether the action seq is ended
        :return:
        """
        a = np.zeros(len(obs), dtype=np.int64)
        for i, ob in enumerate(obs):
            if ended[i]:                                            # Just ignore this index
                a[i] = self.args.ignoreid
            else:
                if ob['viewpoint'] == ob['gt_path'][-1]:
                    a[i] = 0    # Stop if arrived 
                else:
                    scan = ob['scan']
                    cur_vp = ob['viewpoint']
                    min_idx, min_dist = self.args.ignoreid, float('inf')
                    for j, vpid in enumerate(vpids[i]):
                        if j > 0 and ((visited_masks is None) or (not visited_masks[i][j])):
                            # dist = min([self.env.shortest_distances[scan][vpid][end_vp] for end_vp in ob['gt_end_vps']])
                            dist = self.env.shortest_distances[scan][vpid][ob['gt_path'][-1]] \
                                    + self.env.shortest_distances[scan][cur_vp][vpid]
                            if dist < min_dist:
                                min_dist = dist
                                min_idx = j
                    a[i] = min_idx
                    if min_idx == self.args.ignoreid:
                        print('scan %s: all vps are searched' % (scan))

        return torch.from_numpy(a).cuda()

    def _teacher_object(self, obs, ended, view_lens):
        targets = np.zeros(len(obs), dtype=np.int64)
        for i, ob in enumerate(obs):
            if ended[i]:
                targets[i] = self.args.ignoreid
            else:
                i_vp = ob['viewpoint']
                if i_vp not in ob['gt_end_vps']:
                    targets[i] = self.args.ignoreid
                else:
                    i_objids = ob['obj_ids']
                    targets[i] = self.args.ignoreid
                    for j, obj_id in enumerate(i_objids):
                        if str(obj_id) == str(ob['gt_obj_id']):
                            targets[i] = j + view_lens[i] + 1
                            break
        return torch.from_numpy(targets).cuda()

    def make_equiv_action(self, a_t, gmaps, obs, traj=None):
        """
        Interface between Panoramic view and Egocentric view
        It will convert the action panoramic view action a_t to equivalent egocentric view actions for the simulator
        """
        for i, ob in enumerate(obs):
            action = a_t[i]
            if action is not None:            # None is the <stop> action
                traj[i]['path'].append(gmaps[i].graph.path(ob['viewpoint'], action))
                if len(traj[i]['path'][-1]) == 1:
                    prev_vp = traj[i]['path'][-2][-1]
                else:
                    prev_vp = traj[i]['path'][-1][-2]
                viewidx = self.scanvp_cands['%s_%s'%(ob['scan'], prev_vp)][action]
                heading = (viewidx % 12) * math.radians(30)
                elevation = (viewidx // 12 - 1) * math.radians(30)
                self.env.env.sims[i].newEpisode([ob['scan']], [action], [heading], [elevation])

    def _update_scanvp_cands(self, obs):
        for ob in obs:
            scan = ob['scan']
            vp = ob['viewpoint']
            scanvp = '%s_%s' % (scan, vp)
            self.scanvp_cands.setdefault(scanvp, {})
            for cand in ob['candidate']:
                self.scanvp_cands[scanvp].setdefault(cand['viewpointId'], {})
                self.scanvp_cands[scanvp][cand['viewpointId']] = cand['pointId']

    def _encode_future_state(self, scan, viewpoint):
        cache_key = (scan, viewpoint)
        if cache_key in self.future_state_cache:
            return self.future_state_cache[cache_key].to(self.device)

        view_fts = self.env.env.feat_db.get_image_feature(scan, viewpoint).mean(axis=0)
        obj_fts, _ = self.env.obj_db.load_feature(
            scan, viewpoint, max_objects=self.args.max_objects
        )
        if len(obj_fts) == 0:
            obj_fts = np.zeros((1, self.args.obj_feat_size), dtype=np.float32)

        state_fts = np.concatenate([view_fts, obj_fts.mean(axis=0)], axis=0)
        state_fts = torch.from_numpy(state_fts).float().to(self.device)
        with torch.no_grad():
            encoded = self.freeze_encoder(state_fts.unsqueeze(0)).reshape(-1)

        self.future_state_cache[cache_key] = encoded.detach().cpu()
        return encoded

    def _future_state_targets(self, obs, pre_action_vpids, ended):
        batch_targets, batch_masks = [], []
        horizon = self.args.pred_horizon
        latent_dim = self.freeze_encoder.latent_dim

        for i, ob in enumerate(obs):
            future_vpids = []
            pre_action_vpid = pre_action_vpids[i]
            if not ended[i] and pre_action_vpid is not None:
                goal_vpid = ob['gt_path'][-1]
                try:
                    future_vpids = self.env.shortest_paths[
                        ob['scan']
                    ][pre_action_vpid][goal_vpid][:horizon]
                except KeyError as exc:
                    raise RuntimeError(
                        "No path from preselected viewpoint %s to goal %s in scan %s" % (
                            pre_action_vpid, goal_vpid, ob['scan']
                        )
                    ) from exc

            step_targets, step_masks = [], []
            for k in range(horizon):
                if k < len(future_vpids):
                    step_targets.append(
                        self._encode_future_state(ob['scan'], future_vpids[k])
                    )
                    step_masks.append(1.0)
                else:
                    step_targets.append(
                        torch.zeros(latent_dim, dtype=torch.float32, device=self.device)
                    )
                    step_masks.append(0.0)

            batch_targets.append(torch.stack(step_targets, dim=0))
            batch_masks.append(
                torch.tensor(step_masks, dtype=torch.float32, device=self.device)
            )

        return torch.stack(batch_targets, dim=0), torch.stack(batch_masks, dim=0)

    # @profile
    def rollout(self, train_ml=None, train_rl=False, reset=True):
        if reset:  # Reset env
            obs = self.env.reset()
        else:
            obs = self.env._get_obs()
        self._update_scanvp_cands(obs)

        batch_size = len(obs)
        # build graph: keep the start viewpoint
        gmaps = [GraphMap(ob['viewpoint']) for ob in obs]
        for i, ob in enumerate(obs):
            gmaps[i].update_graph(ob)

        # Record the navigation path
        traj = [{
            'instr_id': ob['instr_id'],
            'path': [[ob['viewpoint']]],
            'pred_objid': None,
            'details': {},
        } for ob in obs]

        # Language input: txt_ids, txt_masks
        language_inputs = self._language_variable(obs)
        txt_embeds = self.vln_bert('language', language_inputs)
    
        # Initialization the tracking state
        ended = np.array([False] * batch_size)
        just_ended = np.array([False] * batch_size)

        # Init the logs
        masks = []
        entropys = []
        ml_loss = 0.     
        og_loss = 0.   

        for t in range(self.args.max_action_len):
            for i, gmap in enumerate(gmaps):
                if not ended[i]:
                    gmap.node_step_ids[obs[i]['viewpoint']] = t + 1

            # graph representation
            pano_inputs = self._panorama_feature_variable(obs)
            pano_embeds, pano_masks = self.vln_bert('panorama', pano_inputs)
            avg_pano_embeds = torch.sum(pano_embeds * pano_masks.unsqueeze(2), 1) / \
                              torch.sum(pano_masks, 1, keepdim=True)

            for i, gmap in enumerate(gmaps):
                if not ended[i]:
                    # update visited node
                    i_vp = obs[i]['viewpoint']
                    gmap.update_node_embed(i_vp, avg_pano_embeds[i], rewrite=True)
                    # update unvisited nodes
                    for j, i_cand_vp in enumerate(pano_inputs['cand_vpids'][i]):
                        if not gmap.graph.visited(i_cand_vp):
                            gmap.update_node_embed(i_cand_vp, pano_embeds[i, j])

            # navigation policy
            nav_inputs = self._nav_gmap_variable(obs, gmaps)
            nav_inputs.update(
                self._nav_vp_variable(
                    obs, gmaps, pano_embeds, pano_inputs['cand_vpids'], 
                    pano_inputs['view_lens'], pano_inputs['obj_lens'], 
                    pano_inputs['nav_types'],
                )
            )
            nav_inputs.update({
                'txt_embeds': txt_embeds,
                'txt_masks': language_inputs['txt_masks'],
            })

            if self.use_spm_dest_room:
                # First propose a global graph action.  SPM predicts the state
                # around that node and CrossPredState injects it before the
                # final dynamic-fusion action is scored.
                a1_nav_out = self.vln_bert('navigation', nav_inputs)
                a1_nav_logits = a1_nav_out['global_logits']
                _, a_t = a1_nav_logits.max(1)
                a_t = a_t.detach()
                a1_nav_vpids = [
                    vps[index]
                    for vps, index in zip(
                        nav_inputs['gmap_vpids'], a_t
                    )
                ]
                a1_gmap_embeds = torch.stack([
                    embeds[index]
                    for embeds, index in zip(
                        a1_nav_out['gmap_embeds'], a_t
                    )
                ])
                selected_view_fts = self._selected_view_features(
                    gmaps, a1_nav_vpids
                )

                spm_kwargs = {}
                if train_ml is not None:
                    spm_kwargs['target_visual_fts'] = \
                        self._destination_visual_features(obs)
                else:
                    spm_kwargs['target_room_type_fts'] = \
                        self._destination_room_type_features(obs)

                pred_future_state_fts, mu1, log_var1 = self.spm_cvae(
                    selected_view_fts,
                    nav_inputs['txt_embeds'],
                    nav_inputs['txt_masks'],
                    a1_gmap_embeds,
                    **spm_kwargs
                )
                nav_inputs['pred_action_pano_fts'] = \
                    pred_future_state_fts[:, :1].detach()
                nav_inputs.update(a1_nav_out)
                nav_outs = self.vln_bert('final_action', nav_inputs)

            elif self.cvae_pre_ns:
                # predict the first action and get condition features
                a1_nav_out = self.vln_bert('navigation', nav_inputs)
                
                # get fts
                a1_nav_logits = a1_nav_out['fused_logits']
                _, a_t = a1_nav_logits.max(1)        # student forcing - argmax
                a_t = a_t.detach()
                a1_nav_vpids = [vps[i] for vps, i in zip(nav_inputs['gmap_vpids'], a_t)]

                # predict next state pano features
                a1_gmap_embeds = torch.stack([gmap_embed[i] for gmap_embed, i in zip(a1_nav_out['gmap_embeds'], a_t)])
                part_view_fts = torch.from_numpy(np.stack([
                    gmap.get_node_img_fts(vp)
                    for gmap, vp in zip(gmaps, a1_nav_vpids)
                ])).float().to(self.device)
                pred_future_state_fts, mu1, log_var1 = self.cvae(
                    part_view_fts,
                    nav_inputs['txt_embeds'],
                    nav_inputs['txt_masks'],
                    a1_gmap_embeds,
                )

                a1_pano_fts = pred_future_state_fts[:, :1, :].detach()
                nav_inputs['pred_action_pano_fts'] = a1_pano_fts
                nav_inputs.update(a1_nav_out)

                # make the final action
                nav_outs = self.vln_bert('final_action', nav_inputs)
            
            else:
                nav_outs = self.vln_bert('navigation', nav_inputs)

            if self.args.fusion == 'local':
                nav_logits = nav_outs['local_logits']
                nav_vpids = nav_inputs['vp_cand_vpids']
            elif self.args.fusion == 'global':
                nav_logits = nav_outs['global_logits']
                nav_vpids = nav_inputs['gmap_vpids']
            else:
                nav_logits = nav_outs['fused_logits']
                nav_vpids = nav_inputs['gmap_vpids']

            nav_probs = torch.softmax(nav_logits, 1)
            obj_logits = nav_outs['obj_logits']
            
            # update graph
            for i, gmap in enumerate(gmaps):
                if not ended[i]:
                    i_vp = obs[i]['viewpoint']
                    # update i_vp: stop and object grounding scores
                    i_objids = obs[i]['obj_ids']
                    i_obj_logits = obj_logits[i, pano_inputs['view_lens'][i]+1:]
                    gmap.node_stop_scores[i_vp] = {
                        'stop': nav_probs[i, 0].data.item(),
                        'og': i_objids[torch.argmax(i_obj_logits)] if len(i_objids) > 0 else None,
                        'og_details': {'objids': i_objids, 'logits': i_obj_logits[:len(i_objids)]},
                    }
                                        
            if train_ml is not None:
                # Supervised training
                nav_targets = self._teacher_action(
                    obs, nav_vpids, ended, 
                    visited_masks=nav_inputs['gmap_visited_masks'] if self.args.fusion != 'local' else None
                )
                # print(t, nav_logits, nav_targets)
                ml_loss += self.criterion(nav_logits, nav_targets)
                # print(t, 'ml_loss', ml_loss.item(), self.criterion(nav_logits, nav_targets).item())
                if self.args.fusion in ['avg', 'dynamic'] and self.args.loss_nav_3:
                    # add global and local losses
                    ml_loss += self.criterion(nav_outs['global_logits'], nav_targets)    # global
                    local_nav_targets = self._teacher_action(
                        obs, nav_inputs['vp_cand_vpids'], ended, visited_masks=None
                    )
                    ml_loss += self.criterion(nav_outs['local_logits'], local_nav_targets)  # local
                # objec grounding 
                obj_targets = self._teacher_object(obs, ended, pano_inputs['view_lens'])
                # print(t, obj_targets[6], obj_logits[6], obs[6]['obj_ids'], pano_inputs['view_lens'][i], obs[6]['gt_obj_id'])
                og_loss += self.criterion(obj_logits, obj_targets)
                # print(F.cross_entropy(obj_logits, obj_targets, reduction='none'))
                # print(t, 'og_loss', og_loss.item(), self.criterion(obj_logits, obj_targets).item())

                if self.use_spm_dest_room:
                    pre_nav_targets = self._teacher_action(
                        obs,
                        nav_inputs['gmap_vpids'],
                        ended,
                        visited_masks=nav_inputs['gmap_visited_masks'],
                    )
                    ml_loss += self.args.pre_action_loss_weight * \
                        self.criterion(a1_nav_logits, pre_nav_targets)

                if self.use_aux_world_model and (
                    not self.interval or
                    (self.interval and (self.now_iter % 2000) < 200)
                ):
                    if self.use_spm_dest_room:
                        future_targets, future_masks = \
                            self._spm_future_state_targets(
                                obs, a1_nav_vpids, ended
                            )
                    else:
                        future_targets, future_masks = \
                            self._future_state_targets(
                                obs, a1_nav_vpids, ended
                            )
                    step_mse = F.mse_loss(
                        pred_future_state_fts,
                        future_targets,
                        reduction='none',
                    ).mean(dim=-1)
                    discounts = torch.pow(
                        torch.full(
                            (self.args.pred_horizon,),
                            self.args.multistep_loss_gamma,
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        torch.arange(
                            self.args.pred_horizon,
                            dtype=torch.float32,
                            device=self.device,
                        ),
                    )
                    weighted_masks = future_masks * discounts.unsqueeze(0)
                    self.world_recon_numerator += (
                        step_mse * weighted_masks
                    ).sum()
                    self.world_recon_denominator += weighted_masks.sum()

                    kl_per_sample = -0.5 * (
                        1 + log_var1 - mu1.pow(2) - log_var1.exp()
                    ).mean(dim=(1, 2))
                    valid_samples = future_masks.any(dim=1).float()
                    self.world_kl_numerator += (
                        kl_per_sample * valid_samples
                    ).sum()
                    self.world_kl_denominator += valid_samples.sum()

                    for k in range(self.args.pred_horizon):
                        k_mask = future_masks[:, k]
                        if k_mask.sum().item() > 0:
                            k_loss = (
                                step_mse[:, k] * k_mask
                            ).sum() / k_mask.sum()
                            self.logs[
                                'world_model_mse_k%d' % (k + 1)
                            ].append(k_loss.detach().item())
                                                   
            # Determinate the next navigation viewpoint
            if self.feedback == 'teacher':
                a_t = nav_targets                 # teacher forcing
            elif self.feedback == 'argmax':
                _, a_t = nav_logits.max(1)        # student forcing - argmax
                a_t = a_t.detach() 
            elif self.feedback == 'sample':
                c = torch.distributions.Categorical(nav_probs)
                self.logs['entropy'].append(c.entropy().sum().item())            # For log
                entropys.append(c.entropy())                                     # For optimization
                a_t = c.sample().detach() 
            elif self.feedback == 'expl_sample':
                _, a_t = nav_probs.max(1)
                rand_explores = np.random.rand(batch_size, ) > self.args.expl_max_ratio  # hyper-param
                if self.args.fusion == 'local':
                    cpu_nav_masks = nav_inputs['vp_nav_masks'].data.cpu().numpy()
                else:
                    cpu_nav_masks = (nav_inputs['gmap_masks'] * nav_inputs['gmap_visited_masks'].logical_not()).data.cpu().numpy()
                for i in range(batch_size):
                    if rand_explores[i]:
                        cand_a_t = np.arange(len(cpu_nav_masks[i]))[cpu_nav_masks[i]]
                        a_t[i] = np.random.choice(cand_a_t)
            else:
                print(self.feedback)
                sys.exit('Invalid feedback option')

            # Determine stop actions
            if self.feedback == 'teacher' or self.feedback == 'sample': # in training
                # a_t_stop = [ob['viewpoint'] in ob['gt_end_vps'] for ob in obs]
                a_t_stop = [ob['viewpoint'] == ob['gt_path'][-1] for ob in obs]
            else:
                a_t_stop = a_t == 0

            # Prepare environment action
            cpu_a_t = []  
            for i in range(batch_size):
                if a_t_stop[i] or ended[i] or nav_inputs['no_vp_left'][i] or (t == self.args.max_action_len - 1):
                    cpu_a_t.append(None)
                    just_ended[i] = True
                else:
                    cpu_a_t.append(nav_vpids[i][a_t[i]])   

            # Make action and get the new state
            self.make_equiv_action(cpu_a_t, gmaps, obs, traj)
            for i in range(batch_size):
                if (not ended[i]) and just_ended[i]:
                    stop_node, stop_score = None, {'stop': -float('inf'), 'og': None}
                    for k, v in gmaps[i].node_stop_scores.items():
                        if v['stop'] > stop_score['stop']:
                            stop_score = v
                            stop_node = k
                    if stop_node is not None and obs[i]['viewpoint'] != stop_node:
                        traj[i]['path'].append(gmaps[i].graph.path(obs[i]['viewpoint'], stop_node))
                    traj[i]['pred_objid'] = stop_score['og']
                    if self.args.detailed_output:
                        for k, v in gmaps[i].node_stop_scores.items():
                            traj[i]['details'][k] = {
                                'stop_prob': float(v['stop']),
                                'obj_ids': [str(x) for x in v['og_details']['objids']],
                                'obj_logits': v['og_details']['logits'].tolist(),
                            }

            # new observation and update graph
            obs = self.env._get_obs()
            self._update_scanvp_cands(obs)
            for i, ob in enumerate(obs):
                if not ended[i]:
                    gmaps[i].update_graph(ob)

            ended[:] = np.logical_or(ended, np.array([x is None for x in cpu_a_t]))

            # Early exit if all ended
            if ended.all():
                break

        if train_ml is not None:
            ml_loss = ml_loss * train_ml / batch_size
            og_loss = og_loss * train_ml / batch_size
            self.loss += ml_loss
            self.loss += og_loss
            self.logs['IL_loss'].append(ml_loss.item())
            self.logs['OG_loss'].append(og_loss.item())

        return traj
