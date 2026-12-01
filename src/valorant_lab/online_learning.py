"""Opt-in PPO with bounded, train-only demonstration rehearsal between rollouts."""
from __future__ import annotations

import numpy as np
import torch
from stable_baselines3 import PPO

from .bc_checkpoint import dataset_fingerprint
from .bc_data import CachedDemonstrations, cache_bytes, select_cache, training_sample_indices
from .bc_objective import behavioral_loss, make_class_weights, train_action_counts
from .scenario import action_sizes, noop
from .dataset import read_demonstration_chunk, expert_sample_mask
from .rehearsal_sampling import (reset_prefix_examples, rehearsal_batch_indices,
    action_event_groups, event_rehearsal_indices, stationary_history_rows, cap_idle_run_indices)


class RehearsalPPO(PPO):
    """Alternate normal PPO updates with a fixed number of supervised updates.

    No demonstrations, labels or diagnostics enter environment observations or
    inference. This is alternating rehearsal, not a modification of PPO's
    clipped objective. The rehearsal sampler resumes from its saved counter;
    full online trajectories are not bitwise reproducible after an env restart.
    """

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            "_rehearsal_dataset", "_rehearsal_indices", "_rehearsal_weights", "_rehearsal_prefixes",
            "_rehearsal_pitch_groups", "_paired_replay_bank", "_paired_replay_groups"]

    def configure_paired_replay(self, arrays, source_identity, *, variant, fraction=.25,
                               pitch_balance_fraction=0.):
        if variant not in ('native', 'replayed') or not np.isfinite(fraction) or not 0 < fraction <= .5:
            raise ValueError('Invalid paired replay variant/fraction')
        if not np.isfinite(pitch_balance_fraction) or not 0 <= pitch_balance_fraction <= .5:
            raise ValueError('Invalid paired pitch-balance fraction')
        identity = {**source_identity, 'variant': variant, 'fraction': fraction}
        if pitch_balance_fraction:
            identity['pitch_balance'] = {'version': 1, 'fraction': pitch_balance_fraction,
                                         'method': 'uniform_observed_bins'}
        if getattr(self, 'paired_replay_identity', identity) != identity:
            raise ValueError('Paired replay data or recipe changed on resume')
        self.paired_replay_identity = identity
        self._paired_replay_bank = (torch.as_tensor(arrays[variant], device=self.device),
                                   torch.as_tensor(arrays['actions'], device=self.device))
        self._paired_replay_groups = {int(v):np.flatnonzero(arrays['actions'][:, 4] == v)
                                     for v in np.unique(arrays['actions'][:, 4])}
        return identity

    def configure_rehearsal(self, episodes, config, *, updates=4, batch_size=256, seed=42,
                            cache_mib=1024, reset_prefix_fraction=0., pitch_event_fraction=0.,
                            stationary_history_fraction=0., idle_run_cap=0, idle_scenario_ids=()):
        if updates < 1 or batch_size < 1 or seed < 0:
            raise ValueError("Rehearsal updates/batch must be positive and seed nonnegative")
        if not np.isfinite(reset_prefix_fraction) or not 0 <= reset_prefix_fraction <= .5:
            raise ValueError("Reset-prefix fraction must be finite and between 0 and 0.5")
        for name, fraction in (("Pitch-event", pitch_event_fraction), ("Stationary-history", stationary_history_fraction)):
            if not np.isfinite(fraction) or not 0 <= fraction <= .5:
                raise ValueError(f"{name} fraction must be finite and between 0 and 0.5")
        if isinstance(idle_run_cap, bool) or not isinstance(idle_run_cap, int) or idle_run_cap < 0:
            raise ValueError('Idle run cap must be a nonnegative integer')
        if isinstance(idle_scenario_ids, str) or any(not isinstance(x, str) or not x for x in idle_scenario_ids):
            raise ValueError('Idle scenario IDs must be a sequence of nonempty strings')
        idle_scenario_ids = sorted(set(idle_scenario_ids))
        if idle_scenario_ids and not idle_run_cap:
            raise ValueError('Idle scenario restriction requires an enabled cap')
        train = [episode for episode in episodes if episode[1]["split"] == "train"]
        if not train:
            raise ValueError("Rehearsal requires training demonstrations")
        indices, sampling = training_sample_indices(train, "skip")
        prefixes = reset_prefix_examples(train, indices)
        if idle_run_cap:
            eligible = [not idle_scenario_ids or m['scenario']['id'] in idle_scenario_ids for _, m in train]
            if not any(eligible):
                raise ValueError('Idle cap has no eligible training episodes')
            labels = np.concatenate([np.concatenate([read_demonstration_chunk(p, m, i)[1]
                for i in range(len(m['chunks']))])[expert_sample_mask(m)] for p, m in train])
            before_cap = len(indices)
            indices = cap_idle_run_indices(labels, indices, [int(expert_sample_mask(m).sum()) for _, m in train],
                                           noop(config), idle_run_cap, eligible)
            prefixes = prefixes[np.isin(prefixes[:, 0], indices)]
            sampling['idle_run_cap'] = {'cap': idle_run_cap, 'scenario_ids': idle_scenario_ids,
                'removed_samples': before_cap - len(indices)}
        if reset_prefix_fraction and (not len(prefixes) or int(min(batch_size, len(indices)) * reset_prefix_fraction) < 1):
            raise ValueError("Requested reset-prefix rehearsal has no usable samples in its batch")
        identity = {"dataset_fingerprint": dataset_fingerprint(train),
                    "episode_ids": [meta["episode_id"] for _, meta in train],
                    "samples": len(indices), "updates_per_rollout": updates,
                    "batch_size": batch_size, "seed": seed, "initial_idle_policy": "skip",
                    "class_balance": "sqrt", "class_weight_cap": 8.}
        # Keep the legacy zero-fraction identity byte-for-byte compatible.
        if reset_prefix_fraction:
            identity["reset_prefix"] = {"version": 1, "fraction": reset_prefix_fraction,
                                        "examples": len(prefixes)}
        if pitch_event_fraction:
            identity["pitch_events"] = {"version": 1, "fraction": pitch_event_fraction,
                                        "zero_index": int(noop(config)[4]), "balance": "observed_bins"}
        if stationary_history_fraction:
            identity["stationary_history"] = {"version": 1, "fraction_of_nonprefix": stationary_history_fraction}
        if idle_run_cap:
            identity['idle_run_cap'] = {'version': 1, 'cap': idle_run_cap, 'scenario_ids': idle_scenario_ids}
        if getattr(self, "rehearsal_identity", identity) != identity:
            raise ValueError("Rehearsal dataset or settings changed on resume")
        location = select_cache("auto", cache_bytes(train), cache_mib * 1024**2, self.device)
        if location == "stream":
            raise ValueError("Rehearsal exceeds decoded cache budget; use a larger cache budget")
        self._rehearsal_dataset = CachedDemonstrations(train, self.device if location == "cuda" else "cpu")
        self._rehearsal_indices = indices
        self._rehearsal_prefixes = prefixes
        self._rehearsal_pitch_groups = (action_event_groups(self._rehearsal_dataset.actions.cpu().numpy(),
            indices, head=4, neutral=int(noop(config)[4])) if pitch_event_fraction else {})
        # Fail before the first optimizer mutation when the requested pool is empty.
        size = min(batch_size, len(indices))
        if pitch_event_fraction:
            event_rehearsal_indices(indices[:size - min(int(size * reset_prefix_fraction), len(prefixes))],
                self._rehearsal_pitch_groups, batch_size=size, fraction=pitch_event_fraction, seed=seed, update=0)
        counts = train_action_counts(train, action_sizes(config), indices)
        self._rehearsal_weights = make_class_weights(counts, "sqrt", 8., device=self.device)
        self.rehearsal_identity = identity
        self.rehearsal_updates = getattr(self, "rehearsal_updates", 0)
        return {**identity, "cache": location, "sampling": sampling}

    def _rehearsal_batch(self):
        identity = self.rehearsal_identity
        indices, prefixes = rehearsal_batch_indices(self._rehearsal_indices, self._rehearsal_prefixes,
            identity["batch_size"], identity.get("reset_prefix", {}).get("fraction", 0.),
            identity["seed"], self.rehearsal_updates)
        indices = event_rehearsal_indices(indices, self._rehearsal_pitch_groups,
            batch_size=len(indices) + len(prefixes), fraction=identity.get("pitch_events", {}).get("fraction", 0.),
            seed=identity["seed"], update=self.rehearsal_updates)
        images, actions = self._rehearsal_dataset.batch(indices)
        stationary = stationary_history_rows(len(indices),
            identity.get("stationary_history", {}).get("fraction_of_nonprefix", 0.),
            identity["seed"], self.rehearsal_updates)
        # Corrections must use the actual local pre-handoff history. The legacy
        # repeated-frame augmentation is only permitted on ordinary demos.
        stationary = stationary[~self._rehearsal_dataset.correction_samples[indices[stationary]]]
        if len(stationary):
            rows = torch.as_tensor(stationary, device=images.device)
            images[rows] = images[rows, -3:].repeat(1, images.shape[1] // 3, 1, 1)
        if len(prefixes):
            extra_images, extra_actions = self._rehearsal_dataset.batch(prefixes[:, 0])
            # batch() gathers a new tensor. Never write into cached/raw frames.
            keep = torch.as_tensor(prefixes[:, 1], device=extra_images.device)
            channels = torch.arange(extra_images.shape[1], device=extra_images.device)
            mask = channels[None, :] < extra_images.shape[1] - keep[:, None] * 3
            extra_images.masked_fill_(mask[:, :, None, None], 0)
            images = torch.cat((images, extra_images))
            actions = torch.cat((actions, extra_actions))
        if hasattr(self, 'paired_replay_identity'):
            if not hasattr(self, '_paired_replay_bank'):
                raise RuntimeError('Reattach paired replay pixels before continuing training')
            from .paired_replay import mix_paired_batch
            images, actions = mix_paired_batch(images, actions, self._paired_replay_bank,
                fraction=self.paired_replay_identity['fraction'], seed=identity['seed'], update=self.rehearsal_updates,
                pitch_groups=self._paired_replay_groups,
                pitch_balance_fraction=self.paired_replay_identity.get('pitch_balance', {}).get('fraction', 0.))
        return images, actions

    def _rehearse(self):
        if not hasattr(self, "_rehearsal_dataset"):
            raise RuntimeError("Reattach the original training demonstrations before continuing rehearsal PPO")
        identity = self.rehearsal_identity
        self.policy.set_training_mode(True)
        losses = []
        for _ in range(identity["updates_per_rollout"]):
            # Counter-based sampling preserves the next batch across save/load.
            images, actions = self._rehearsal_batch()
            images, actions = images.to(self.device), actions.to(self.device)
            loss = behavioral_loss(self.policy.get_distribution(images), actions, self._rehearsal_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite rehearsal loss; stop before optimizer update")
            self.policy.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.policy.optimizer.step()
            self.rehearsal_updates += 1
            losses.append(float(loss.detach()))
        return float(np.mean(losses))

    def train(self):
        # Fail before any PPO mutation if a resumed model lost its data attachment.
        if not hasattr(self, "_rehearsal_dataset"):
            raise RuntimeError("Reattach the original training demonstrations before continuing rehearsal PPO")
        if hasattr(self, 'paired_replay_identity') and not hasattr(self, '_paired_replay_bank'):
            raise RuntimeError('Reattach paired replay pixels before continuing training')
        super().train()
        loss = self._rehearse()
        self.logger.record("train/rehearsal_loss", loss)
        self.logger.record("train/rehearsal_updates", self.rehearsal_updates)
