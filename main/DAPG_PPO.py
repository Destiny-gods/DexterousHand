import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from stable_baselines3 import PPO
from stable_baselines3.common.utils import obs_as_tensor, explained_variance
from gymnasium import spaces
import numpy as np
from typing import List


class DAPG_PPO(PPO):
    def __init__(self, policy, env, expert_obs_raw=None, expert_actions=None, bc_coef=0.1, **kwargs):

        super().__init__(policy, env, **kwargs)
        self.bc_coef = bc_coef

        # 1. 保存专家数据 Tensor
        if expert_obs_raw is not None and expert_actions is not None:

            self.expert_obs_raw_tensor = torch.as_tensor(expert_obs_raw).float().clone().detach()
            self.expert_actions_tensor = torch.as_tensor(expert_actions).float().clone().detach().to(self.device)

            # 初始化加载器
            self._setup_expert_loader()
        else:
            self.expert_obs_raw_tensor = None
            self.expert_actions_tensor = None
            self.expert_loader = None
            self.expert_iterator = None

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["expert_loader", "expert_iterator", "expert_dataset"]

    def _setup_expert_loader(self):
        """辅助函数：初始化 DataLoader 和 Iterator"""
        if self.expert_obs_raw_tensor is not None and self.expert_actions_tensor is not None:
            self.expert_dataset = TensorDataset(self.expert_obs_raw_tensor, self.expert_actions_tensor)
            # Batch size 使用 PPO 的 batch_size
            self.expert_loader = DataLoader(self.expert_dataset, batch_size=self.batch_size, shuffle=True)
            self.expert_iterator = iter(self.expert_loader)

    def _get_expert_batch(self):
        """无限循环获取专家数据 Batch"""
        # [Lazy Init] 如果加载模型后迭代器丢失，这里会自动重建
        if not hasattr(self, "expert_iterator") or self.expert_iterator is None:
            if self.expert_obs_raw_tensor is not None:
                self._setup_expert_loader()
            else:
                # 如果连数据都没了，说明加载有问题，或者是纯预测模式
                raise ValueError("DAPG Error: 专家数据丢失，无法重建迭代器。")

        try:
            batch = next(self.expert_iterator)
        except StopIteration:
            self.expert_iterator = iter(self.expert_loader)
            batch = next(self.expert_iterator)
        return batch[0], batch[1]

    def _normalize_obs(self, obs_tensor, env):

        # 1. NaN 防御
        if torch.isnan(obs_tensor).any():
            obs_tensor = torch.nan_to_num(obs_tensor, nan=0.0)

        rms = None
        try:
            if hasattr(env, "obs_rms"):
                rms = env.obs_rms
            elif hasattr(env, "venv") and hasattr(env.venv, "obs_rms"):
                rms = env.venv.obs_rms
        except Exception:
            pass

        if rms is None:
            return obs_tensor.to(self.device)

        mean = torch.tensor(rms.mean).float()
        var = torch.tensor(rms.var).float()
        epsilon = 1e-8

        norm_obs = (obs_tensor.cpu() - mean) / torch.sqrt(var + epsilon)
        norm_obs = torch.clamp(norm_obs, -10.0, 10.0)

        return norm_obs.to(self.device)

    def train(self):

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        clip_range = self.clip_range(self._current_progress_remaining) if callable(self.clip_range) else self.clip_range
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining) if callable(
                self.clip_range_vf) else self.clip_range_vf

        losses = []
        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True

        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                # Re-evaluate the policy on the rollout data
                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()

                # Normalize advantage
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy
                ratio = torch.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -torch.mean(-log_prob)
                else:
                    entropy_loss = -torch.mean(entropy)

                entropy_losses.append(entropy_loss.item())


                # 1. 获取 RAW 数据
                expert_obs_raw_batch, expert_actions_batch = self._get_expert_batch()

                # 2. 归一化 (含 NaN 防御)
                current_expert_obs = self._normalize_obs(expert_obs_raw_batch, self.env)

                # 获取策略在专家状态下的动作分布
                distribution = self.policy.get_distribution(current_expert_obs)
                # 获取分布的均值/众数 (Deterministic Action)
                pred_expert_actions = distribution.mode()

                bc_loss = F.mse_loss(pred_expert_actions, expert_actions_batch)

                # 权重衰减
                current_bc_coef = self.bc_coef * self._current_progress_remaining

                # 4. 总 Loss
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + current_bc_coef * bc_loss
                # ============================================================

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

                losses.append(loss.item())

            if not continue_training:
                break

        self._n_updates += self.n_epochs
        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/bc_loss", bc_loss.item())
        self.logger.record("train/bc_coef", current_bc_coef)

        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", torch.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)