import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import os
from tqdm import tqdm

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CallbackList, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env

# 本地模块
from DAPG_PPO import DAPG_PPO
from env import HandGraspPlaceEnv
from expert import ScriptedExpert
from config import (
    PROJECT_ROOT, MODEL_SAVE_DIR, LOG_DIR, TB_LOG_DIR,
    ACTION_DIM, N_ENVS, LEARNING_RATE, N_STEPS, BATCH_SIZE, N_EPOCHS,
    GAMMA, GAE_LAMBDA, CLIP_RANGE, MAX_GRAD_NORM,
    TOTAL_TIMESTEPS, EVAL_FREQ, N_EVAL_EPISODES, MAX_SUCCESS_RATE,
    create_dirs
)

# 路径定义
EXPERT_DATA_PATH = os.path.join(PROJECT_ROOT, "expert_data.npz")
BC_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "bc_pretrained_model")
VEC_NORM_PATH = os.path.join(MODEL_SAVE_DIR, "vec_normalize.pkl")
FINAL_IL_RL_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "final_il_rl_model")


def collect_expert_data_if_needed(n_episodes=50):
    """采集专家数据"""
    if os.path.exists(EXPERT_DATA_PATH):
        print(f"[*] 专家数据已存在: {EXPERT_DATA_PATH}")
        return

    print(f"[*] 正在采集 {n_episodes} 条专家轨迹...")
    env = HandGraspPlaceEnv(render_mode=None)
    expert = ScriptedExpert(env)

    observations, actions = [], []
    success_count = 0

    pbar = tqdm(total=n_episodes, desc="采集进度")
    while success_count < n_episodes:
        obs, _ = env.reset()
        done = False
        expert.state = 0
        episode_obs, episode_acts = [], []

        while not done:
            action = expert.get_action()
            episode_obs.append(obs)
            episode_acts.append(action)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if expert.state == 5:  # 成功状态
                observations.extend(episode_obs)
                actions.extend(episode_acts)
                success_count += 1
                pbar.update(1)
                break

    pbar.close()
    env.close()
    np.savez(EXPERT_DATA_PATH, obs=np.array(observations), actions=np.array(actions))
    print(f"[*] 数据已保存，Shape: Obs{np.array(observations).shape}, Act{np.array(actions).shape}")


def pretrain_behavior_cloning(model, env, raw_expert_obs, raw_expert_actions, epochs=100, batch_size=64):

    print("[*] 正在准备 BC 数据...")


    env.obs_rms.update(raw_expert_obs)

    mean = env.obs_rms.mean
    var = env.obs_rms.var
    norm_obs = (raw_expert_obs - mean) / np.sqrt(var + 1e-8)
    norm_obs = np.clip(norm_obs, -10, 10).astype(np.float32)


    obs_tensor = torch.tensor(norm_obs, dtype=torch.float32).to(model.device)
    act_tensor = torch.tensor(raw_expert_actions, dtype=torch.float32).to(model.device)

    dataset = TensorDataset(obs_tensor, act_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.policy.parameters(), lr=3e-4)  # BC 学习率可以稍大
    loss_fn = nn.MSELoss()
    model.policy.set_training_mode(True)

    print(f"[*] 开始 BC 训练 ({epochs} Epochs)...")
    pbar = tqdm(range(epochs), desc="BC Loss")
    for epoch in pbar:
        epoch_loss = 0
        for batch_obs, batch_act in dataloader:
            optimizer.zero_grad()
            # 获取策略的确定性输出 (Mean)
            dist = model.policy.get_distribution(batch_obs)
            pred_action = dist.mode()

            loss = loss_fn(pred_action, batch_act)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # 显示 Loss 进度
        if (epoch + 1) % 10 == 0:
            pbar.set_postfix({"Loss": f"{epoch_loss / len(dataloader):.4f}"})

    model.save(BC_MODEL_PATH)
    env.save(VEC_NORM_PATH)  # <--- 必须保存这个 .pkl 文件
    print(f" BC 模型已保存: {BC_MODEL_PATH}.zip")
    print(f" 环境统计量已保存: {VEC_NORM_PATH}")


class StopOnSuccessRate(BaseCallback):
    def __init__(self, max_success_rate: float = 0.98, verbose: int = 0):
        super().__init__(verbose)
        self.max_success_rate = max_success_rate

    def _on_step(self) -> bool:
        return True

    def _on_evaluation_end(self) -> None:
        if self.locals.get("eval_env") and hasattr(self.locals["eval_env"], "get_episode_infos"):
            infos = self.locals["eval_env"].get_episode_infos()
            if len(infos) > 0:
                success_rate = sum(i.get("place_success", 0) for i in infos) / len(infos)
                if success_rate >= self.max_success_rate:
                    print(f"\n[*] 达到目标成功率 {success_rate:.2f}，停止训练！")
                    self.model.stop_training = True


def main():
    create_dirs()
    # 1. 采集数据
    collect_expert_data_if_needed(n_episodes=50)  # 建议改为 100+ 条以提高泛化性
    raw_data = np.load(EXPERT_DATA_PATH)
    raw_expert_obs = raw_data['obs']
    raw_expert_actions = raw_data['actions']


    train_env = make_vec_env(lambda: Monitor(HandGraspPlaceEnv()), n_envs=N_ENVS, vec_env_cls=SubprocVecEnv)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.)


    model = DAPG_PPO(
        "MlpPolicy",
        train_env,
        expert_obs_raw=raw_expert_obs,
        expert_actions=raw_expert_actions,
        bc_coef=1.0,  # [修改] 提高 BC 权重，强迫不忘
        learning_rate=5e-5,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_range=CLIP_RANGE,
        max_grad_norm=MAX_GRAD_NORM,
        verbose=1,
        tensorboard_log=TB_LOG_DIR,
        device="auto"
    )


    bc_zip = BC_MODEL_PATH + ".zip"

    # 只要这俩文件有一个不存在，就重新跑 BC
    if not os.path.exists(bc_zip) or not os.path.exists(VEC_NORM_PATH):
        print("未找到完整的 BC 模型或统计量，开始重新 BC 预训练...")
        # 增加 Epoch 到 200，确保学会
        pretrain_behavior_cloning(model, train_env, raw_expert_obs, raw_expert_actions, epochs=300)
    else:
        print(f" 发现现有 BC 模型，正在加载...")
        # A. 加载权重
        bc_model = PPO.load(BC_MODEL_PATH)
        model.policy.load_state_dict(bc_model.policy.state_dict())

        print(f"[*] 正在恢复 VecNormalize 统计量: {VEC_NORM_PATH}")
        loaded_env = VecNormalize.load(VEC_NORM_PATH, train_env.venv)  # 将统计量注入到底层 env
        train_env.obs_rms = loaded_env.obs_rms
        train_env.ret_rms = loaded_env.ret_rms
        print("环境统计量恢复完成！")

    # 5. 准备评估环境
    eval_env = make_vec_env(lambda: Monitor(HandGraspPlaceEnv()), n_envs=1)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)
    eval_env.training = False  # 评估时不更新统计量
    eval_env.obs_rms = train_env.obs_rms  # 强行同步

    # 6. 重置方差 (防止抖动)
    with torch.no_grad():
        model.policy.log_std.fill_(-2.0)  # exp(-2) ≈ 0.13

    # 7. 开始 RL 微调
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(MODEL_SAVE_DIR, "best_il_rl"),
        log_path=os.path.join(LOG_DIR, "eval_il_rl"),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        render=False,
        callback_after_eval=StopOnSuccessRate(max_success_rate=MAX_SUCCESS_RATE)
    )

    print(f"开始 RL 微调 ")
    model.learn(
        total_timesteps=int(TOTAL_TIMESTEPS),
        callback=CallbackList([eval_callback]),
        tb_log_name="PPO_BC_Finetune",
        progress_bar=True
    )

    model.save(FINAL_IL_RL_MODEL_PATH)
    train_env.save(os.path.join(MODEL_SAVE_DIR, "final_vec_normalize.pkl"))  # 训练完也保存一下统计量
    print(f"[*] 训练完成！")
    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()