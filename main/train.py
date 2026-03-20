import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList
from stable_baselines3.common.vec_env import VecNormalize
from env import HandGraspPlaceEnv
from config import (
    BEST_MODEL_PATH, FINAL_MODEL_PATH,
    LOG_DIR, TB_LOG_DIR, TOTAL_TIMESTEPS,
    EVAL_FREQ, N_EVAL_EPISODES, MAX_SUCCESS_RATE, N_ENVS,
    LEARNING_RATE, N_STEPS, BATCH_SIZE, N_EPOCHS,
    GAMMA, GAE_LAMBDA, CLIP_RANGE, ENT_COEF, VF_COEF, MAX_GRAD_NORM, create_dirs
)
from stable_baselines3.common.vec_env import DummyVecEnv
# ======================== 自定义成功率停止回调 ========================
class StopOnSuccessRate(BaseCallback):
    """
    在 EvalCallback 评估结束时，根据成功率决定是否提前停止训练。
    成功率定义为 eval 环境中 info["place_success"] 的平均值。
    """

    def __init__(self, max_success_rate: float = 0.95, verbose: int = 1):
        super().__init__(verbose)
        self.max_success_rate = max_success_rate
        self.success_rate = 0.0

    def _on_step(self) -> bool:
        # 不在每一步做事，只在评估结束时检查成功率
        return True

    def _on_evaluation_end(self) -> None:
        # EvalCallback 会把 eval_env 暴露在 locals 里
        eval_env = self.locals.get("eval_env", None)
        if eval_env is None:
            if self.verbose >= 1:
                print("⚠ StopOnSuccessRate: 未找到 eval_env，跳过成功率统计")
            return

        # VecNormalize 包了一层，这里获取 episode_infos
        try:
            episode_infos = eval_env.get_episode_infos()
        except AttributeError:
            # 某些版本需要从底层 venv 取
            if hasattr(eval_env, "venv"):
                episode_infos = eval_env.venv.get_episode_infos()
            else:
                episode_infos = []

        success_count = sum(
            info.get("place_success", 0)
            for info in episode_infos
            if isinstance(info, dict)
        )
        eval_episodes = len(episode_infos) if episode_infos else self.locals.get("n_eval_episodes", 0)
        self.success_rate = success_count / eval_episodes if eval_episodes > 0 else 0.0

        if self.verbose >= 1:
            print(f"\n评估结果：成功率 = {self.success_rate:.2%} ({success_count}/{eval_episodes})")

        if self.success_rate >= self.max_success_rate:
            if self.verbose >= 1:
                print(f"✅ 成功率达到阈值 {self.max_success_rate:.0%}，提前停止训练！")
            self.model.stop_training = True


# ======================== 环境创建（VecNormalize + 日志路径修复） ========================
def create_train_envs():
    # 确保日志目录存在
    os.makedirs(LOG_DIR, exist_ok=True)

    # 训练环境工厂函数
    def make_env():
        return Monitor(HandGraspPlaceEnv(render_mode=None))

    train_env = make_vec_env(
        make_env,
        n_envs=N_ENVS,
        seed=42,
    )
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.)
    # 独立的评估环境
    eval_env = make_vec_env(lambda: Monitor(HandGraspPlaceEnv(render_mode=None)), n_envs=1)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)
    eval_env.training = False
    eval_env.norm_reward = False
    return train_env, eval_env


# ======================== PPO 模型配置 ========================
def create_ppo_model(env):
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_range=CLIP_RANGE,
        ent_coef=ENT_COEF,
        vf_coef=VF_COEF,
        max_grad_norm=MAX_GRAD_NORM,
        verbose=1,
        tensorboard_log=TB_LOG_DIR,
        device="auto"
    )
    print(f"模型运行设备：{model.device}")
    return model


# ======================== 训练回调链配置 ========================
def create_train_callbacks(eval_env):
    """
    创建训练时的回调列表：
    - EvalCallback：定期在 eval_env 上评估
    - StopOnSuccessRate：在 EvalCallback 结束后检查成功率并决定是否提前停止
    """
    success_stop_callback = StopOnSuccessRate(MAX_SUCCESS_RATE, verbose=1)

    eval_callback = EvalCallback(
        eval_env=eval_env,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        log_path=os.path.join(LOG_DIR, "eval"),
        best_model_save_path=BEST_MODEL_PATH,
        deterministic=True,
        render=False,
        callback_after_eval=success_stop_callback
    )

    # 目前只用一个回调，但用 CallbackList 方便以后扩展
    return CallbackList([eval_callback])


# ======================== 训练主流程 ========================
def train_ppo():
    create_dirs()
    print("=" * 60)
    print("训练启动")
    print("=" * 60)

    # 1. 初始化环境（包含 VecNormalize）
    train_env, eval_env = create_train_envs()
    print(f"{N_ENVS} 个并行训练环境，1 个评估环境")

    # 2. 创建 PPO 模型
    model = create_ppo_model(train_env)

    # 3. 配置训练回调
    callbacks = create_train_callbacks(eval_env)

    # 4. 启动训练（progress_bar=True 显示进度条）
    print(f"开始训练，总步数：{int(TOTAL_TIMESTEPS)}")
    model.learn(
        total_timesteps=int(TOTAL_TIMESTEPS),
        tb_log_name="PPO_hand",
        callback=callbacks,
        progress_bar=True
    )

    # 5. 保存最终模型
    model.save(FINAL_MODEL_PATH)
    print(f"训练完成！模型保存路径：")
    print(f"   - 最优模型：{BEST_MODEL_PATH}.zip")
    print(f"   - 最终模型：{FINAL_MODEL_PATH}.zip")

    # 6. 关闭环境
    train_env.close()
    eval_env.close()
    print("\n训练环境已关闭，资源释放完成")


if __name__ == "__main__":
    # 检查依赖
    try:
        import mujoco  # noqa: F401
        import stable_baselines3  # noqa: F401

        print("依赖包检查通过：mujoco、stable_baselines3 已安装")
    except ImportError as e:
        raise ImportError(
            f"依赖包缺失！请安装：pip install mujoco stable-baselines3[extra]，错误：{e}"
        )

    # 启动训练
    train_ppo()

# python -m tensorboard.main --logdir "/home/user/PycharmProjects/DexterousHand/tb_logs" --port 6006