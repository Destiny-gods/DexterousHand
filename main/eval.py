import os
import time
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from env import HandGraspPlaceEnv
from config import BEST_MODEL_PATH, FINAL_MODEL_PATH

# 如果 config 中没有定义，使用默认值
try:
    from config import N_TEST_EPISODES
except ImportError:
    N_TEST_EPISODES = 10


def evaluate_model(model_dir, n_episodes=10, render=True):
    """
    Args:
        model_dir: 模型所在的文件夹或文件路径
        n_episodes: 测试回合数
        render: 是否渲染
    """

    possible_paths = [
        model_dir,  # 直接传入的路径
        os.path.join(model_dir, "best_model.zip"),  # 文件夹下的 zip
        model_dir + ".zip"  # 补充后缀
    ]

    model_path = None
    for p in possible_paths:
        if os.path.exists(p) and os.path.isfile(p):
            model_path = p
            break

    if model_path is None:
        raise FileNotFoundError(f"❌ 找不到模型文件！请检查路径: {model_dir}")

    print(f" 加载模型: {model_path}")

    # ================= 2. 加载模型与环境 =================
    try:
        # custom_objects 确保兼容性
        model = PPO.load(model_path, device="cpu")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 创建环境 (render_mode="human" 开启可视化窗口)
    render_mode = "human" if render else None
    env = HandGraspPlaceEnv(render_mode=render_mode)

    print(f"\n🎥 开始可视化评估 (共 {n_episodes} 回合)...")
    print("=" * 60)
    print(f"{'Episode':<10} | {'Status':<10} | {'Reward':<10} | {'Steps':<8} | {'Dist to Target':<15}")
    print("-" * 60)

    # ================= 3. 评估循环 =================
    success_count = 0
    total_rewards = []

    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        step_count = 0

        while not (done or truncated):
            # 获取动作 (deterministic=True 移除随机性，展示最优策略)
            action, _ = model.predict(obs, deterministic=True)

            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            step_count += 1

            # 稍微降低渲染速度，让人眼能看清动作 (可选)
            if render:
                time.sleep(0.02)

                # --- 获取真实距离用于打印 (直接从环境底层数据获取) ---
        # 因为 info 里没有传距离，我们手动计算一下用于展示
        try:
            cube_pos = env.data.xpos[env.cube_body_id]
            target_pos = env.data.xpos[env.target_body_id]
            final_dist = np.linalg.norm(cube_pos - target_pos)
        except:
            final_dist = 0.0

        is_success = info.get("place_success", False)
        if is_success:
            success_count += 1
            status_str = "✅ 成功"
        else:
            status_str = "❌ 失败"

        total_rewards.append(episode_reward)

        # 实时打印本回合结果
        print(f"{episode + 1:<10} | {status_str:<10} | {episode_reward:<10.2f} | {step_count:<8} | {final_dist:.3f} m")

    # ================= 4. 结果汇总 =================
    env.close()

    avg_reward = np.mean(total_rewards)
    success_rate = (success_count / n_episodes) * 100

    print("=" * 60)
    print(f"📊 评估总结:")
    print(f"   - 成功率: {success_rate:.1f}% ({success_count}/{n_episodes})")
    print(f"   - 平均奖励: {avg_reward:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    # 默认尝试加载 best_model，如果没有则加载 final_model
    # 优先检查 config 中的 BEST_MODEL_PATH

    target_path = BEST_MODEL_PATH
    if not os.path.exists(target_path) and not os.path.exists(target_path + ".zip"):
        print(f"⚠️ 未找到 Best Model，尝试加载 Final Model: {FINAL_MODEL_PATH}")
        target_path = FINAL_MODEL_PATH

    evaluate_model(target_path, n_episodes=N_TEST_EPISODES, render=True)