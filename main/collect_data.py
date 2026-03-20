import numpy as np
import time
from env import HandGraspPlaceEnv
from expert import ScriptedExpert


def collect_demos(n_episodes=100, save_path="expert_data.npz"):
    env = HandGraspPlaceEnv(render_mode="human")  # 开启渲染方便看专家怎么玩
    expert = ScriptedExpert(env)

    observations = []
    actions = []

    success_count = 0

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        expert.state = 0
        episode_obs = []
        episode_acts = []
        while not done:
            # 获取专家动作
            action = expert.get_action()

            # 存数据
            episode_obs.append(obs)
            episode_acts.append(action)

            # 执行
            obs, reward, terminated, truncated, info = env.step(action)
            env._render()

            done = terminated or truncated
            step += 1

            # 如果成功抓起并放置，才把这一局的数据保存下来
            # 这样只学习成功的经验
            if info.get("place_success", False):
                print(f"Episode {ep} Success!")
                observations.extend(episode_obs)
                actions.extend(episode_acts)
                success_count += 1
                break  # 成功了就直接下一局

        print(f"Episode {ep} finished. Current success: {success_count}")

    # 保存
    if len(observations) > 0:
        np.savez(save_path, obs=np.array(observations), actions=np.array(actions))
        print(f"数据收集完成！共 {len(observations)} 步数据。")
    else:
        print("没有收集到成功数据，请检查专家逻辑。")


if __name__ == "__main__":
    collect_demos()