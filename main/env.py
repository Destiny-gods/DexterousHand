import gymnasium as gym
import mujoco
import numpy as np
import os
from config import (
    MJ_MODEL_PATH, ACTION_DIM,
    GRASP_THRESHOLD, PLACE_THRESHOLD, MAX_STEPS_PER_EPISODE
)
class HandGraspPlaceEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    def __init__(self, render_mode=None,debug_render=False):
        super().__init__()
        self.render_mode = render_mode
        self._load_mujoco_model()

        # 自动扫描并加载所有触觉传感器
        self._init_tactile_sensors()

        # ========== 新增：初始化Site ID ==========
        self._init_grasp_site_ids()

        self.viewer = None

        # 动作空间：13维
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )

        # 包含：qpos(19), qvel(19), cube_pos(3), cube_quat(4), target_pos(3), tactile(N), last_action(13)
        self.n_tactile = len(self.tactile_addrs)
        obs_dim = (
                self.model.nq +
                self.model.nv +
                3 + 4 + 3 +
                12+     # cube_pos, cube_quat, target_pos,4个相对向量
                self.n_tactile +
                ACTION_DIM  # last_action
        )
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.cube_body_id = self.model.body("grasp_cube").id
        self.target_body_id = self.model.body("workbench_target").id
        self.hand_center_site_id = self.model.site("hand_center").id

        self.joint_range = []
        for i in range(self.model.nu):
            joint_id = int(self.model.actuator_trnid[i, 0])
            self.joint_range.append(self.model.jnt_range[joint_id])
        self.joint_range = np.array(self.joint_range)
        self.table_z = 0.03
        self.max_steps = MAX_STEPS_PER_EPISODE

        # 课程学习参数
        self.current_step = 0
        self.total_env_steps = 0
        self.curriculum_steps = 15_000_000  # 15M步内逐渐增加难度

        # 动作平滑缓冲
        self.last_action = np.zeros(ACTION_DIM)
        self.action_smoothing = 0.05

        #放置计数
        self.success_counter = 0
        self.required_success_step = 15
        self._init_grasp_site_ids()

        self.thumb_bodies = [
            self.model.body("right_thumb_1").id,
            self.model.body("right_thumb_2").id,
            self.model.body("right_thumb_3").id,
            self.model.body("right_thumb_4").id,
        ]

        self.other_bodies = []
        for finger in ["index", "middle", "ring", "little"]:
            for i in range(1, 3):  # 每个手指有 link1 和 link2
                name = f"right_{finger}_{i}"
                try:
                    self.other_bodies.append(self.model.body(name).id)
                except:
                    pass

        #缓存方块geomID
        cube_bid = self.model.body("grasp_cube").id
        start = self.model.body_geomadr[cube_bid]
        end = start + self.model.body_geomnum[cube_bid]
        self.cube_geom_ids = set(range(start, end))


    def _load_mujoco_model(self):
        if not os.path.exists(MJ_MODEL_PATH):
            raise FileNotFoundError(f"模型文件不存在：{MJ_MODEL_PATH}")
        self.model = mujoco.MjModel.from_xml_path(MJ_MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_step(self.model, self.data)

    def _init_grasp_site_ids(self):

        # 1. 手指抓取Site ID (Grasp Sites - 靠近指腹)
        self.finger_grasp_site_map = {
            "thumb": self.model.site("thumb_grasp_site").id,
            "index": self.model.site("index_grasp_site").id,
            "middle": self.model.site("middle_grasp_site").id,
            "ring": self.model.site("ring_grasp_site").id,
            "little": self.model.site("little_grasp_site").id
        }

        # 2. [补上这个!] 指尖Site ID (Tip Sites - 手指最末端)
        # 这是观测和奖励函数必须用的，之前漏了定义
        self.finger_tip_site_map = {
            "thumb": self.model.site("thumb_tip_site").id,
            "index": self.model.site("index_tip_site").id,
            "middle": self.model.site("middle_tip_site").id,
            "ring": self.model.site("ring_tip_site").id,
            "little": self.model.site("little_tip_site").id
        }

        # 3. 方块表面Site ID
        self.cube_surface_site_map = {
            "front": self.model.site("cube_front").id,
            "back": self.model.site("cube_back").id,
            "left": self.model.site("cube_left").id,
            "right": self.model.site("cube_right").id,
            "top": self.model.site("cube_top").id,
            "bottom": self.model.site("cube_bottom").id
        }
    # 新增：获取Site世界坐标的工具函数
    def _get_site_position(self, site_id):
        """通过Site ID获取世界坐标系下的3D坐标"""
        return self.data.site_xpos[site_id].copy()

    def _init_tactile_sensors(self):
        """自动识别 XML 中的所有 touch 传感器并分类"""
        self.tactile_addrs = []
        self.thumb_sensor_indices = []
        self.other_sensor_indices = []

        # 遍历所有传感器
        current_idx = 0
        for i in range(self.model.nsensor):
            if self.model.sensor_type[i] == mujoco.mjtSensor.mjSENS_TOUCH:
                self.tactile_addrs.append(self.model.sensor_adr[i])
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)

                # 根据名字判断是拇指还是其他手指
                if "thumb" in name:
                    self.thumb_sensor_indices.append(current_idx)
                else:
                    self.other_sensor_indices.append(current_idx)
                current_idx += 1

    def _check_grasp_contact(self):

        thumb_contact_cube = False
        other_contact_cube = False

        # 遍历物理引擎计算出的所有接触点
        for i in range(self.data.ncon):
            contact = self.data.contact[i]

            # 获取接触的两个几何体 ID
            g1, g2 = contact.geom1, contact.geom2

            # 判断哪个是方块
            is_cube_g1 = g1 in self.cube_geom_ids
            is_cube_g2 = g2 in self.cube_geom_ids

            # 如果这个接触跟方块没关系，直接跳过 (过滤掉手指捏手指的情况)
            if not (is_cube_g1 or is_cube_g2):
                continue

            robot_geom = g2 if is_cube_g1 else g1
            robot_body = self.model.geom_bodyid[robot_geom]

            if robot_body in self.thumb_bodies:
                thumb_contact_cube = True

            elif robot_body in self.other_bodies:
                other_contact_cube = True

        return thumb_contact_cube and other_contact_cube

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.current_step = 0
        self.success_counter = 0
        self.last_action = np.zeros(ACTION_DIM)

        #随机化方块 (位置 + 旋转)
        cube_x = 0.05 + self.np_random.uniform(-0.02, 0.02)
        cube_y = -0.10 + self.np_random.uniform(-0.02, 0.02)
        cube_z = self.table_z

        cube_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        adr = self.model.jnt_qposadr[cube_jnt_id]
        self.data.qpos[adr:adr + 3] = [cube_x, cube_y, cube_z]

        #训练初期手离方块近(Easy)，后期远(Hard)
        difficulty = min(1.0, self.total_env_steps / self.curriculum_steps)
        height_offset = 0.15 + 0.2 * difficulty

        target_pos = np.array([cube_x, cube_y, cube_z])
        self._set_arm_pose(target_pos, height_offset=height_offset)
        mujoco.mj_forward(self.model, self.data)
        return self._get_observation(), {}

    def _set_arm_pose(self, target_pos, height_offset):
        # 手腕位置：方块上方 + X轴微偏
        hand_init_pos = target_pos + np.array([-0.08, -0.04, height_offset])
        q_arm = self._inverse_kinematics(hand_init_pos)
        self.data.qpos[:6] = q_arm
        self.data.qpos[6] = 0.0
        self.data.ctrl[:6] = q_arm

    def _inverse_kinematics(self, target_pos):
        hand_center_site_id = self.hand_center_site_id
        q = self.data.qpos[:6].copy()
        q_backup = self.data.qpos[:6].copy()

        for _ in range(40):
            mujoco.mj_forward(self.model, self.data)
            curr_pos = self.data.site_xpos[hand_center_site_id]
            err = target_pos - curr_pos
            if np.linalg.norm(err) < 0.005: break

            jacp = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, None, hand_center_site_id)
            J = jacp[:, :6]
            # 阻尼最小二乘法求解
            dq = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(3)) @ err
            q += dq * 0.5
            self.data.qpos[:6] = q

        final_q = q.copy()
        self.data.qpos[:6] = q_backup
        return final_q

    def _get_tactile(self):
        vals = []
        for adr in self.tactile_addrs:
            vals.append(self.data.sensordata[adr])
        return np.array(vals, dtype=np.float32)

    def _get_observation(self):
        qpos = self.data.qpos[:self.model.nq]
        qvel = self.data.qvel[:self.model.nv]
        cube_pos = self.data.xpos[self.cube_body_id]
        cube_quat = self.data.xquat[self.cube_body_id]
        target_pos = self.data.xpos[self.target_body_id]
        tactile = self._get_tactile()
        hand_pos = self.data.site_xpos[self.hand_center_site_id]
        thumb_tip = self._get_site_position(self.finger_tip_site_map["thumb"])
        index_tip = self._get_site_position(self.finger_tip_site_map["index"])

        vec_palm_cube = cube_pos - hand_pos
        vec_cube_target = target_pos - cube_pos
        vec_thumb_cube = cube_pos - thumb_tip
        vec_index_cube = cube_pos - index_tip
        return np.concatenate([
            qpos, qvel,
            cube_pos, cube_quat, target_pos,
            vec_palm_cube, vec_cube_target, vec_thumb_cube, vec_index_cube,
            tactile, self.last_action
        ]).astype(np.float32)

    def step(self, action):
        self.current_step += 1
        self.total_env_steps += 1

        # 动作平滑 (低通滤波)
        smooth_action = self.action_smoothing * self.last_action + (1 - self.action_smoothing) * action
        self.last_action = smooth_action

        #动作映射 (-1,1 -> joint limits)
        ctrl_action = np.clip(smooth_action, -1.0, 1.0)
        for i in range(self.model.nu):
            low, high = self.joint_range[i]
            target = low + (high - low) * (ctrl_action[i] + 1) / 2
            self.data.ctrl[i] = target

        #步进
        try:
            for _ in range(4):  # 4次物理步 = 1次RL步
                mujoco.mj_step(self.model, self.data)
        except Exception:
            return self._get_observation(), -10.0, True, True, {}

        #计算奖励与状态
        obs = self._get_observation()
        reward, success= self._calculate_reward_paper_inspired(obs)
        truncated = self.current_step >= self.max_steps

        terminated = success


        info = {"place_success": success}
        if self.render_mode == "human": self._render()

        return obs, reward, terminated, truncated, info

    def _calculate_reward_paper_inspired(self, obs):
        # 1. 获取状态信息
        hand_pos = self.data.site_xpos[self.hand_center_site_id]
        cube_pos = self.data.xpos[self.cube_body_id]
        target_pos = self.data.xpos[self.target_body_id]

        dist_hand_cube = np.linalg.norm(hand_pos - cube_pos)
        dist_cube_target = np.linalg.norm(cube_pos - target_pos)
        cube_height = cube_pos[2]

        # 2. 核心状态判定
        is_grasping_physics = self._check_grasp_contact()

        # 动态高度阈值：初始高度 + 5cm (确保越过托盘围墙)
        LIFT_HEIGHT = 0.05
        TARGET_HEIGHT = 0.18
        REACH_DIST = 0.04

        # 3. 奖励计算
        reward = 0.0

        # 基础惩罚：促使快速完成，减少无用动作
        reward -= 0.01
        reward -= np.sum(np.square(self.last_action)) * 0.001

        # 异常状态检测
        if cube_height < 0.005:
            return -10.0, False

        # --- Stage 1: Reaching (靠近) ---
        # 仅在未达标抬起高度时给予，防止拿起来后为了刷靠近分而抖动
        if cube_height < LIFT_HEIGHT:
            reach_reward = 1.0 - np.tanh(5.0 * dist_hand_cube)
            reward += reach_reward

        # --- Stage 2: Grasping (物理接触) ---
        if is_grasping_physics:
            reward += 2.0
        # --- Stage 3: Lifting (离地 & 提拉) ---
        is_lifted = cube_height > LIFT_HEIGHT

        # [严苛判定] 必须同时满足：高度达标 + 物理抓取
        if is_lifted :
            if not is_grasping_physics:
                reward -= 5.0
                if cube_height > 0.15:
                    reward -= 10.0

            else:
                reward += 5.0
                # 密集高度奖励
                reward += (cube_height - LIFT_HEIGHT) * 10.0
                if TARGET_HEIGHT == cube_height:
                     reward +=2.0
                # 防击飞/防掉落判定
                if dist_hand_cube > 0.12:
                    reward -= 5.0  # 惩罚击飞
                else:
                    target_reward = 1.0 - np.tanh(5.0 * dist_cube_target)
                    reward += target_reward * 5.0

        # --- Stage 5: Success (任务完成) ---
        is_success = False

        # 判定条件：到达目标点 + 抓取状态/极近距离
        if dist_cube_target < REACH_DIST:
            if is_grasping_physics or dist_hand_cube < 0.1:
                reward += 20.0
                is_success = True

        return reward, is_success

    def _render(self):
        if self.viewer is None:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer: self.viewer.close()


# ============================
# Debug main: 直接看环境
# ============================
if __name__ == "__main__":
    import time
    import numpy as np

    EPISODES = 5
    MAX_STEPS = 300
    FPS = 30
    SLEEP_DT = 1.0 / FPS

    # 直接开 human，看环境
    env = HandGraspPlaceEnv(render_mode="human")

    print("=== Debug Env: run 5 episodes ===")

    for ep in range(EPISODES):
        print(f"\n[Episode {ep+1}/{EPISODES}] reset")
        obs, info = env.reset()

        # reset 后停一下，专门看初始状态（是否嵌底）
        for _ in range(FPS):   # ~1 秒
            env._render()
            time.sleep(SLEEP_DT)

        ep_reward = 0.0

        for step in range(MAX_STEPS):
            # 用随机动作（你也可以改成零动作）
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward

            env._render()
            time.sleep(SLEEP_DT)

            if terminated or truncated:
                print(
                    f"[Episode {ep+1}] done at step {step}, "
                    f"reward={ep_reward:.2f}"
                )
                break

        # episode 之间多停一会儿，方便观察
        for _ in range(FPS * 2):  # 2 秒
            env._render()
            time.sleep(SLEEP_DT)

    env.close()
    print("=== Debug finished ===")