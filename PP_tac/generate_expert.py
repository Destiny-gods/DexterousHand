import os
import time
import numpy as np
import mujoco
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML_PATH = os.path.join(PROJECT_ROOT, "meshes", "ArmHand_PPtac.xml")

NUM_EPISODES = 50
MAX_STEPS = 1500
SAVE_DIR = "dataset_force_aware"

# 物理参数
HAND_OFFSET = 0.16

TARGET_NORMAL_FORCE = 2.0
CONTACT_THRESHOLD = 0.1

class OracleTerrain:
    def __init__(self):
        self.randomize()

    def randomize(self):
        self.type = np.random.choice(["flat", "slope", "wave"])
        self.wave_amp = np.random.uniform(0.01, 0.03)
        self.wave_freq = np.random.uniform(10.0, 20.0)
        self.slope_k = np.random.uniform(-0.15, 0.15)

    def get_height(self, x):
        if self.type == "flat":
            return 0.0
        elif self.type == "slope":
            return x * self.slope_k
        elif self.type == "wave":
            return self.wave_amp * np.sin(self.wave_freq * x)
        return 0.0

class ForceAdaptationController:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.current_penetration = 0.000
        self.max_penetration = 0.020

        self.sensor_names = ["sensor_thumb", "sensor_index", "sensor_middle", "sensor_ring"]

    def get_current_force(self):
        """读取当前的法向接触力 (模拟触觉反馈)"""
        if self.model.nsensordata > 0:
            return np.sum(np.abs(self.data.sensordata))
        return 0.0

    def update_depth(self, is_grasping):
        """
        力自适应更新逻辑
        """
        if not is_grasping:
            return 0.0  # 没接触时不额外下压

        current_force = self.get_current_force()

        # 如果当前力小于目标力，说明压得不够深，增加穿透深度
        if current_force < TARGET_NORMAL_FORCE:
            step_size = 0.0005  # 每次加 0.5mm
            self.current_penetration += step_size

        # 限制范围
        self.current_penetration = np.clip(self.current_penetration, 0.0, self.max_penetration)

        return self.current_penetration


# === 4. IK 求解器 (保持不变) ===
class OptimizationSolver:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Link7")
        self.dof_arm = 7

    def solve(self, target_pos, target_quat, target_synergy):
        # ... (IK 逻辑省略，保持不变) ...
        # ---------------------------
        curr_pos = self.data.xpos[self.wrist_id]
        curr_quat = self.data.xquat[self.wrist_id]
        err_pos = target_pos - curr_pos
        neg_curr_quat = np.zeros(4)
        mujoco.mju_negQuat(neg_curr_quat, curr_quat)
        err_quat = np.zeros(4)
        mujoco.mju_mulQuat(err_quat, target_quat, neg_curr_quat)
        err_rot = err_quat[1:] * 2.0
        if err_quat[0] < 0: err_rot *= -1
        err_6d = np.concatenate([err_pos, err_rot])
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.wrist_id)
        J_arm = np.vstack([jacp, jacr])[:, :self.dof_arm]
        lambda_dls = 0.1
        J_inv = J_arm.T @ np.linalg.inv(J_arm @ J_arm.T + lambda_dls * np.eye(6))
        dq_arm = J_inv @ err_6d
        ctrl_arm = self.data.qpos[:self.dof_arm] + dq_arm * 0.6
        ctrl_hand = np.zeros(6)
        ctrl_hand[0] = target_synergy * 1.0
        ctrl_hand[2:] = target_synergy * 1.4
        return np.concatenate([ctrl_arm, ctrl_hand])


# === 5. 数据记录器 ===
class DataRecorder:
    def __init__(self):
        self.buffer = []

    def record(self, data, expert_action, adaptive_depth):
        self.buffer.append({
            "obs": {"qpos": data.qpos.copy(), "sensordata": data.sensordata.copy()},
            "action": expert_action.copy(),
            "info": {"expert_depth": adaptive_depth}
        })

    def save(self, ep_idx, success):
        if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)
        np.save(f"{SAVE_DIR}/ep_{ep_idx}_{'success' if success else 'fail'}.npy", self.buffer)
        self.buffer = []


# === 6. 主程序 ===
def main():
    if not os.path.exists(XML_PATH):
        print("XML Not Found")
        return

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    terrain = OracleTerrain()
    solver = OptimizationSolver(model, data)
    force_ctrl = ForceAdaptationController(model, data)  # 改用力控
    recorder = DataRecorder()

    wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Link7")
    init_qpos = np.array([0, -1.0, 0, -1.5, 0, 1.57, 0] + [0] * 6)

    print("=== 启动 Force-Adaptive 专家采集 (Valid for Rigid Table) ===")

    for ep in range(NUM_EPISODES):
        mujoco.mj_resetData(model, data)
        data.qpos[:len(init_qpos)] = init_qpos
        mujoco.mj_forward(model, data)

        terrain.randomize()
        target_x = np.random.uniform(-0.1, 0.1)

        force_ctrl.current_penetration = 0.0
        has_contacted = False
        grasp_start_time = 0
        success = False
        target_quat_fixed = data.xquat[wrist_id].copy()

        for t in range(MAX_STEPS):
            # 1. 地形规划
            terrain_h = terrain.get_height(target_x)

            # 2. 自适应深度计算
            # 只有当接触并开始用力时，才根据力反馈调整深度
            is_grasping = has_contacted
            adaptive_depth = force_ctrl.update_depth(is_grasping)

            # 目标Z = 地形 + 手长 - 自适应深度
            z_target = terrain_h + HAND_OFFSET - adaptive_depth
            oracle_target_pos = np.array([target_x, 0.0, z_target])

            # 3. 状态机
            if not has_contacted:
                curr_target_pos = oracle_target_pos
                curr_synergy = 0.0

                # 接触检测
                force = force_ctrl.get_current_force()
                if force > CONTACT_THRESHOLD:
                    has_contacted = True
                    grasp_start_time = t
                    print(f"   [Contact] Force={force:.2f}, Start Adaptation...")
            else:
                # 抓取阶段
                # 此时，如果 Force < Target，depth 会在下一帧自动增加
                # IK 会追随新的更深的目标，从而压大 Force
                curr_target_pos = oracle_target_pos

                grasp_t = t - grasp_start_time
                curr_synergy = min(grasp_t / 400.0, 1.0)

                if grasp_t > 600:
                    # 提起逻辑
                    lift_h = (grasp_t - 600) * 0.001
                    curr_target_pos[2] += lift_h
                    if lift_h > 0.1:
                        success = True
                        break

            # 4. 执行
            expert_action = solver.solve(curr_target_pos, target_quat_fixed, curr_synergy)
            data.ctrl[:] = np.clip(expert_action, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(model, data)

            # 5. 记录
            if t % 5 == 0 and has_contacted:
                recorder.record(data, expert_action, adaptive_depth)

        recorder.save(ep, success)
        print(
            f"Episode {ep} End. Final Force: {force_ctrl.get_current_force():.2f}, Depth: {adaptive_depth * 1000:.2f}mm")


if __name__ == "__main__":
    main()