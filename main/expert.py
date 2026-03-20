import numpy as np


class ScriptedExpert:
    def __init__(self, env):
        self.env = env
        self.model = env.model
        self.data = env.data
        self.joint_range = env.joint_range

        # === 内部状态机定义 ===
        self.state = 0
        # 0: APPROACH (水平靠近)
        # 1: DESCEND (垂直下潜)
        # 2: CLOSE (闭合手指)
        # 3: LIFT (尝试抬起)
        # 4: TRANSPORT (运送)

        self.wait_timer = 0  # 用于在抓取阶段停顿，确保抓稳

    def get_action(self):
        # ================= 1. 感知 (Perception) =================
        cube_pos = self.data.xpos[self.env.cube_body_id]
        target_pos = self.data.xpos[self.env.target_body_id]
        hand_pos = self.data.site_xpos[self.env.hand_center_site_id]

        # 计算掌心到方块的水平距离
        grasp_offset = np.array([0, 0.0, 0.0])

        target_xy = cube_pos[:2] + grasp_offset[:2]
        dist_xy = np.linalg.norm(hand_pos[:2] - target_xy)
        dist_z = hand_pos[2] - cube_pos[2]
        dist_final = np.linalg.norm(cube_pos[:2] - target_pos[:2])

        # 检查方块是否物理离地 (用于状态 4 的判定)
        is_lifted = (cube_pos[2] > 0.2)

        # 默认动作
        target_arm_pos = hand_pos.copy()
        target_finger_actions = np.ones(6)*-1  # 默认张开

        # --- 状态跳转逻辑 ---
        if self.state == 0:  # APPROACH
            # 目标：方块上方 20cm
            target_arm_pos = cube_pos + np.array([-0.02, -0.02, 0.2]) + grasp_offset
            # 手指：预备姿态
            target_finger_actions[:] = -1.0

            if dist_xy < 0.04:  # 水平对准了
                self.state = 1

        elif self.state == 1:  # DESCEND
            # 目标：下潜到掌心离地 10cm (全掌包覆的高度)
            target_arm_pos = cube_pos + np.array([-0.02, -0.06, 0.09]) + grasp_offset
            target_finger_actions[:] = -1.0  # 保持笼式预备

            # 如果高度降到位了 (掌心Z 接近 方块Z+0.1)
            if dist_z < 0.09:
                self.state = 2
                self.wait_timer = 15  # 设定抓取等待时间 (比如15帧)

        elif self.state == 2:  # CLOSE
            # 目标：保持位置不动，死命抓
            target_arm_pos = cube_pos + np.array([0, 0, 0.10]) + grasp_offset
            target_finger_actions[:] = 1.0  # [回答问题4] 全力闭合

            self.wait_timer -= 1
            if self.wait_timer <= 0:
                self.state = 3  # 时间到，开始抬

        elif self.state == 3:  # LIFT
            # 目标：直接设到高空
            target_arm_pos =hand_pos + np.array([0, 0, 0.15])
            target_finger_actions[:] = 1.0  # 保持抓紧

            # 只有当方块真的被带起来了，才进下一阶段
            if is_lifted:
                self.state = 4

        elif self.state == 4:  # TRANSPORT
            # 目标：终点
            target_arm_pos[0] = target_pos[0]
            target_arm_pos[1] = target_pos[1]
            target_arm_pos[2] = 0.3
            target_finger_actions[:] = 1.0  # 保持抓紧

            # 如果中途掉了，重置回状态 0 (鲁棒性设计)
            if not is_lifted and dist_xy > 0.1:
                self.state = 0

            if dist_final < 0.04:
                self.state = 5
                self.wait_timer = 15

        elif self.state == 5:
            target_finger_actions[:] = -1.0
            self.wait_timer -= 1
            if self.wait_timer <= 0:
                target_arm_pos = cube_pos + np.array([0, 0, 0.15])


        # ================= 3. 动作输出 =================
        print(self.state)
        # A. 机械臂 IK
        q_arm = self.env._inverse_kinematics(target_arm_pos)
        if len(q_arm) < 7: q_arm = np.append(q_arm, -1.57)  # 锁住手腕角度，保持掌心向下

        # B. 归一化 Arm
        arm_actions = np.zeros(7)
        for i in range(7):
            low, high = self.joint_range[i]
            if high > low:
                raw_val = np.clip(q_arm[i], low, high)
                arm_actions[i] = (raw_val - low) / (high - low) * 2.0 - 1.0

        # C. 手指动作 (全掌 Power Grasp)
        final_finger_actions = np.zeros(6)

        # 如果策略要求闭合 (1.0)
        if target_finger_actions[0] > 0:
            # 拇指内旋 + 弯曲
            final_finger_actions[0] = -1.0
            final_finger_actions[1] = 0.8
            # 其他四指闭合
            final_finger_actions[2:] = 0.4
        else:
            # 如果策略要求预备 (-0.5) 或 张开 (-1.0)
            val = target_finger_actions[0]
            # 拇指外展 (保持张开状态)
            final_finger_actions[0] = -1.0
            # 拇指弯曲关节和其他手指跟随策略值 (微屈)
            final_finger_actions[1] = val
            final_finger_actions[2:] = val

        # D. 拼接
        full_action = np.concatenate([arm_actions, final_finger_actions])
        return np.clip(full_action, -1.0, 1.0)