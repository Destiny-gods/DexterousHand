import mujoco
import mujoco.viewer
import numpy as np
import time

# 加载模型
model = mujoco.MjModel.from_xml_path("D:\PyCharm\Arm-Hand\Arm-Hand\DexterousHand\meshes\Arm-Hand.xml")
data = mujoco.MjData(model)

# 启动 viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    while viewer.is_running():
        now = time.time()

        # === 手动测试：让大拇指像雨刷一样摆动 ===
        # 这里的索引 7 和 8 对应 Arm-Hand.xml 里 Actuator 的顺序
        # 假设前7个是机械臂，第8个(index 7)是 thumb1

        # 让 thumb1 (根部) 往复运动
        # data.ctrl[13:] = 1
        data.ctrl[6] = 1.57
        data.ctrl[10] = np.sin(now * 2) * 4.0
        data.ctrl[11] = np.sin(now * 2) * 4.0
        # # 让 thumb2 (弯曲) 往复运动，测试能不能弯到底
        # data.ctrl[9] = (np.sin(now * 2) + 1) / 2 * 1.2  # 0 到 1.2

        mujoco.mj_step(model, data)
        viewer.sync()