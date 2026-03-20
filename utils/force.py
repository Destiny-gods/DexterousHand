import mujoco
import mujoco.viewer
import numpy as np

# 加载模型
model = mujoco.MjModel.from_xml_path("/home/user/PycharmProjects/DexterousHand/meshes/Arm-Hand.xml")
data = mujoco.MjData(model)

# 找到立方体力执行器的 ID（对应 XML 中的 name）
force_x_id = model.actuator("cube_force_x").id
force_y_id = model.actuator("cube_force_y").id
force_z_id = model.actuator("cube_force_z").id

# 开启仿真可视化
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # --------------------------
        # 定义要施加的力（单位：N）
        # --------------------------
        fx = 10.0  # x 方向力
        fy = 0.0   # y 方向力
        fz = 0.0   # z 方向力

        # --------------------------
        # 直接将力赋值给执行器的控制信号
        # --------------------------
        data.ctrl[force_x_id] = fx
        data.ctrl[force_y_id] = fy
        data.ctrl[force_z_id] = fz

        # --------------------------
        # 执行一步仿真
        # MuJoCo 会自动施加 data.ctrl 中定义的力
        # --------------------------
        mujoco.mj_step(model, data)

        # 更新视图
        viewer.sync()