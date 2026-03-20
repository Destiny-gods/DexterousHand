import mujoco.viewer
import time

model = mujoco.MjModel.from_xml_path(r"D:\PyCharm\Arm-Hand\Arm-Hand\DexterousHand\meshes\Arm-Hand.xml")
data = mujoco.MjData(model)

# 1. 把所有动作设为 0（让手伸直）
data.ctrl[:] = 0
mujoco.mj_step(model, data)

# 2. 开启渲染
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # 给指尖一个微小的扰动动作，看它是否震荡
        data.ctrl[7] = 0.5  # 动一下拇指

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.002)