import mujoco
from mujoco import viewer  # 用于可视化

urdf_path = r"D:\PyCharm\Arm-Hand\Arm-Hand\DexterousHand\meshes\Arm-Hand.xml" #Arm-Hand   ArmHand_PPtac

model = mujoco.MjModel.from_xml_path(urdf_path)
data = mujoco.MjData(model)

# 启动可视化窗口
with viewer.launch_passive(model, data) as v:
    while True:
        mujoco.mj_step(model, data)  # 步进仿真
        v.sync()  # 同步画面
