import mujoco

# 替换为你的URDF路径（绝对路径更可靠）
urdf_path = "/home/user/PycharmProjects/DexterousHand/你的URDF文件.urdf"
# 替换为输出MJCF路径
mjcf_path = "/home/user/PycharmProjects/DexterousHand/转换后的模型.xml"

# 核心：加载URDF并直接保存为MJCF（无需f.write）
model = mujoco.MjModel.from_xml_path(urdf_path)
mujoco.mj_saveLastXML(mjcf_path, model)  # 此函数直接将模型写入文件，无需返回值