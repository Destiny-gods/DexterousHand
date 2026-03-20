import mujoco
import mujoco.viewer
import numpy as np
import time
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MJ_MODEL_PATH = os.path.join(PROJECT_ROOT, "meshes", "ArmHand_PPtac.xml")
def main():
    # 1. 加载模型
    try:
        model = mujoco.MjModel.from_xml_path(MJ_MODEL_PATH)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(f"Model loaded: {MJ_MODEL_PATH}")

    # 2. 检查维度
    # 预期: 7 (机械臂) + 6 (灵巧手: 拇指2 + 其他四指各1) = 13
    expected_nu = 13
    print(f"nq (Generalized coordinates): {model.nq}")
    print(f"nv (Degrees of freedom): {model.nv}")
    print(f"nu (Actuators/Controls): {model.nu}")

    if model.nu != expected_nu:
        print(f"Warning: Expected {expected_nu} actuators, found {model.nu}")
    else:
        print("Actuator count correct.")

    # 3. 检查关键部件 ID
    # 检查手腕 Link7
    wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Link7")
    print(f"Wrist Body ID (Link7): {wrist_id}")

    # 检查 5 个 R-Tac 传感器 Geom
    sensor_names = [
        "sensor_thumb_tip",
        "sensor_index_tip",
        "sensor_middle_tip",
        "sensor_ring_tip",
        "sensor_little_tip"
    ]

    missing_sensors = []
    for name in sensor_names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid == -1:
            missing_sensors.append(name)

    if missing_sensors:
        print(f"Missing sensors: {missing_sensors}")
    else:
        print("All 5 tactile sensor geoms found.")

    # 4. 物理仿真测试
    print("Starting passive simulation (10 seconds)...")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        while viewer.is_running() and time.time() - start_time < 10:
            step_start = time.time()

            # 发送微小随机控制信号测试稳定性
            data.ctrl[:] = np.random.uniform(-0.1, 0.1, model.nu)

            mujoco.mj_step(model, data)
            viewer.sync()

            # 维持实时速率
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    print("Simulation finished.")


if __name__ == "__main__":
    main()