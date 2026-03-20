def generate_tactile_array(body_name="index", rows=12, cols=8, spacing=0.0012):
    sites_xml = ""
    sensors_xml = ""

    # 假设指尖中心的基础坐标 (根据你的模型微调)
    base_x = -0.0085
    base_y = 0.045
    base_z = -0.006

    print(f"")
    for r in range(rows):
        for c in range(cols):
            # 以中心点为基准向四周扩散生成网格
            offset_x = (c - cols / 2) * spacing
            offset_y = (r - rows / 2) * spacing

            site_name = f"{body_name}_tac_{r}_{c}"
            pos_x = base_x + offset_x
            pos_y = base_y + offset_y
            pos_z = base_z - 0.0005  # 稍微突出表面一点点以便接触

            sites_xml += f'  <site name="{site_name}" pos="{pos_x:.5f} {pos_y:.5f} {pos_z:.5f}" size="0.0005" type="box" rgba="1 0 0 1"/>\n'
            sensors_xml += f'  <touch name="sensor_{site_name}" site="{site_name}"/>\n'

    print(sites_xml)
    print(f"")
    print(sensors_xml)


# 运行脚本生成食指的阵列
generate_tactile_array("index", 12, 8)