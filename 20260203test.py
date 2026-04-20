import time
from pymodbus.client import ModbusTcpClient
import csv
import os
from datetime import datetime

# 配置参数
IP = "192.168.11.210"
PORT = 6000
THRESHOLD = 50          # 触觉触碰阈值，按实测调整
CHECK_INTERVAL = 0.1     # 检测间隔（秒）
ANGLE_INTERVAL = 10

DATA_SAVE_DIR = "expert_data"  # 数据保存目录
os.makedirs(DATA_SAVE_DIR, exist_ok=True)  # 确保目录存在

# 寄存器字典
regdict = {
    'ID': 1000,
    'baudrate': 1001,
    'clearErr': 1004,
    'forceClb': 1009,
    'angleSet': 1486,
    'forceSet': 1498,
    'speedSet': 1522,
    'angleAct': 1546,
    'forceAct': 1582,
    'Current': 1594,
    'errCode': 1606,
    'statusCode': 1612,
    'temp': 1618,
    'actionSeq': 2320,
    'actionRun': 2322
}

# 触觉区域定义：(名称, 起始地址, 寄存器数)
FINGER_AREAS = [
    ("小拇指指端", 3000, 9),
    ("小拇指指尖", 3018, 96),
    ("小拇指指腹", 3210, 80),
    ("无名指指端", 3370, 9),
    ("无名指指尖", 3388, 96),
    ("无名指指腹", 3580, 80),
    ("中指指端",   3740, 9),
    ("中指指尖",   3758, 96),
    ("中指指腹",   3950, 80),
    ("食指指端",   4110, 9),
    ("食指指尖",   4128, 96),
    ("食指指腹",   4320, 80),
    ("大拇指指端",  4480, 9),
    ("大拇指指尖",  4498, 96),
    ("大拇指指中",  4690, 9),
    ("大拇指指腹",  4708, 96),
]
PALM_AREA = ("掌心", 4900, 112)
TOUCH_AREAS = [area[0] for area in FINGER_AREAS] + [PALM_AREA[0]]

def write_register(client, address, values):
    try:
        response = client.write_registers(address, values)
        if response.isError():
            print(f"写入寄存器{address}失败: {response}")
    except Exception as e:
        print(f"写入寄存器异常: {e}")

def write6(client, reg_name, val):
    if reg_name in ['angleSet', 'forceSet', 'speedSet']:
        val_reg = []
        for i in range(6):
            val_reg.append(val[i] & 0xFFFF)  # 取低16位
        write_register(client, regdict[reg_name], val_reg)
    else:
        print('函数调用错误，正确方式：str的值为\'angleSet\'/\'forceSet\'/\'speedSet\'，val为长度为6的list，值为0~1000，允许使用-1作为占位符')

def read_register(client, address, count=1):
    try:
        response = client.read_holding_registers(address, count)
        return response.registers if not response.isError() else []
    except Exception as e:
        print(f"读取寄存器{address}异常: {e}")
        return []

def read6(client, reg_name):
    # 检查寄存器名称是否在允许的范围内
    if reg_name in ['angleSet', 'forceSet', 'speedSet', 'angleAct', 'forceAct', 'Current']:
        # 直接读取与reg_name对应的寄存器，读取的数量为6
        val = read_register(client, regdict[reg_name], 6)
        if len(val) < 6:
            print('没有读到数据')
            return
        print(f"读到的值{reg_name}依次为：", end='')
        for v in val:
            print(v, end=' ')
        print()
        return val

    elif reg_name in ['errCode', 'statusCode', 'temp']:
        # 读取错误代码、状态代码或温度，每次读取3个寄存器
        val_act = read_register(client, regdict[reg_name], 3)
        if len(val_act) < 3:
            print('没有读到数据')
            return

        # 初始化存储高低位的数组
        results = []

        # 将每个寄存器的高位和低位分开存储
        for i in range(len(val_act)):
            # 读取当前寄存器和下一个寄存器
            low_byte = val_act[i] & 0xFF  # 低八位
            high_byte = (val_act[i] >> 8) & 0xFF  # 高八位

            results.append(high_byte)
            results.append(low_byte)

        print('读到的值依次为：', end='')
        for v in results:
            print(v, end=' ')
        print()
        return results

    else:
        print(
            '函数调用错误，正确方式：str的值为\'angleSet\'/\'forceSet\'/\'speedSet\'/\'angleAct\'/\'forceAct\'/\'Current\'/\'errCode\'/\'statusCode\'/\'temp\'')
    
def read_touch(client, area_name, threshold=THRESHOLD):
    if area_name =='掌心':
        data = read_register(client, PALM_AREA[1], PALM_AREA[2])
    for name, addr, count in FINGER_AREAS:
        if name==area_name:
            data = read_register(client, addr, count)
    print(f"读到{area_name}触觉数据依次为：", end='')
    for v in data:
        print(v, end=' ')
    print()

def is_region_touched(client, area_name, threshold=THRESHOLD):
    if area_name =='掌心':
        data = read_register(client, PALM_AREA[1], PALM_AREA[2])
        return max(data) > threshold if data else False
    for name, addr, count in FINGER_AREAS:
        if name==area_name:
            data = read_register(client, addr, count)
            return max(data) > threshold if data else False
    print('函数调用错误，正确方式：str的值为 手指名称+指端/指尖/指中(仅大拇指)/指腹 or 掌心')
    return false

def get_all_touch_states(client):
    touch_states = {}
    for name, _, _ in FINGER_AREAS:
        touch_states[name] = 1 if is_region_touched(client, name) else 0
    touch_states['掌心'] = 1 if is_region_touched(client, '掌心') else 0
    return touch_states

def init_data_writer():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(DATA_SAVE_DIR, f"expert_data_{timestamp}.csv")
    header = [
        'timestamp',
        # 状态空间：angleAct + forceAct + 全触觉区域
        'angleAct_0', 'angleAct_1', 'angleAct_2', 'angleAct_3', 'angleAct_4', 'angleAct_5',
        'forceAct_0', 'forceAct_1', 'forceAct_2', 'forceAct_3', 'forceAct_4', 'forceAct_5',
    ] + TOUCH_AREAS + [
        # 动作空间：angleSet + forceSet + speedSet
        'angleSet_0', 'angleSet_1', 'angleSet_2', 'angleSet_3', 'angleSet_4', 'angleSet_5',
        'forceSet_0', 'forceSet_1', 'forceSet_2', 'forceSet_3', 'forceSet_4', 'forceSet_5',
        'speedSet_0', 'speedSet_1', 'speedSet_2', 'speedSet_3', 'speedSet_4', 'speedSet_5'
    ]
    csv_file = open(filename, 'w', newline='', encoding='utf-8')
    writer = csv.DictWriter(csv_file, fieldnames=header)
    writer.writeheader()
    print(f"数据将保存至：{filename}")
    return csv_file, writer

def record_data(writer, client, angle_set):
    # 基础时间戳
    timestamp = time.time()
    # 状态空间：angleAct + forceAct + 触觉区域
    angle_act = read6(client, 'angleAct')  # 实时角度（状态）
    force_act = read6(client, 'forceAct')  # 实时力反馈（状态）
    touch_states = get_all_touch_states(client)  # 全触觉数据（状态，含手指/掌心）
    # 动作空间：读取当前下发的angleSet/forceSet/speedSet
    current_angleSet = angle_set  # 本次要下发的角度指令
    current_forceSet = read6(client, 'forceSet')  # 当前已配置的力指令
    current_speedSet = read6(client, 'speedSet')  # 当前已配置的速度指令
    # 构造数据行：严格对应表头顺序
    data_row = {
        'timestamp': timestamp,
        # 状态空间 - angleAct
        'angleAct_0': angle_act[0], 'angleAct_1': angle_act[1], 'angleAct_2': angle_act[2],
        'angleAct_3': angle_act[3], 'angleAct_4': angle_act[4], 'angleAct_5': angle_act[5],
        # 状态空间 - forceAct
        'forceAct_0': force_act[0], 'forceAct_1': force_act[1], 'forceAct_2': force_act[2],
        'forceAct_3': force_act[3], 'forceAct_4': force_act[4], 'forceAct_5': force_act[5],
    }
    # 状态空间 - 全触觉数据（FINGER_AREAS+PALM_AREA）
    data_row.update(touch_states)
    # 动作空间 - angleSet
    data_row.update({
        'angleSet_0': current_angleSet[0], 'angleSet_1': current_angleSet[1], 'angleSet_2': current_angleSet[2],
        'angleSet_3': current_angleSet[3], 'angleSet_4': current_angleSet[4], 'angleSet_5': current_angleSet[5],
    })
    # 动作空间 - forceSet
    data_row.update({
        'forceSet_0': current_forceSet[0], 'forceSet_1': current_forceSet[1], 'forceSet_2': current_forceSet[2],
        'forceSet_3': current_forceSet[3], 'forceSet_4': current_forceSet[4], 'forceSet_5': current_forceSet[5],
    })
    # 动作空间 - speedSet
    data_row.update({
        'speedSet_0': current_speedSet[0], 'speedSet_1': current_speedSet[1], 'speedSet_2': current_speedSet[2],
        'speedSet_3': current_speedSet[3], 'speedSet_4': current_speedSet[4], 'speedSet_5': current_speedSet[5],
    })
    # 5. 写入CSV
    writer.writerow(data_row)

def main():
    csv_file, data_writer = init_data_writer()
    # === 1. 连接灵巧手 ===
    client = ModbusTcpClient(IP, port=PORT, timeout=1.0)
    if not client.connect():
        print(f"无法连接 {IP}:{PORT}，请检查网络、供电、IP")
        csv_file.close()
        return

    print(f"已连接灵巧手，触觉阈值 = {THRESHOLD}")

    print('设置灵巧手运动速度参数...')
    speed_set = [1000, 1000, 1000, 1000, 1000, 1000]
    write6(client, 'speedSet', speed_set)
    time.sleep(2)

    print('设置灵巧手抓握力度参数...')
    force_set = [500, 500, 500, 500, 500, 500]
    write6(client, 'forceSet', force_set)
    time.sleep(1)

    print('初始化张开手...')
    angle_set_init = [1000, 1000, 1000, 1000, 1000, 1000]
    write6(client, 'angleSet', angle_set_init)
    time.sleep(2)

    print('做好抓取准备')
    write_register(client, regdict['angleSet']+10, 0)
    time.sleep(3)

    print('确认手部准备姿态')
    for i in range(30):
        angles=read6(client, 'angleAct')
        target_angles = [1000, 1000, 1000, 1000, 1000, 0]
        diffs = [abs(angles[i] - target_angles[i]) for i in range(6)]
        if max(diffs) < 10:
            break
        write6(client, 'angleSet', [1000, 1000, 1000, 1000, 1000, 0])
        if i>28:
            print('手部准备姿态未妥!')
        time.sleep(CHECK_INTERVAL)

    print('请确认已经将手摆放至合适位置后，按Enter键继续：')
    input()
    print('正式开始采集专家数据...可随时按Ctrl+C以停止')
    print('摆放手指...')

    try:
        # 让所有手指放在桌面上
        while True:
            flag = 1
            for name,_,_ in FINGER_AREAS:
                read_touch(client, name)
            angle=read6(client, 'angleAct')
            angle[5]=-1
            if not (is_region_touched(client, '小拇指指端') or is_region_touched(client, '小拇指指尖')):
                flag = 0
                angle[0] -= ANGLE_INTERVAL
            if not (is_region_touched(client, '无名指指端') or is_region_touched(client, '无名指指尖')):
                flag = 0
                angle[1] -= ANGLE_INTERVAL
            if not (is_region_touched(client, '中指指端') or is_region_touched(client, '中指指尖')):
                flag = 0
                angle[2] -= ANGLE_INTERVAL
            if not (is_region_touched(client, '食指指端') or is_region_touched(client, '食指指尖')):
                flag = 0
                angle[3] -= ANGLE_INTERVAL
            if not (is_region_touched(client, '大拇指指端') or is_region_touched(client, '大拇指指尖') or is_region_touched(client, '大拇指指中')):
                flag = 0
                angle[4] -= ANGLE_INTERVAL
            if angle[0]<400:
                angle[0] = -1
            if angle[1]<400:
                angle[1] = -1
            if angle[2]<400:
                angle[2] = -1
            if angle[3]<400:
                angle[3] = -1
            if angle[4]<400:
                angle[4] = -1
            if angle==[-1,-1,-1,-1,-1,-1]:
                print('错误，无法发现碰触物体，程序终止')
                return
            write6(client, 'angleSet', angle)
            record_data(data_writer, client, angle)
            if flag == 1:
                print('所有手指均准备就绪')
                break
            time.sleep(CHECK_INTERVAL)
            if is_region_touched(client, '小拇指指腹'):
                print('错误，小拇指指腹有接触，程序终止')
                return
            if is_region_touched(client, '无名指指腹'):
                print('错误，无名指指腹有接触，程序终止')
                return
            if is_region_touched(client, '中指指腹'):
                print('错误，中指指腹有接触，程序终止')
                return
            if is_region_touched(client, '食指指腹'):
                print('错误，食指指腹有接触，程序终止')
                return
            if is_region_touched(client, '大拇指指腹'):
                print('错误，大拇指指腹有接触，程序终止')
                return
            if is_region_touched(client, '掌心'):
                print('错误，掌心有接触，程序终止')
                return

        # 开始抓取物体
        print('手即将开始抓取，注意实时调整手的姿态以尽量保证更多手指保持在桌面上...可随时按Ctrl+C以停止')
        print('按Enter以继续')
        input()
        while True:
            angles=read6(client, 'angleAct')
            if angles is None:
                print('网络错误，无法读取当前手指角度')
                break
            angle_offset = [-ANGLE_INTERVAL, -ANGLE_INTERVAL, -ANGLE_INTERVAL, -ANGLE_INTERVAL, -ANGLE_INTERVAL, 0]
            angleset = [angles[i] + angle_offset[i] for i in range(6)]
            if is_region_touched(client, '掌心'):
                print('掌心有触碰，抓取结束')
                break
            if not is_region_touched(client, '小拇指指端') or is_region_touched(client, '小拇指指尖'):
                angleset[0] += -ANGLE_INTERVAL
            if not is_region_touched(client, '无名指指端') or is_region_touched(client, '无名指指尖'):
                angleset[1] += -ANGLE_INTERVAL
            if not is_region_touched(client, '中指指端') or is_region_touched(client, '中指指尖'):
                angleset[2] += -ANGLE_INTERVAL
            if not is_region_touched(client, '食指指端') or is_region_touched(client, '食指指尖'):
                angleset[3] += -ANGLE_INTERVAL
            if not is_region_touched(client, '大拇指指端') or is_region_touched(client,'大拇指指尖') or is_region_touched(client, '大拇指指中'):
                angleset[4] += -ANGLE_INTERVAL
            if is_region_touched(client, '小拇指指腹') or angles[0]<400:
                angleset[0] = -1
            if is_region_touched(client, '无名指指腹') or angles[1]<400:
                angleset[1] = -1
            if is_region_touched(client, '中指指腹') or angles[2]<400:
                angleset[2] = -1
            if is_region_touched(client, '食指指腹') or angles[3]<400:
                angleset[3] = -1
            if is_region_touched(client, '大拇指指腹') or angles[4]<400:
                angleset[4] = -1
            angleset[5]=-1
            record_data(data_writer, client, angleset)
            write6(client, 'angleSet', angleset)
            time.sleep(CHECK_INTERVAL)
            angles=read6(client, 'angleAct')
            if angles[0]<400 and angles[1]<400 and angles[2]<400 and angles[3]<400 and angles[4]>600:
                print('手已运动完毕，指腹掌心均无接触')
                break
            elif is_region_touched(client, '小拇指指腹') and is_region_touched(client, '无名指指腹') and is_region_touched(client, '中指指腹') and is_region_touched(client, '食指指腹') and is_region_touched(client, '大拇指指腹'):
                print('所有手指指腹均接触，抓取结束')
                break

        print('按Enter以继续')
        input()

    except KeyboardInterrupt:
        print("\n 用户中断（Ctrl+C）")

    finally:
        # 退出前张开手
        print("正在安全张开手...")
        write6(client, 'angleSet', [1000,1000,1000,1000,1000,1000])
        time.sleep(0.8)
        client.close()
        print("程序已退出")


if __name__ == "__main__":
    main()