import os

# ======================== 路径配置 ========================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MJ_MODEL_PATH = os.path.join(PROJECT_ROOT, "meshes", "Arm-Hand.xml")
MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "saved_models")
BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_model")
FINAL_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "final_model")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
TB_LOG_DIR = os.path.join(PROJECT_ROOT, "tb_logs")

# ======================== 环境超参数 ========================
# 7-12: 因时灵巧手 (6 DOF: 拇指旋, 拇指弯, 食, 中, 无, 小)
ACTION_DIM = 13
GRASP_THRESHOLD = 0.08
PLACE_THRESHOLD = 0.05
MAX_STEPS_PER_EPISODE = 250
N_ENVS = 32  # 根据显卡显存调整

# ======================== PPO超参数 ========================
LEARNING_RATE = 3e-4
N_STEPS = 256
BATCH_SIZE = 2048
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.001           # 降低熵，减少震荡
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5

# ======================== 训练/评估参数 ========================
TOTAL_TIMESTEPS = 20e6
EVAL_FREQ = 20000
N_EVAL_EPISODES = 5
MAX_SUCCESS_RATE = 0.98

def create_dirs():
    dirs = [MODEL_SAVE_DIR, LOG_DIR, TB_LOG_DIR]
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
create_dirs()