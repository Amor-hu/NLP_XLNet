import torch

# 数据相关配置
DATA_DIR = "aclImdb"
MAX_LENGTH = 128
BATCH_SIZE = 2
NUM_WORKERS = 0

# 模型相关配置
# 使用本地缓存的模型路径
MODEL_NAME = "microsoft/deberta-v3-base"
LOCAL_MODEL_PATH = 'E:\study\pythonProjectXLNet\XLNet\models--microsoft--deberta-v3-base\snapshots\8ccc9b6f36199bec6961081d44eb72fb3f7353f3'
NUM_CLASSES = 2
DROPOUT_RATE = 0.3

# 训练相关配置
EPOCHS = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRADIENT_ACCUMULATION_STEPS = 1  # 梯度累积步数，等效 batch_size = 8 * 2 = 16

# 设备配置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 随机种子
SEED = 42

# 保存路径
SAVE_DIR = "saved_models"
MODEL_SAVE_PATH = f"{SAVE_DIR}/deberta_v3_imdb.pth"