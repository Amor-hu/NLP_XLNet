# import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
#
# model_name = "microsoft/deberta-v3-base"
#
# # 自动下载 Tokenizer 和模型
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
#
# print("✅ 模型下载并加载成功")



"""
CUDA 环境诊断脚本
"""
import torch
import sys

print("=" * 60)
print("CUDA 环境诊断")
print("=" * 60)

# 1. 检查 PyTorch 版本
print(f"\n1. PyTorch 版本: {torch.__version__}")

# 2. 检查 CUDA 是否可用
cuda_available = torch.cuda.is_available()
print(f"2. CUDA 是否可用: {cuda_available}")

# 3. 检查 CUDA 版本
if cuda_available:
    print(f"3. CUDA 版本: {torch.version.cuda}")
    print(f"4. cuDNN 版本: {torch.backends.cudnn.version()}")
    print(f"5. 当前 CUDA 设备数: {torch.cuda.device_count()}")

    # 显示所有 GPU 信息
    for i in range(torch.cuda.device_count()):
        print(f"\n   GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"   - 内存总量: {torch.cuda.get_device_properties(i).total_mem / 1024 ** 3:.2f} GB")
        print(f"   - 计算能力: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")

        # 当前内存使用
        allocated = torch.cuda.memory_allocated(i) / 1024 ** 3
        reserved = torch.cuda.memory_reserved(i) / 1024 ** 3
        print(f"   - 已分配内存: {allocated:.2f} GB")
        print(f"   - 已预留内存: {reserved:.2f} GB")
else:
    print("\n⚠ CUDA 不可用！可能的原因：")
    print("   1. 安装的是 CPU 版本的 PyTorch")
    print("   2. CUDA Toolkit 未正确安装")
    print("   3. 显卡驱动版本过旧")
    print("   4. 环境变量配置错误")

# 4. 检查是否在 Conda 环境中
conda_prefix = sys.prefix
print(f"\n6. Python 环境: {sys.executable}")
print(f"7. Conda 环境: {conda_prefix}")

# 5. 测试 CUDA 操作
print("\n" + "=" * 60)
print("CUDA 功能测试")
print("=" * 60)

try:
    # 创建一个简单的 tensor 并移到 GPU
    if cuda_available:
        x = torch.tensor([1.0, 2.0, 3.0]).cuda()
        y = x * 2
        print("✓ CUDA 张量运算正常")
        print(f"  测试结果: {y}")
    else:
        print("✗ 无法进行 CUDA 测试")
except Exception as e:
    print(f"✗ CUDA 运算失败: {e}")

# 6. 提供解决方案建议
print("\n" + "=" * 60)
print("解决方案建议")
print("=" * 60)

if not cuda_available:
    print("\n请按照以下步骤修复：\n")
    print("步骤 1: 卸载当前的 PyTorch")
    print("  pip uninstall torch torchvision torchaudio")
    print("\n步骤 2: 访问 https://pytorch.org/get-started/locally/")
    print("  或者运行以下命令安装 CUDA 版本：")
    print("\n  # CUDA 11.8 版本")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("\n  # CUDA 12.1 版本（推荐）")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("\n步骤 3: 验证安装")
    print("  python check_cuda.py")
else:
    print("\n✓ CUDA 已正确配置，可以开始训练！")

print("\n" + "=" * 60)
