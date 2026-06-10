"""
工具函数 - 训练辅助功能
"""
import os
import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from config import *


def set_seed(seed=SEED):
    """设置随机种子以确保可重复性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_save_directory():
    """创建保存目录"""
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        print(f"创建保存目录: {SAVE_DIR}")


def calculate_accuracy(logits, labels):
    """计算准确率"""
    predictions = torch.argmax(logits, dim=1)
    return accuracy_score(labels.cpu().numpy(), predictions.cpu().numpy())


def epoch_time(start_time, end_time):
    """计算 epoch 耗时"""
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs


def plot_training_history(train_losses, val_accuracies, save_path='training_history.png'):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 训练损失曲线
    ax1.plot(train_losses, 'b-', label='Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Over Epochs')
    ax1.legend()
    ax1.grid(True)

    # 验证准确率曲线
    ax2.plot(val_accuracies, 'g-', label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Validation Accuracy Over Epochs')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练历史图已保存到: {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names=['Negative', 'Positive'],
                          save_path='confusion_matrix.png'):
    """
    绘制混淆矩阵
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    # 添加数值标注
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"混淆矩阵图已保存到: {save_path}")
    plt.close()


def save_model(model, optimizer, epoch, accuracy, filepath):
    """
    保存模型

    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前 epoch
        accuracy: 准确率
        filepath: 保存路径
    """
    create_save_directory()
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy
    }
    torch.save(checkpoint, filepath)
    print(f"模型已保存到: {filepath}")


def load_model(model, filepath, device=None):
    """
    加载模型

    Args:
        model: 模型实例
        filepath: 模型路径
        device: 设备

    Returns:
        model: 加载后的模型
        checkpoint: 检查点信息
    """
    if device is None:
        device = DEVICE

    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"模型已从 {filepath} 加载")
    print(f"Epoch: {checkpoint['epoch']}, Accuracy: {checkpoint['accuracy']:.4f}")

    return model, checkpoint
