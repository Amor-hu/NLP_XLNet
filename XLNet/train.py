import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np

from config import *
from data import create_dataloaders
from model import DeBERTaClassifier
from utils import (
    set_seed, plot_training_history, plot_confusion_matrix,
    save_model, calculate_accuracy, epoch_time
)
from sklearn.metrics import classification_report


def train_epoch(model, data_loader, loss_fn, optimizer, device, scheduler):
    model.train()
    total_loss = 0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(data_loader, desc='Training')

    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # 前向传播
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        # 计算损失
        loss = loss_fn(outputs, labels)

        # 计算准确率
        predictions = torch.argmax(outputs, dim=1)
        correct = (predictions == labels).sum().item()

        # 反向传播（使用梯度累积）
        loss = loss / GRADIENT_ACCUMULATION_STEPS
        loss.backward()

        # 每 accumulation_steps 步更新一次参数
        if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # 统计
        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS * len(labels)
        total_correct += correct
        total_samples += len(labels)

        # 更新进度条
        progress_bar.set_postfix({'loss': loss.item() * GRADIENT_ACCUMULATION_STEPS, 'acc': correct / len(labels)})

    # 如果最后有剩余的梯度，也需要更新
    if len(data_loader) % GRADIENT_ACCUMULATION_STEPS != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


def evaluate(model, data_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    total_correct = 0
    total_samples = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        progress_bar = tqdm(data_loader, desc='Evaluating')

        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            # 前向传播
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # 计算损失
            loss = loss_fn(outputs, labels)

            # 计算预测
            predictions = torch.argmax(outputs, dim=1)
            correct = (predictions == labels).sum().item()

            # 统计
            total_loss += loss.item() * len(labels)
            total_correct += correct
            total_samples += len(labels)

            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 更新进度条
            progress_bar.set_postfix({'loss': loss.item(), 'acc': correct / len(labels)})

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc, np.array(all_preds), np.array(all_labels)


def main():
    set_seed()

    # 设置设备
    device = torch.device(DEVICE)
    print(f"使用设备: {device}")

    train_loader, test_loader, tokenizer = create_dataloaders()

    model = DeBERTaClassifier(
        model_name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        dropout_rate=DROPOUT_RATE
    ).to(device)

    print(f"\n模型架构:\n{model}")
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 定义损失函数
    loss_fn = nn.CrossEntropyLoss().to(device)

    # 定义优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # 学习率调度器
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # 训练记录
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []
    best_test_acc = 0.0

    print(f"\n开始训练...")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Total Steps: {total_steps}")
    print(f"Warmup Steps: {warmup_steps}\n")

    # 训练循环
    for epoch in range(EPOCHS):
        start_time = time.time()

        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, loss_fn, optimizer, device, scheduler
        )

        # 评估
        test_loss, test_acc, test_preds, test_labels = evaluate(
            model, test_loader, loss_fn, device
        )

        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        # 记录
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)

        # 打印结果
        print(f'\nEpoch {epoch + 1}/{EPOCHS}')
        print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}')
        print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}')
        print(f'Time: {epoch_mins}m {epoch_secs}s\n')

        # 保存最佳模型
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_model(model, optimizer, epoch + 1, test_acc, MODEL_SAVE_PATH)
            print(f'>>> 保存新最佳模型! Test Accuracy: {test_acc:.4f}\n')

    # 最终评估
    print(f'\n{"=" * 50}')
    print(f'训练完成!')
    print(f'最佳测试准确率: {best_test_acc:.4f}')
    print(f'{"=" * 50}\n')

    # 加载最佳模型进行最终评估
    print("加载最佳模型进行最终评估...")
    best_model = DeBERTaClassifier().to(device)
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device)
    best_model.load_state_dict(checkpoint['model_state_dict'])

    _, final_acc, final_preds, final_labels = evaluate(
        best_model, test_loader, loss_fn, device
    )

    # 打印分类报告
    print("\n分类报告:")
    print(classification_report(
        final_labels, final_preds,
        target_names=['Negative', 'Positive'],
        digits=4
    ))

    # 绘制图表
    plot_training_history(train_losses, test_accuracies)
    plot_confusion_matrix(final_labels, final_preds)

    print(f"\n最终测试准确率: {final_acc:.4f}")
    print(f"模型已保存到: {MODEL_SAVE_PATH}")


if __name__ == '__main__':
    main()