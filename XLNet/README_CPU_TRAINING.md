# DeBERTa-V3 IMDB 情感分析 - CPU 训练优化指南

## 问题诊断

错误代码 `0xC0000005` 是内存访问违规，通常由以下原因导致：
- **内存不足**：DeBERTa-V3-base 有 1.8 亿参数，在 CPU 上训练消耗大量内存
- **Batch size 过大**：原始设置 batch_size=16, max_length=512 会占用约 10-15GB 内存
- **数据加载问题**：pin_memory 在 CPU 上无用且可能引起问题

## 已实施的优化方案

### 1. 降低序列长度
```python
MAX_LENGTH = 256  # 从 512 降到 256，减少 50% 内存占用
```
- IMDB 评论平均长度约 200-250 tokens
- 256 足以覆盖大部分评论，几乎不影响性能

### 2. 减小 Batch Size
```python
BATCH_SIZE = 8  # 从 16 降到 8，减少 50% 内存占用
```

### 3. 梯度累积（保持有效 batch size）
```python
GRADIENT_ACCUMULATION_STEPS = 2
# 等效 batch_size = 8 * 2 = 16
```
- 通过梯度累积补偿小 batch size
- 保持与原来相同的训练效果

### 4. 禁用 pin_memory
```python
pin_memory=False  # CPU 训练时不需要
```

### 5. 离线模型加载
- 自动使用本地缓存，避免网络超时
- 优先尝试网络，失败后自动切换到本地

## 预期内存占用

优化后的配置：
- **峰值内存**：约 6-8 GB
- **训练速度**：CPU 上约 1-2 小时/epoch（取决于 CPU 性能）

## 如果仍然遇到内存问题

### 方案 A：进一步降低配置

修改 `config.py`：
```python
MAX_LENGTH = 128          # 进一步降低序列长度
BATCH_SIZE = 4            # 进一步降低 batch size
GRADIENT_ACCUMULATION_STEPS = 4  # 增加累积步数（等效 batch_size=16）
```

### 方案 B：只训练分类层（两阶段训练）

修改 `train.py`，在第一阶段冻结 DeBERTa：
```python
# 创建模型后添加
model.freeze_bert()  # 冻结预训练层，只训练分类头

# 第一阶段训练 1-2 个 epoch
# 然后解冻最后几层
model.unfreeze_bert()
# 或只解冻最后 4 层
model.freeze_except_last_layers(num_unfrozen_layers=4)
```

### 方案 C：使用更小的模型

修改 `config.py` 使用蒸馏版本：
```python
MODEL_NAME = "microsoft/deberta-v3-small"  # 只有 44M 参数（base 是 184M）
```

## 训练监控建议

1. **打开任务管理器**监控内存使用
2. **关闭其他程序**释放更多内存
3. **耐心等待**：CPU 训练较慢是正常的

## 预期性能

在 IMDB 测试集上：
- **准确率**：92-94%
- **训练时间**：CPU 上约 4-8 小时（4 epochs）

## 常见问题

### Q: 训练太慢怎么办？
A: 
- 减少 epochs 到 2-3（DeBERTa 收敛快）
- 使用较小的训练集（如只用 50% 数据）

### Q: 还是内存不足？
A:
- 采用方案 A + B 组合
- 考虑使用 Google Colab 免费 GPU

### Q: 如何验证模型效果？
A:
- 训练完成后会自动生成评估报告
- 查看 `classification_report` 和混淆矩阵

## 下一步

运行训练：
```bash
python train.py
```

训练完成后可以使用推理脚本测试：
```bash
python inference.py
```

祝训练顺利！
