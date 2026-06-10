import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import numpy as np
from config import *


class IMDBDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_imdb_data(data_dir, split='train'):
    texts = []
    labels = []
    neg_dir = os.path.join(data_dir, split, 'neg')
    for filename in os.listdir(neg_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(neg_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read()
                    texts.append(text)
                    labels.append(0)
            except Exception as e:
                print(f'文件读取失败{filename}:{e}')

    pos_dir = os.path.join(data_dir, split, 'pos')
    for filename in os.listdir(pos_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(pos_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read()
                    texts.append(text)
                    labels.append(1)
            except Exception as e:
                print(f'文件读取失败{filename}:{e}')
    return texts, labels

def create_dataloaders():
    print("正在加载训练数据...")
    train_texts, train_labels = load_imdb_data(DATA_DIR, 'train')
    print(f'训练集大小：{len(train_texts)}')

    print("正在加载测试数据...")
    test_texts, test_labels = load_imdb_data(DATA_DIR, 'test')
    print(f'测试集大小：{len(test_texts)}')

    #tokenizer
    try:
        if LOCAL_MODEL_PATH and os.path.exists(LOCAL_MODEL_PATH):
            print(f"使用本地模型路径: {LOCAL_MODEL_PATH}")
            tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH, local_files_only=True)
        else:
            print(f"加载模型: {MODEL_NAME}")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    except Exception as e:
        print(f"网络加载失败，尝试使用本地缓存...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
            print("成功使用本地缓存模型")
        except Exception as local_e:
            print(f"本地缓存也失败: {local_e}")
            raise local_e

    train_dataset = IMDBDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    test_dataset = IMDBDataset(test_texts, test_labels, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, test_loader, tokenizer
