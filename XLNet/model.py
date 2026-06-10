import torch
import torch.nn as nn
from transformers import AutoModel
from config import *
import os


class DeBERTaClassifier(nn.Module):

    def __init__(self, model_name=MODEL_NAME, num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE):
        super(DeBERTaClassifier, self).__init__()

        # 加载模型，支持离线模式
        try:
            if LOCAL_MODEL_PATH and os.path.exists(LOCAL_MODEL_PATH):
                print(f"使用本地模型路径: {LOCAL_MODEL_PATH}")
                self.deberta = AutoModel.from_pretrained(LOCAL_MODEL_PATH, local_files_only=True)
            else:
                self.deberta = AutoModel.from_pretrained(model_name)
        except Exception as e:
            print(f"网络加载失败，尝试使用本地缓存...")
            try:
                self.deberta = AutoModel.from_pretrained(model_name, local_files_only=True)
                print("成功使用本地缓存模型")
            except Exception as local_e:
                print(f"本地缓存也失败: {local_e}")
                raise local_e

        self.dropout = nn.Dropout(dropout_rate)

        self.classifier = nn.Linear(self.deberta.config.hidden_size, num_classes)

        self._init_classifier()

    def _init_classifier(self):
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask):

        outputs = self.deberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_output = outputs.last_hidden_state[:, 0, :]

        cls_output = self.dropout(cls_output)

        logits = self.classifier(cls_output)

        return logits

    def freeze_bert(self):
        for param in self.deberta.parameters():
            param.requires_grad = False

    def unfreeze_bert(self):
        for param in self.deberta.parameters():
            param.requires_grad = True

    def freeze_except_last_layers(self, num_unfrozen_layers=4):
        self.freeze_bert()

        total_layers = self.deberta.config.num_hidden_layers
        for i in range(total_layers - num_unfrozen_layers, total_layers):
            for param in self.deberta.encoder.layer[i].parameters():
                param.requires_grad = True
