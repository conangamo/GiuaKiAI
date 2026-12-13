"""
Kiến trúc XLM-RoBERTa 2-Head Hard Parameter Sharing cho Multi-Task ABSA Đa Ngôn Ngữ:
  - Shared Encoder : xlm-roberta-base (hoặc bert-base-multilingual-cased)
  - Head 1 (AE)    : BIO Token Classification (O / B-ASP / I-ASP)
  - Head 2 (ASC)   : Aspect-Token Sentiment Classification (positive / negative / neutral)
  - Head phụ NULL  : Sentence-level CLS Classification (none / positive / negative / neutral)
  - Joint Loss     : L = L_bio + lambda_sent * L_sent(weighted) + lambda_null * L_null(weighted)
"""
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.auto.modeling_auto import AutoModel
from transformers.models.auto.configuration_auto import AutoConfig


class XLMRMultiTaskABSA(nn.Module):
    def __init__(self, model_name="xlm-roberta-base", dropout=0.1,
                 lambda_sent=1.0, lambda_null=0.5):
        super().__init__()
        self.model_name = model_name
        self.dropout_rate = dropout
        self.lambda_sent = lambda_sent
        self.lambda_null = lambda_null

        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        hidden = self.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.bio_head = nn.Linear(hidden, 3)    # O, B-ASP, I-ASP
        self.sent_head = nn.Linear(hidden, 3)   # positive, negative, neutral
        self.null_head = nn.Linear(hidden, 4)   # none, positive, negative, neutral

    def forward(self, input_ids, attention_mask,
                bio_labels=None, sent_labels=None, null_labels=None,
                sent_class_weights=None, null_class_weights=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = self.dropout(out.last_hidden_state)  # [B, L, H]
        cls_out = seq_out[:, 0, :]                     # [B, H]

        bio_logits = self.bio_head(seq_out)            # [B, L, 3]
        sent_logits = self.sent_head(seq_out)          # [B, L, 3]
        null_logits = self.null_head(cls_out)          # [B, 4]

        loss = None
        loss_dict = {}
        if bio_labels is not None:
            loss_bio = F.cross_entropy(bio_logits.view(-1, 3), bio_labels.view(-1), ignore_index=-100)
            loss = loss_bio
            loss_dict["bio"] = loss_bio.item()

            if sent_labels is not None and (sent_labels != -100).any():
                loss_sent = F.cross_entropy(
                    sent_logits.view(-1, 3), sent_labels.view(-1),
                    weight=sent_class_weights, ignore_index=-100
                )
                loss = loss + self.lambda_sent * loss_sent
                loss_dict["sent"] = loss_sent.item()
            else:
                loss_dict["sent"] = 0.0

            if null_labels is not None:
                loss_null = F.cross_entropy(null_logits, null_labels, weight=null_class_weights)
                loss = loss + self.lambda_null * loss_null
                loss_dict["null"] = loss_null.item()

        return {
            "loss": loss,
            "loss_dict": loss_dict,
            "bio_logits": bio_logits,
            "sent_logits": sent_logits,
            "null_logits": null_logits,
        }

    def save_checkpoint(self, save_dir, tokenizer=None):
        os.makedirs(save_dir, exist_ok=True)
        meta = {
            "model_name": self.model_name,
            "dropout": self.dropout_rate,
            "lambda_sent": self.lambda_sent,
            "lambda_null": self.lambda_null,
        }
        with open(os.path.join(save_dir, "xlmr_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        torch.save(self.state_dict(), os.path.join(save_dir, "xlmr_absa.pt"))
        if tokenizer is not None:
            tokenizer.save_pretrained(save_dir)

    @classmethod
    def load_checkpoint(cls, load_dir, device="cpu"):
        with open(os.path.join(load_dir, "xlmr_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        model = cls(**meta)
        state = torch.load(os.path.join(load_dir, "xlmr_absa.pt"), map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model.to(device)
