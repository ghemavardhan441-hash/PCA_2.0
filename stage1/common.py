"""Shared config, paths, data split, dataset and model for Stage 1.
Model, split and dataset code are copied unchanged from the original Colab run."""
import os, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoModel

MODEL_NAME = "microsoft/codebert-base"
MAX_LEN = 512
BATCH_SIZE = 16
SEED = 42
LABEL_COLS = ["func_label", "param_label", "dep_label", "ctx_label"]
LABEL_NAMES = ["Functional", "Parametric", "Dependency", "Contextual"]
AMB_KEYS = ["func", "param", "dep", "ctx"]
# Validation-tuned thresholds from the reported run (order: func, param, dep, ctx)
REPORTED_THRESHOLDS = [0.44, 0.20, 0.29, 0.67]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# All paths are relative to the repository root; scripts can be launched from any folder.
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
ANNOTATIONS = "data/annotations_LABELED.xlsx"
AUGMENTED = "data/augmented_all_combined.json"
CHECKPOINT = "checkpoints/pca_ambiguity_detector.pt"   # originally named best_ambiguity_detector_v3.pt
CHECKPOINT_SHA256 = "6dad732f60e79dd9a64b5b1e0ab9b2ba000a196e6640d89a298768039283e2ab"
CHECKPOINT_SIZE = 499_462_188
# Public download location (GitHub Release asset). Override with the PCA_CHECKPOINT_URL environment variable.
CHECKPOINT_URL = os.environ.get(
    "PCA_CHECKPOINT_URL",
    "https://github.com/ghemavardhan441-hash/PCA_2.0/releases/download/stage1-checkpoint/pca_ambiguity_detector.pt")
OUTDIR = "outputs/stage1"
REFDIR = "reference_results/stage1"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_annotations(path):
    """Load the 798 labelled benchmark prompts and add helper columns."""
    df = pd.read_excel(path, engine="openpyxl")
    df["input_text"] = df["prompt"].astype(str)
    df["label_combo"] = df[LABEL_COLS].astype(str).agg("-".join, axis=1)
    return df


def split_original(df):
    """70/15/15 stratified split (seed 42). Same calls as the original run."""
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["label_combo"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label_combo"])
    return train_df, val_df, test_df


class AmbiguityDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len=MAX_LEN):
        self.texts = dataframe["input_text"].tolist()
        self.labels = dataframe[LABEL_COLS].values.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], truncation=True, max_length=self.max_len,
                             padding="max_length", return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.labels[idx], dtype=torch.float32)}


class AmbiguityDetector(nn.Module):
    """CodeBERT encoder + 2-layer head; one logit per ambiguity type."""

    def __init__(self, model_name=MODEL_NAME, num_labels=4, dropout=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(h, 256), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(256, num_labels))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.last_hidden_state[:, 0, :])

    def predict_proba(self, input_ids, attention_mask):
        return torch.sigmoid(self.forward(input_ids, attention_mask))


def load_model(path):
    model = AmbiguityDetector()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(DEVICE).eval()
