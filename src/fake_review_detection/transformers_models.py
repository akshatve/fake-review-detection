"""Fine-tuned transformer detectors (requires the `transformers` extra)."""

import tempfile

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from torch import nn
from transformers import (
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from .data import SEED
from .evaluation import Prediction

BASELINES = {"DistilBERT": "distilbert-base-uncased", "RoBERTa": "roberta-base"}
PARAPHRASER = "humarin/chatgpt_paraphraser_on_T5_base"

MAX_LENGTH = 256
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2e-5
EPOCHS = 2

ROBUST_EPOCHS = 1
CONSISTENCY_WEIGHT = 0.3      # weight on the paraphrase-consistency loss
DROPPED_COMPONENTS = 5        # top principal directions removed from [CLS] space
PCA_COMPONENTS = 50


def subsample(texts, labels, n):
    """Draw n reviews without replacement, or keep all if n is None."""
    if n is None:
        return texts, labels
    picked = np.random.RandomState(SEED).choice(len(texts), min(n, len(texts)), replace=False)
    return texts[picked], labels[picked]


def _device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            [str(t) for t in texts], truncation=True, padding="max_length", max_length=MAX_LENGTH
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def finetune_classifier(model_name, train_texts, train_labels, test_texts):
    """Fine-tune a Hugging Face sequence classifier and predict the test set."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    train_set = ReviewDataset(train_texts, train_labels, tokenizer)
    test_set = ReviewDataset(test_texts, np.zeros(len(test_texts)), tokenizer)

    with tempfile.TemporaryDirectory() as output_dir:
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=EPOCHS,
                per_device_train_batch_size=BATCH_SIZE,
                per_device_eval_batch_size=EVAL_BATCH_SIZE,
                learning_rate=LEARNING_RATE,
                seed=SEED,
                logging_steps=200,
                save_strategy="no",
                report_to="none",
            ),
            train_dataset=train_set,
        )
        trainer.train()
        logits = trainer.predict(test_set).predictions

    p_ai = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    return Prediction(labels=(p_ai >= 0.5).astype(int), p_ai=p_ai)


@torch.no_grad()
def paraphrase(texts, device):
    """Generate one paraphrase per review with a T5 model."""
    tokenizer = AutoTokenizer.from_pretrained(PARAPHRASER)
    model = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASER).to(device).eval()
    paraphrases = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = [f"paraphrase: {t}" for t in texts[start:start + BATCH_SIZE]]
        inputs = tokenizer(
            batch, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt"
        ).to(device)
        output = model.generate(**inputs, max_new_tokens=64, num_beams=1, do_sample=False)
        paraphrases.extend(tokenizer.batch_decode(output, skip_special_tokens=True))
    return paraphrases


class RobustRoberta(nn.Module):
    """RoBERTa encoder that exposes its [CLS] embedding next to the logits."""

    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("roberta-base")
        self.head = nn.Linear(self.backbone.config.hidden_size, 2)

    def embed(self, input_ids, attention_mask):
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state[:, 0]

    def forward(self, input_ids, attention_mask):
        cls = self.embed(input_ids, attention_mask)
        return cls, self.head(cls)


def train_robust(train_texts, train_labels, test_texts):
    """Paraphrase-consistency training followed by restricted embeddings.

    1. Pull the [CLS] embeddings of a review and its paraphrase together, so
       the detector relies on signal that survives rewording.
    2. Remove the top principal directions of the embedding space (Kuznetsov
       et al., 2024) and fit a logistic head on what remains.
    """
    device = _device()
    train_texts = [str(t) for t in train_texts]
    labels = torch.tensor(np.asarray(train_labels).astype(int))
    paraphrases = paraphrase(train_texts, device)

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    def encode(texts):
        return tokenizer(
            texts, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt"
        )

    def batch_of(encoded, index):
        return encoded["input_ids"][index].to(device), encoded["attention_mask"][index].to(device)

    model = RobustRoberta().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    cross_entropy = nn.CrossEntropyLoss()
    cosine = nn.CosineSimilarity(dim=1)
    originals, reworded = encode(train_texts), encode(paraphrases)

    model.train()
    for _ in range(ROBUST_EPOCHS):
        order = torch.randperm(len(train_texts))
        for index in order.split(BATCH_SIZE):
            cls, logits = model(*batch_of(originals, index))
            cls_reworded, _ = model(*batch_of(reworded, index))
            consistency = (1 - cosine(cls, cls_reworded)).mean()
            loss = cross_entropy(logits, labels[index].to(device)) + CONSISTENCY_WEIGHT * consistency
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def embed(texts):
        model.eval()
        encoded = encode(texts)
        return np.vstack([
            model.embed(*batch_of(encoded, index)).cpu().numpy()
            for index in torch.arange(len(texts)).split(EVAL_BATCH_SIZE)
        ])

    train_embeddings = embed(train_texts)
    test_embeddings = embed([str(t) for t in test_texts])
    pca = PCA(n_components=min(PCA_COMPONENTS, *train_embeddings.shape)).fit(train_embeddings)
    kept = pca.components_[DROPPED_COMPONENTS:].T

    head = LogisticRegression(max_iter=1000, random_state=SEED)
    head.fit((train_embeddings - pca.mean_) @ kept, labels.numpy())
    p_ai = head.predict_proba((test_embeddings - pca.mean_) @ kept)[:, 1]
    return Prediction(labels=(p_ai >= 0.5).astype(int), p_ai=p_ai)


def run_transformers(split, train_samples=6000, robust_samples=500):
    """Train DistilBERT, RoBERTa, and Robust RoBERTa. Return predictions by name."""
    texts, labels = subsample(split.X_trainval, split.y_trainval, train_samples)
    predictions = {}
    for name, model_name in BASELINES.items():
        print(f"  Fine-tuning {name} on {len(texts)} reviews")
        predictions[name] = finetune_classifier(model_name, texts, labels, split.X_test)

    robust_texts, robust_labels = subsample(texts, labels, robust_samples)
    print(f"  Training Robust RoBERTa on {len(robust_texts)} reviews and their paraphrases")
    predictions["Robust RoBERTa"] = train_robust(robust_texts, robust_labels, split.X_test)
    return predictions
