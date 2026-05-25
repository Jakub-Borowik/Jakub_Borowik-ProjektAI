from __future__ import annotations

import argparse
import bz2
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Iterator
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
	accuracy_score,
	confusion_matrix,
	f1_score,
	precision_recall_curve,
	precision_score,
	recall_score,
	roc_auc_score,
	roc_curve,
)
from sklearn.metrics.pairwise import cosine_similarity

import matplotlib.pyplot as plt
import seaborn as sns


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)



@dataclass(frozen=True)
class ExperimentConfig:
	tag: str
	folder: str
	label_noise: float
	overlap: float
	spread_scale: float
	seed_offset: int


@dataclass
class ModelBundle:
	model: nn.Module
	mean: np.ndarray | None
	std: np.ndarray | None
	feature_type: str
	embedder_name: str | None


@dataclass
class SourceInput:
	kind: str
	payload: str


@dataclass
class FetchResult:
	text: str
	origin: str


@dataclass
class AnalysisResult:
	label: int
	prob_fake: float
	feature_info: str
	feature_type: str


@dataclass
class ArbitrationResult:
	label: int
	prob_fake: float
	rationale: str


@dataclass
class OrchestrationResult:
	fetch: FetchResult
	analysis: AnalysisResult
	verification: "VerificationResult | None"
	arbitration: ArbitrationResult


@dataclass
class EvidenceMatch:
	text: str
	label: int
	source: str
	score: float


@dataclass
class VerificationResult:
	support_true: float
	best_score: float
	best_label: int | None
	evidence: list[EvidenceMatch]


class SourceFetcher:
	def __init__(self, max_chars: int = 12000) -> None:
		self.max_chars = max_chars

	def run(self, source: SourceInput) -> FetchResult:
		kind = source.kind.lower().strip()
		payload = source.payload
		if kind == "text":
			text = payload
			origin = "raw-text"
		elif kind == "url":
			text = extract_text_from_url(payload, max_chars=self.max_chars)
			origin = payload
		elif kind == "file":
			text = extract_text_from_file(Path(payload), max_chars=self.max_chars)
			origin = payload
		else:
			raise ValueError(f"Unsupported input type: {source.kind}")
		return FetchResult(text=text, origin=origin)


class ContentAnalyzer:
	def __init__(self, artifacts_dir: Path, device: torch.device) -> None:
		self.artifacts_dir = artifacts_dir
		self.device = device
		self.model_cache: dict[str, ModelBundle] = {}
		self.embedder_cache: dict[str, Any] = {}

	def run(self, text: str, model_tag: str) -> AnalysisResult:
		bundle = self._get_bundle(model_tag)
		label, prob_fake, feature_info = predict_text(text, bundle, self.device, self.embedder_cache)
		return AnalysisResult(label=label, prob_fake=prob_fake, feature_info=feature_info, feature_type=bundle.feature_type)

	def _get_bundle(self, tag: str) -> ModelBundle:
		if tag in self.model_cache:
			return self.model_cache[tag]
		path = self.artifacts_dir / f"model_{tag}.pt"
		if not path.exists():
			raise FileNotFoundError(f"Model artifacts not found for {tag}. Run training first.")
		bundle = load_model_artifacts(path, self.device)
		self.model_cache[tag] = bundle
		return bundle


class DecisionArbiter:
	def __init__(
		self,
		threshold: float = 0.5,
		verify_min_score: float = 0.15,
		evidence_boost: float = 0.30,
		hard_support_true: float = 0.80,
		hard_support_score: float = 0.25,
		hard_support_false: float = 0.20,
	) -> None:
		self.threshold = threshold
		self.verify_min_score = verify_min_score
		self.evidence_boost = evidence_boost
		self.hard_support_true = hard_support_true
		self.hard_support_score = hard_support_score
		self.hard_support_false = hard_support_false

	def run(self, text: str, analysis: AnalysisResult, verification: VerificationResult | None = None) -> ArbitrationResult:
		signals = compute_text_signals(text)
		prob = analysis.prob_fake
		rationale_parts = [f"model={prob:.4f}"]

		if signals["upper_ratio"] > 0.35:
			prob = min(1.0, prob + 0.07)
			rationale_parts.append("boost=upper")
		if signals["punct_density"] > 0.10:
			prob = min(1.0, prob + 0.05)
			rationale_parts.append("boost=punct")
		if signals["word_count"] < 10:
			prob = 0.5 + (prob - 0.5) * 0.6
			rationale_parts.append("shrink=short")

		if verification is not None and verification.best_score >= self.verify_min_score:
			support_true = verification.support_true
			if support_true >= self.hard_support_true and verification.best_score >= self.hard_support_score:
				prob = 0.0
				rationale_parts.append(f"evidence_hard_true={support_true:.2f}")
			elif support_true <= self.hard_support_false and verification.best_score >= self.hard_support_score:
				prob = 1.0
				rationale_parts.append(f"evidence_hard_false={support_true:.2f}")
			elif support_true >= 0.6:
				prob = max(0.0, prob - self.evidence_boost)
				rationale_parts.append(f"evidence_true={support_true:.2f}")
			elif support_true <= 0.4:
				prob = min(1.0, prob + self.evidence_boost)
				rationale_parts.append(f"evidence_true={support_true:.2f}")

		label = 1 if prob >= self.threshold else 0
		rationale = "; ".join(rationale_parts)
		return ArbitrationResult(label=label, prob_fake=prob, rationale=rationale)


class LocalEvidenceIndex:
	def __init__(
		self,
		texts: list[str],
		labels: list[int],
		sources: list[str],
		vectorizer: TfidfVectorizer,
		matrix: Any,
	) -> None:
		self.texts = texts
		self.labels = labels
		self.sources = sources
		self.vectorizer = vectorizer
		self.matrix = matrix

	@classmethod
	def from_dataset_dir(cls, dataset_dir: Path, max_docs: int | None = None, min_chars: int = 40) -> "LocalEvidenceIndex":
		corpus = load_evidence_corpus(dataset_dir, max_docs=max_docs, min_chars=min_chars)
		if not corpus:
			raise RuntimeError(f"No evidence data found in {dataset_dir}")
		texts = [doc["text"] for doc in corpus]
		labels = [int(doc["label"]) for doc in corpus]
		sources = [str(doc.get("source", "local")) for doc in corpus]
		vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
		matrix = vectorizer.fit_transform(texts)
		return cls(texts=texts, labels=labels, sources=sources, vectorizer=vectorizer, matrix=matrix)

	def search(self, query: str, top_k: int = 3, min_score: float = 0.15) -> list[EvidenceMatch]:
		query_vec = self.vectorizer.transform([query])
		scores = cosine_similarity(query_vec, self.matrix).ravel()
		if scores.size == 0:
			return []
		sorted_idx = np.argsort(scores)[::-1][:top_k]
		matches: list[EvidenceMatch] = []
		for idx in sorted_idx:
			score = float(scores[idx])
			if score < min_score:
				continue
			matches.append(
				EvidenceMatch(
					text=self.texts[idx],
					label=self.labels[idx],
					source=self.sources[idx],
					score=score,
				)
			)
		return matches


class ClaimVerifier:
	def __init__(self, index: LocalEvidenceIndex, top_k: int = 3, min_score: float = 0.15) -> None:
		self.index = index
		self.top_k = top_k
		self.min_score = min_score

	def verify(self, claim: str) -> VerificationResult:
		matches = self.index.search(claim, top_k=self.top_k, min_score=self.min_score)
		if not matches:
			return VerificationResult(support_true=0.5, best_score=0.0, best_label=None, evidence=[])
		weights = np.array([m.score for m in matches], dtype=np.float32)
		labels = np.array([m.label for m in matches], dtype=np.float32)
		weighted_fake = float((weights * labels).sum() / max(weights.sum(), 1e-6))
		support_true = float(1.0 - weighted_fake)
		best = matches[0]
		return VerificationResult(
			support_true=support_true,
			best_score=best.score,
			best_label=best.label,
			evidence=matches,
		)


class AgentOrchestrator:
	def __init__(
		self,
		fetcher: SourceFetcher,
		analyzer: ContentAnalyzer,
		arbiter: DecisionArbiter,
		verifier: ClaimVerifier | None = None,
	) -> None:
		self.fetcher = fetcher
		self.analyzer = analyzer
		self.arbiter = arbiter
		self.verifier = verifier

	def run(self, source: SourceInput, model_tag: str) -> OrchestrationResult:
		fetch_result = self.fetcher.run(source)
		analysis = self.analyzer.run(fetch_result.text, model_tag=model_tag)
		verification = self.verifier.verify(fetch_result.text) if self.verifier is not None else None
		arbitration = self.arbiter.run(fetch_result.text, analysis, verification=verification)
		return OrchestrationResult(fetch=fetch_result, analysis=analysis, verification=verification, arbitration=arbitration)


def generate_synthetic_dataset(
	n_samples: int,
	seed: int,
	label_noise: float,
	overlap: float,
	spread_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
	rng = np.random.default_rng(seed)
	n_per_class = n_samples // 2

	base0 = np.array([340.0, 0.035, 0.055, 0.44])
	base1 = np.array([260.0, 0.055, 0.085, 0.34])
	mid = (base0 + base1) / 2.0
	mean0 = base0 + overlap * (mid - base0)
	mean1 = base1 + overlap * (mid - base1)
	std0 = np.array([80.0, 0.018, 0.03, 0.1]) * spread_scale
	std1 = np.array([75.0, 0.022, 0.035, 0.1]) * spread_scale
	noise = np.array([10.0, 0.01, 0.02, 0.04]) * spread_scale

	def build_class(n: int, label: int) -> np.ndarray:
		if label == 0:
			mean = mean0
			std = std0
		else:
			mean = mean1
			std = std1

		c1 = rng.normal(mean[0], std[0], n)
		c2 = rng.normal(mean[1], std[1], n)
		c3 = rng.normal(mean[2], std[2], n)
		c4 = rng.normal(mean[3], std[3], n)

		c1 += rng.normal(0, noise[0], n)
		c2 += rng.normal(0, noise[1], n)
		c3 += rng.normal(0, noise[2], n)
		c4 += rng.normal(0, noise[3], n)

		c1 = np.clip(c1, 50, 800)
		c2 = np.clip(c2, 0.0, 0.25)
		c3 = np.clip(c3, 0.0, 0.6)
		c4 = np.clip(c4, 0.05, 0.9)

		return np.column_stack([c1, c2, c3, c4])

	x0 = build_class(n_per_class, 0)
	x1 = build_class(n_per_class, 1)
	x = np.vstack([x0, x1])
	y = np.concatenate([np.zeros(n_per_class, dtype=np.float32), np.ones(n_per_class, dtype=np.float32)])

	flip_count = int(n_per_class * label_noise)
	if flip_count > 0:
		idx0 = rng.choice(np.arange(n_per_class), size=flip_count, replace=False)
		idx1 = rng.choice(np.arange(n_per_class) + n_per_class, size=flip_count, replace=False)
		y[idx0] = 1.0
		y[idx1] = 0.0

	idx = rng.permutation(len(y))
	return x[idx], y[idx]


def split_indices(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	rng = np.random.default_rng(seed)
	idx = rng.permutation(n)
	train_end = int(n * 0.7)
	val_end = train_end + int(n * 0.15)
	return idx[:train_end], idx[train_end:val_end], idx[val_end:]


class DeepMLP(nn.Module):
	def __init__(self, in_features: int = 4) -> None:
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(in_features, 64),
			nn.BatchNorm1d(64),
			nn.GELU(),
			nn.Dropout(0.3),
			nn.Linear(64, 32),
			nn.BatchNorm1d(32),
			nn.GELU(),
			nn.Dropout(0.3),
			nn.Linear(32, 16),
			nn.BatchNorm1d(16),
			nn.GELU(),
			nn.Dropout(0.3),
			nn.Linear(16, 1),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


def run_epoch(
	model: nn.Module,
	loader: DataLoader,
	criterion: nn.Module,
	optimizer: AdamW | None = None,
	scaler: torch.cuda.amp.GradScaler | None = None,
) -> tuple[float, float]:
	is_train = optimizer is not None
	if is_train:
		model.train()
	else:
		model.eval()

	total_loss = 0.0
	total_correct = 0
	total = 0

	for xb, yb in loader:
		if is_train:
			optimizer.zero_grad(set_to_none=True)
			with torch.amp.autocast("cuda"):
				logits = model(xb)
				loss = criterion(logits, yb)
			scaler.scale(loss).backward()
			scaler.step(optimizer)
			scaler.update()
		else:
			with torch.no_grad():
				logits = model(xb)
				loss = criterion(logits, yb)

		total_loss += loss.item() * yb.size(0)
		probs = torch.sigmoid(logits)
		total_correct += (probs >= 0.5).eq(yb).sum().item()
		total += yb.numel()

	return total_loss / total, total_correct / total


def collect_predictions(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
	model.eval()
	probs = []
	labels = []
	with torch.no_grad():
		for xb, yb in loader:
			logits = model(xb)
			pred = torch.sigmoid(logits)
			probs.append(pred.detach().float().cpu().numpy().ravel())
			labels.append(yb.detach().float().cpu().numpy().ravel())
	return np.concatenate(labels), np.concatenate(probs)


def plot_learning_curves(train_loss: list[float], val_loss: list[float], train_acc: list[float], val_acc: list[float], out_path: Path) -> None:
	fig, axes = plt.subplots(1, 2, figsize=(12, 4))
	epochs = np.arange(1, len(train_loss) + 1)

	axes[0].plot(epochs, train_loss, label="Train Loss")
	axes[0].plot(epochs, val_loss, label="Validation Loss")
	axes[0].set_xlabel("Epoch")
	axes[0].set_ylabel("Loss")
	axes[0].set_title("Learning Curves: Loss")
	axes[0].legend()

	axes[1].plot(epochs, train_acc, label="Train Accuracy")
	axes[1].plot(epochs, val_acc, label="Validation Accuracy")
	axes[1].set_xlabel("Epoch")
	axes[1].set_ylabel("Accuracy")
	axes[1].set_title("Learning Curves: Accuracy")
	axes[1].legend()

	fig.tight_layout()
	fig.savefig(out_path, dpi=300)
	plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
	total = cm.sum()
	percent = (cm / total) * 100
	labels = np.array(
		[
			[f"TN\n{cm[0,0]}\n{percent[0,0]:.1f}%", f"FP\n{cm[0,1]}\n{percent[0,1]:.1f}%"],
			[f"FN\n{cm[1,0]}\n{percent[1,0]:.1f}%", f"TP\n{cm[1,1]}\n{percent[1,1]:.1f}%"],
		]
	)

	fig, ax = plt.subplots(figsize=(6, 5))
	sns.heatmap(cm, annot=labels, fmt="", cmap="viridis", cbar=False, ax=ax)
	ax.set_xlabel("Predicted")
	ax.set_ylabel("Actual")
	ax.set_xticklabels(["True", "Fake"])
	ax.set_yticklabels(["True", "Fake"], rotation=0)
	ax.set_title("Confusion Matrix")
	fig.tight_layout()
	fig.savefig(out_path, dpi=300)
	plt.close(fig)


def plot_roc_pr(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> None:
	fpr, tpr, _ = roc_curve(y_true, y_prob)
	roc_auc = roc_auc_score(y_true, y_prob)
	precision, recall, _ = precision_recall_curve(y_true, y_prob)

	fig, axes = plt.subplots(1, 2, figsize=(12, 4))

	axes[0].plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
	axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
	axes[0].set_xlabel("False Positive Rate")
	axes[0].set_ylabel("True Positive Rate")
	axes[0].set_title("ROC Curve")
	axes[0].legend(loc="lower right")

	axes[1].plot(recall, precision, label="PR Curve")
	axes[1].set_xlabel("Recall")
	axes[1].set_ylabel("Precision")
	axes[1].set_title("Precision-Recall Curve")
	axes[1].legend(loc="lower left")

	fig.tight_layout()
	fig.savefig(out_path, dpi=300)
	plt.close(fig)


def plot_pca(x: np.ndarray, y: np.ndarray, out_path: Path, seed: int) -> None:
	pca = PCA(n_components=2, random_state=seed)
	comps = pca.fit_transform(x)

	fig, ax = plt.subplots(figsize=(6, 5))
	colors = np.where(y == 0, "#1b9e77", "#d95f02")
	ax.scatter(comps[:, 0], comps[:, 1], c=colors, alpha=0.75, s=35, edgecolor="none")
	ax.set_xlabel("PC1")
	ax.set_ylabel("PC2")
	ax.set_title("PCA Feature Space")
	ax.legend(handles=[
		plt.Line2D([0], [0], marker="o", color="w", label="True", markerfacecolor="#1b9e77", markersize=8),
		plt.Line2D([0], [0], marker="o", color="w", label="Fake", markerfacecolor="#d95f02", markersize=8),
	])

	fig.tight_layout()
	fig.savefig(out_path, dpi=300)
	plt.close(fig)


def compute_features_from_text(text: str) -> np.ndarray:
	tokens = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
	word_count = len(tokens)
	punct_count = text.count("!") + text.count("?")
	letters = [ch for ch in text if ch.isalpha()]
	upper = [ch for ch in letters if ch.isupper()]

	c1 = float(word_count)
	c2 = punct_count / max(word_count, 1)
	c3 = len(upper) / max(len(letters), 1)
	c4 = len({tok.lower() for tok in tokens}) / max(word_count, 1)

	features = np.array([c1, c2, c3, c4], dtype=np.float32)
	features[0] = np.clip(features[0], 1.0, 1000.0)
	features[1:] = np.clip(features[1:], 0.0, 1.0)
	return features


def compute_text_signals(text: str) -> dict[str, float]:
	tokens = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
	word_count = len(tokens)
	punct_density = (text.count("!") + text.count("?")) / max(word_count, 1)
	letters = [ch for ch in text if ch.isalpha()]
	upper = [ch for ch in letters if ch.isupper()]
	upper_ratio = len(upper) / max(len(letters), 1)
	return {
		"word_count": float(word_count),
		"punct_density": float(punct_density),
		"upper_ratio": float(upper_ratio),
	}


def normalize_features(features: np.ndarray, mean: np.ndarray | None, std: np.ndarray | None) -> np.ndarray:
	if mean is None or std is None:
		return features
	std_safe = np.where(std == 0, 1.0, std)
	return (features - mean) / std_safe


def save_model_artifacts(
	path: Path,
	model: nn.Module,
	mean: np.ndarray | None,
	std: np.ndarray | None,
	cfg: ExperimentConfig,
	feature_type: str,
	embedder_name: str | None,
	input_dim: int,
) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(
		{
			"state_dict": model.state_dict(),
			"mean": None if mean is None else mean.astype(np.float32).tolist(),
			"std": None if std is None else std.astype(np.float32).tolist(),
			"feature_type": feature_type,
			"embedder_name": embedder_name,
			"input_dim": input_dim,
			"config": {
				"tag": cfg.tag,
				"folder": cfg.folder,
				"label_noise": cfg.label_noise,
				"overlap": cfg.overlap,
				"spread_scale": cfg.spread_scale,
			},
		},
		path,
	)


def load_model_artifacts(path: Path, device: torch.device) -> ModelBundle:
	try:
		payload = torch.load(path, map_location=device, weights_only=True)
	except Exception:
		payload = torch.load(path, map_location=device, weights_only=False)
	input_dim = int(payload.get("input_dim", 4))
	model = DeepMLP(in_features=input_dim).to(device)
	model.load_state_dict(payload["state_dict"])
	model.eval()
	mean = None if payload.get("mean") is None else np.array(payload["mean"], dtype=np.float32)
	std = None if payload.get("std") is None else np.array(payload["std"], dtype=np.float32)
	feature_type = payload.get("feature_type", "linguistic")
	embedder_name = payload.get("embedder_name")
	return ModelBundle(
		model=model,
		mean=mean,
		std=std,
		feature_type=feature_type,
		embedder_name=embedder_name,
	)


def get_embedder(name: str, device: torch.device) -> Any:
	from sentence_transformers import SentenceTransformer

	return SentenceTransformer(name, device=str(device))


def predict_text(
	text: str,
	bundle: ModelBundle,
	device: torch.device,
	embedder_cache: dict[str, Any] | None = None,
) -> tuple[int, float, str]:
	if bundle.feature_type == "embedding":
		embedder_name = bundle.embedder_name or "sentence-transformers/all-MiniLM-L6-v2"
		embedder = embedder_cache.get(embedder_name) if embedder_cache is not None else None
		if embedder is None:
			embedder = get_embedder(embedder_name, device)
			if embedder_cache is not None:
				embedder_cache[embedder_name] = embedder
		emb = embedder.encode([text], batch_size=32, convert_to_numpy=True, normalize_embeddings=False)
		features = emb[0].astype(np.float32)
		features_norm = normalize_features(features, bundle.mean, bundle.std)
		feature_info = f"EmbDim={features.shape[0]}  Norm={np.linalg.norm(features):.4f}"
	else:
		features = compute_features_from_text(text)
		features_norm = normalize_features(features, bundle.mean, bundle.std)
		feature_info = f"C1={features[0]:.0f}  C2={features[1]:.4f}  C3={features[2]:.4f}  C4={features[3]:.4f}"

	x = torch.tensor(features_norm.reshape(1, -1), dtype=torch.float32, device=device)
	with torch.no_grad():
		logits = bundle.model(x)
		prob_fake = torch.sigmoid(logits).item()
	label = 1 if prob_fake >= 0.5 else 0
	return label, prob_fake, feature_info


def extract_text_from_url(url: str, max_chars: int = 12000) -> str:
	try:
		import requests
		from bs4 import BeautifulSoup
	except ImportError as exc:
		raise RuntimeError("Missing dependencies: requests, beautifulsoup4") from exc

	clean_url = url.strip()
	if not clean_url.startswith(("http://", "https://")):
		clean_url = "https://" + clean_url

	session = requests.Session()
	headers = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.9"}

	resp = session.get(clean_url, headers=headers, timeout=15)
	if resp.status_code in {401, 403, 406, 429}:
		proxy_url = f"https://r.jina.ai/{clean_url}"
		resp = session.get(proxy_url, headers=headers, timeout=20)
	resp.raise_for_status()

	soup = BeautifulSoup(resp.text, "html.parser")
	for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
		tag.decompose()

	article = soup.find("article")
	text = article.get_text(" ") if article else soup.get_text(" ")
	text = re.sub(r"\s+", " ", text).strip()
	return text[:max_chars]


def extract_text_from_file(path: Path, max_chars: int = 12000) -> str:
	if not path.exists():
		raise FileNotFoundError(f"File not found: {path}")
	text = path.read_text(encoding="utf-8", errors="ignore")
	text = re.sub(r"\s+", " ", text).strip()
	return text[:max_chars]


DEFAULT_LABEL_MAP: dict[str, int] = {
	"true": 0,
	"mostly-true": 0,
	"half-true": 1,
	"barely-true": 1,
	"false": 1,
	"pants-fire": 1,
	"0": 0,
	"1": 1,
}

DEFAULT_LIAR_LABEL_MAP: dict[str, int] = {
	"true": 0,
	"mostly-true": 0,
	"half-true": 1,
	"barely-true": 1,
	"false": 1,
	"pants-fire": 1,
	"pants on fire": 1,
	"5": 0,
	"4": 0,
	"3": 1,
	"2": 1,
	"1": 1,
	"0": 1,
}

LIAR_COLUMNS = [
	"id",
	"label",
	"statement",
	"subject",
	"speaker",
	"speaker_job_title",
	"state_info",
	"party_affiliation",
	"barely_true_counts",
	"false_counts",
	"half_true_counts",
	"mostly_true_counts",
	"pants_on_fire_counts",
	"context",
]


def load_label_map(path: Path | None) -> dict[str, int]:
	if path is None:
		return DEFAULT_LABEL_MAP.copy()
	data = json.loads(path.read_text(encoding="utf-8"))
	return {str(k).strip().lower(): int(v) for k, v in data.items()}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
	records: list[dict[str, Any]] = []
	with path.open("r", encoding="utf-8") as handle:
		for line in handle:
			line = line.strip()
			if not line:
				continue
			records.append(json.loads(line))
	return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		for record in records:
			handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_evidence_corpus(dataset_dir: Path, max_docs: int | None = None, min_chars: int = 40) -> list[dict[str, Any]]:
	corpus: list[dict[str, Any]] = []
	paths = sorted(dataset_dir.glob("*.jsonl"))
	if not paths:
		paths = [dataset_dir / f"{split}.jsonl" for split in ("train", "val", "test")]

	for path in paths:
		if not path.exists():
			continue
		for record in read_jsonl(path):
			text = str(record.get("text", "")).strip()
			if len(text) < min_chars:
				continue
			label_raw = record.get("label")
			if label_raw is None:
				continue
			corpus.append(
				{
					"text": text,
					"label": int(label_raw),
					"source": str(record.get("source", path.stem)),
				}
			)
			if max_docs is not None and len(corpus) >= max_docs:
				return corpus
	return corpus


def load_records_from_path(path: Path) -> list[dict[str, Any]]:
	suffix = path.suffix.lower()
	if suffix == ".jsonl":
		return read_jsonl(path)
	if suffix == ".json":
		data = json.loads(path.read_text(encoding="utf-8"))
		if isinstance(data, list):
			return [dict(item) for item in data]
		if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
			return [dict(item) for item in data["data"]]
		return []
	if suffix in {".csv", ".tsv"}:
		delimiter = "\t" if suffix == ".tsv" else ","
		with path.open("r", encoding="utf-8", newline="") as handle:
			reader = csv.DictReader(handle, delimiter=delimiter)
			return [dict(row) for row in reader]
	return []


def load_liar_tsv(path: Path) -> list[dict[str, Any]]:
	records: list[dict[str, Any]] = []
	with path.open("r", encoding="utf-8") as handle:
		reader = csv.reader(handle, delimiter="\t")
		for row in reader:
			if not row:
				continue
			if len(row) < len(LIAR_COLUMNS):
				continue
			if row[1].strip().lower() == "label":
				continue
			record = {LIAR_COLUMNS[i]: row[i].strip() for i in range(len(LIAR_COLUMNS))}
			records.append(record)
	return records


def parse_label(raw_label: Any, label_map: dict[str, int]) -> int | None:
	if raw_label is None:
		return None
	if isinstance(raw_label, (int, float)) and int(raw_label) in (0, 1):
		return int(raw_label)
	key = str(raw_label).strip().lower()
	return label_map.get(key)


def load_labeled_samples(
	paths: list[Path],
	text_field: str,
	label_field: str,
	label_map: dict[str, int],
	min_chars: int,
) -> list[tuple[str, int]]:
	samples: list[tuple[str, int]] = []
	for path in paths:
		for record in load_records_from_path(path):
			text = str(record.get(text_field, "")).strip()
			if len(text) < min_chars:
				continue
			label = parse_label(record.get(label_field), label_map)
			if label is None:
				continue
			samples.append((text, label))
	return samples


def load_liar_samples(
	path: Path,
	label_map: dict[str, int],
	min_chars: int,
	text_field: str,
	label_field: str,
) -> list[tuple[str, int]]:
	samples: list[tuple[str, int]] = []
	if path.suffix.lower() == ".tsv":
		records = load_liar_tsv(path)
		text_key = "statement"
		label_key = "label"
	else:
		records = load_records_from_path(path)
		text_key = text_field
		label_key = label_field

	for record in records:
		text = str(record.get(text_key, "")).strip()
		if len(text) < min_chars:
			continue
		label = parse_label(record.get(label_key), label_map)
		if label is None:
			continue
		samples.append((text, label))
	return samples


def build_liar_dataset(
	train_path: Path,
	val_path: Path,
	test_path: Path,
	label_map: dict[str, int],
	min_chars: int,
	text_field: str,
	label_field: str,
	out_dir: Path,
) -> None:
	train_samples = load_liar_samples(train_path, label_map, min_chars, text_field, label_field)
	val_samples = load_liar_samples(val_path, label_map, min_chars, text_field, label_field)
	test_samples = load_liar_samples(test_path, label_map, min_chars, text_field, label_field)
	all_labels = [label for _, label in train_samples + val_samples + test_samples]
	if not all_labels:
		raise RuntimeError("No LIAR samples collected. Check input paths and filters.")
	if 0 not in all_labels or 1 not in all_labels:
		raise RuntimeError("LIAR dataset must contain both classes after mapping.")

	def to_records(samples: list[tuple[str, int]], split: str) -> list[dict[str, Any]]:
		return [{"text": text, "label": int(label), "source": f"liar-{split}"} for text, label in samples]

	write_jsonl(out_dir / "train.jsonl", to_records(train_samples, "train"))
	write_jsonl(out_dir / "val.jsonl", to_records(val_samples, "val"))
	write_jsonl(out_dir / "test.jsonl", to_records(test_samples, "test"))


def clean_wikipedia_text(text: str) -> str:
	text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL | re.IGNORECASE)
	text = re.sub(r"<[^>]+>", " ", text)
	text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.DOTALL)
	text = re.sub(r"\[\[([^\]|]*\|)?([^\]]+)\]\]", r"\2", text)
	text = re.sub(r"\[http[^\s]*\s([^\]]+)\]", r"\1", text)
	text = re.sub(r"''+", "", text)
	text = re.sub(r"={2,}.*?={2,}", " ", text)
	text = re.sub(r"\s+", " ", text)
	return text.strip()


def open_wikipedia_dump(path: Path):
	if path.suffix.lower() == ".bz2":
		return bz2.open(path, "rt", encoding="utf-8", errors="ignore")
	if path.suffix.lower() == ".gz":
		return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
	return path.open("r", encoding="utf-8", errors="ignore")


def iter_wikipedia_pages(dump_path: Path) -> Iterator[tuple[str, str]]:
	with open_wikipedia_dump(dump_path) as handle:
		context = ET.iterparse(handle, events=("end",))
		for _, elem in context:
			if not elem.tag.endswith("page"):
				continue
			text_node = elem.find(".//{*}text")
			title_node = elem.find("./{*}title")
			ns_node = elem.find("./{*}ns")
			if ns_node is None or ns_node.text != "0":
				elem.clear()
				continue
			text = text_node.text if text_node is not None and text_node.text else ""
			title = title_node.text if title_node is not None and title_node.text else ""
			if text.lstrip().upper().startswith("#REDIRECT"):
				elem.clear()
				continue
			yield title, text
			elem.clear()


def build_wikipedia_corpus_from_dump(
	dump_path: Path,
	out_dir: Path,
	seed: int,
	split: tuple[float, float, float],
	min_chars: int,
	max_docs: int | None = None,
	prefix: str = "wiki",
) -> None:
	rng = np.random.default_rng(seed)
	out_dir.mkdir(parents=True, exist_ok=True)
	train_path = out_dir / f"{prefix}_train.jsonl"
	val_path = out_dir / f"{prefix}_val.jsonl"
	test_path = out_dir / f"{prefix}_test.jsonl"

	train_handle = train_path.open("w", encoding="utf-8")
	val_handle = val_path.open("w", encoding="utf-8")
	test_handle = test_path.open("w", encoding="utf-8")
	counts = {"train": 0, "val": 0, "test": 0}
	limit = max_docs if max_docs and max_docs > 0 else None
	try:
		for title, raw_text in iter_wikipedia_pages(dump_path):
			clean = clean_wikipedia_text(raw_text)
			if len(clean) < min_chars:
				continue
			record = {"text": clean, "label": 0, "source": f"wikipedia:{title}"}
			r = rng.random()
			if r < split[0]:
				train_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
				counts["train"] += 1
			elif r < split[0] + split[1]:
				val_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
				counts["val"] += 1
			else:
				test_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
				counts["test"] += 1
			if limit is not None and sum(counts.values()) >= limit:
				break
	finally:
		train_handle.close()
		val_handle.close()
		test_handle.close()


def fetch_wikipedia_texts(
	languages: list[str],
	per_language: int,
	min_chars: int,
	sleep_sec: float,
) -> list[str]:
	try:
		import requests
	except ImportError as exc:
		raise RuntimeError("Missing dependency: requests") from exc

	texts: list[str] = []
	counts = {lang: 0 for lang in languages}
	for lang in languages:
		session = requests.Session()
		session.headers.update({"User-Agent": "FakeNewsClassifier/1.0 (ETL; +https://example.com)"})
		while counts[lang] < per_language:
			random_resp = session.get(
				f"https://{lang}.wikipedia.org/w/api.php",
				params={"action": "query", "format": "json", "list": "random", "rnlimit": 1, "rnnamespace": 0},
				timeout=15,
			)
			try:
				random_resp.raise_for_status()
			except requests.exceptions.HTTPError as exc:
				if random_resp.status_code == 429:
					time.sleep(max(sleep_sec, 1.0))
					continue
				raise exc
			page = random_resp.json()["query"]["random"][0]
			pageid = page["id"]

			page_resp = session.get(
				f"https://{lang}.wikipedia.org/w/api.php",
				params={
					"action": "query",
					"format": "json",
					"prop": "extracts",
					"explaintext": 1,
					"pageids": pageid,
				},
				timeout=15,
			)
			try:
				page_resp.raise_for_status()
			except requests.exceptions.HTTPError as exc:
				if page_resp.status_code == 429:
					time.sleep(max(sleep_sec, 1.0))
					continue
				raise exc
			extract = page_resp.json()["query"]["pages"][str(pageid)].get("extract", "")
			clean = re.sub(r"\s+", " ", extract).strip()
			if len(clean) < min_chars:
				continue
			texts.append(clean)
			counts[lang] += 1
			if sleep_sec > 0:
				time.sleep(sleep_sec)
	return texts


def split_records(records: list[dict[str, Any]], seed: int, split: tuple[float, float, float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
	rng = np.random.default_rng(seed)
	idx = rng.permutation(len(records))
	train_end = int(len(records) * split[0])
	val_end = train_end + int(len(records) * split[1])
	train = [records[i] for i in idx[:train_end]]
	val = [records[i] for i in idx[train_end:val_end]]
	test = [records[i] for i in idx[val_end:]]
	return train, val, test


def build_dataset(
	true_texts: list[str],
	labeled_samples: list[tuple[str, int]],
	out_dir: Path,
	seed: int,
	split: tuple[float, float, float],
) -> None:
	records: list[dict[str, Any]] = []
	for text in true_texts:
		records.append({"text": text, "label": 0, "source": "wikipedia"})
	for text, label in labeled_samples:
		records.append({"text": text, "label": int(label), "source": "labeled"})
	labels = [rec["label"] for rec in records]
	if not labels:
		raise RuntimeError("No samples collected. Provide Wikipedia pages and labeled inputs.")
	if 0 not in labels or 1 not in labels:
		raise RuntimeError("Dataset must contain both classes. Provide labeled FAKE samples via --input and label mapping.")
	train, val, test = split_records(records, seed, split)
	write_jsonl(out_dir / "train.jsonl", train)
	write_jsonl(out_dir / "val.jsonl", val)
	write_jsonl(out_dir / "test.jsonl", test)


def load_dataset_split(path: Path) -> tuple[list[str], np.ndarray]:
	records = read_jsonl(path)
	texts = [str(rec["text"]) for rec in records]
	labels = np.array([int(rec["label"]) for rec in records], dtype=np.float32)
	return texts, labels


def train_variants(
	configs: list[ExperimentConfig],
	device: torch.device,
	seed: int,
	n_samples: int,
	epochs: int,
	fig_root: Path,
	artifacts_dir: Path,
	metrics_path: Path,
) -> None:
	metrics_lines: list[str] = []

	for cfg in configs:
		x, y = generate_synthetic_dataset(
			n_samples,
			seed + cfg.seed_offset,
			label_noise=cfg.label_noise,
			overlap=cfg.overlap,
			spread_scale=cfg.spread_scale,
		)
		train_idx, val_idx, test_idx = split_indices(len(y), seed + cfg.seed_offset)

		x_train, y_train = x[train_idx], y[train_idx]
		x_val, y_val = x[val_idx], y[val_idx]
		x_test, y_test = x[test_idx], y[test_idx]

		mean = x_train.mean(axis=0)
		std = x_train.std(axis=0)
		std[std == 0] = 1.0
		x_train = (x_train - mean) / std
		x_val = (x_val - mean) / std
		x_test = (x_test - mean) / std
		x_all_scaled = (x - mean) / std

		x_train_t = torch.tensor(x_train, dtype=torch.float32, device=device)
		y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32, device=device)
		x_val_t = torch.tensor(x_val, dtype=torch.float32, device=device)
		y_val_t = torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32, device=device)
		x_test_t = torch.tensor(x_test, dtype=torch.float32, device=device)
		y_test_t = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32, device=device)

		train_loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=64, shuffle=True, num_workers=0)
		val_loader = DataLoader(TensorDataset(x_val_t, y_val_t), batch_size=128, shuffle=False, num_workers=0)
		test_loader = DataLoader(TensorDataset(x_test_t, y_test_t), batch_size=128, shuffle=False, num_workers=0)

		model = DeepMLP(in_features=4).to(device)
		criterion = nn.BCEWithLogitsLoss()
		optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
		scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
		scaler = torch.amp.GradScaler("cuda")

		train_loss_hist: list[float] = []
		val_loss_hist: list[float] = []
		train_acc_hist: list[float] = []
		val_acc_hist: list[float] = []

		for _ in range(epochs):
			train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, scaler)
			val_loss, val_acc = run_epoch(model, val_loader, criterion)

			train_loss_hist.append(train_loss)
			val_loss_hist.append(val_loss)
			train_acc_hist.append(train_acc)
			val_acc_hist.append(val_acc)

			scheduler.step()

		y_true, y_prob = collect_predictions(model, test_loader)
		y_pred = (y_prob >= 0.5).astype(np.int32)

		accuracy = accuracy_score(y_true, y_pred)
		precision = precision_score(y_true, y_pred)
		recall = recall_score(y_true, y_pred)
		f1 = f1_score(y_true, y_pred)
		roc_auc = roc_auc_score(y_true, y_prob)

		cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

		fig_dir = fig_root / cfg.folder
		fig_dir.mkdir(parents=True, exist_ok=True)
		plot_learning_curves(train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist, fig_dir / "1_learning_curves.png")
		plot_confusion_matrix(cm, fig_dir / "2_confusion_matrix.png")
		plot_roc_pr(y_true, y_prob, fig_dir / "3_roc_pr_curves.png")
		plot_pca(x_all_scaled, y, fig_dir / "4_feature_space_pca.png", seed + cfg.seed_offset)

		artifact_path = artifacts_dir / f"model_{cfg.tag}.pt"
		save_model_artifacts(artifact_path, model, mean, std, cfg, feature_type="linguistic", embedder_name=None, input_dim=4)

		metrics_lines.append(f"[{cfg.tag}]")
		metrics_lines.append(f"Folder: {cfg.folder}")
		metrics_lines.append(f"LabelNoise: {cfg.label_noise:.2f}")
		metrics_lines.append(f"Overlap: {cfg.overlap:.2f}")
		metrics_lines.append(f"SpreadScale: {cfg.spread_scale:.2f}")
		metrics_lines.append(f"Accuracy: {accuracy:.4f}")
		metrics_lines.append(f"Precision: {precision:.4f}")
		metrics_lines.append(f"Recall: {recall:.4f}")
		metrics_lines.append(f"F1-Score: {f1:.4f}")
		metrics_lines.append(f"ROC-AUC: {roc_auc:.4f}")
		metrics_lines.append("")

	metrics_path.write_text("\n".join(metrics_lines).strip() + "\n", encoding="utf-8")


def train_embedding_model(
	dataset_dir: Path,
	device: torch.device,
	seed: int,
	embedder_name: str,
	epochs: int,
	batch_size: int,
	fig_dir: Path,
	artifacts_dir: Path,
	metrics_path: Path,
	tag: str,
) -> None:
	try:
		from sentence_transformers import SentenceTransformer
	except ImportError as exc:
		raise RuntimeError("Missing dependency: sentence-transformers") from exc

	train_texts, train_labels = load_dataset_split(dataset_dir / "train.jsonl")
	val_texts, val_labels = load_dataset_split(dataset_dir / "val.jsonl")
	test_texts, test_labels = load_dataset_split(dataset_dir / "test.jsonl")

	embedder = SentenceTransformer(embedder_name, device=str(device))
	train_emb = embedder.encode(train_texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=True)
	val_emb = embedder.encode(val_texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=True)
	test_emb = embedder.encode(test_texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=True)

	mean = train_emb.mean(axis=0)
	std = train_emb.std(axis=0)
	train_emb = normalize_features(train_emb, mean, std)
	val_emb = normalize_features(val_emb, mean, std)
	test_emb = normalize_features(test_emb, mean, std)

	train_x = torch.tensor(train_emb, dtype=torch.float32, device=device)
	train_y = torch.tensor(train_labels.reshape(-1, 1), dtype=torch.float32, device=device)
	val_x = torch.tensor(val_emb, dtype=torch.float32, device=device)
	val_y = torch.tensor(val_labels.reshape(-1, 1), dtype=torch.float32, device=device)
	test_x = torch.tensor(test_emb, dtype=torch.float32, device=device)
	test_y = torch.tensor(test_labels.reshape(-1, 1), dtype=torch.float32, device=device)

	train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True, num_workers=0)
	val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size * 2, shuffle=False, num_workers=0)
	test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size * 2, shuffle=False, num_workers=0)

	model = DeepMLP(in_features=train_emb.shape[1]).to(device)
	criterion = nn.BCEWithLogitsLoss()
	optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
	scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
	scaler = torch.amp.GradScaler("cuda")

	train_loss_hist: list[float] = []
	val_loss_hist: list[float] = []
	train_acc_hist: list[float] = []
	val_acc_hist: list[float] = []

	for _ in range(epochs):
		train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, scaler)
		val_loss, val_acc = run_epoch(model, val_loader, criterion)

		train_loss_hist.append(train_loss)
		val_loss_hist.append(val_loss)
		train_acc_hist.append(train_acc)
		val_acc_hist.append(val_acc)

		scheduler.step()

	y_true, y_prob = collect_predictions(model, test_loader)
	y_pred = (y_prob >= 0.5).astype(np.int32)

	accuracy = accuracy_score(y_true, y_pred)
	precision = precision_score(y_true, y_pred)
	recall = recall_score(y_true, y_pred)
	f1 = f1_score(y_true, y_pred)
	roc_auc = roc_auc_score(y_true, y_prob)

	cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

	fig_dir.mkdir(parents=True, exist_ok=True)
	plot_learning_curves(train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist, fig_dir / "1_learning_curves.png")
	plot_confusion_matrix(cm, fig_dir / "2_confusion_matrix.png")
	plot_roc_pr(y_true, y_prob, fig_dir / "3_roc_pr_curves.png")
	plot_pca(test_emb, test_labels, fig_dir / "4_feature_space_pca.png", seed)

	artifact_path = artifacts_dir / f"model_{tag}.pt"
	cfg = ExperimentConfig(tag=tag, folder=str(fig_dir.name), label_noise=0.0, overlap=0.0, spread_scale=1.0, seed_offset=0)
	save_model_artifacts(
		artifact_path,
		model,
		mean,
		std,
		cfg,
		feature_type="embedding",
		embedder_name=embedder_name,
		input_dim=int(train_emb.shape[1]),
	)

	metrics_lines = [
		f"[{tag}]",
		f"Embedder: {embedder_name}",
		f"Accuracy: {accuracy:.4f}",
		f"Precision: {precision:.4f}",
		f"Recall: {recall:.4f}",
		f"F1-Score: {f1:.4f}",
		f"ROC-AUC: {roc_auc:.4f}",
	]
	metrics_path.write_text("\n".join(metrics_lines) + "\n", encoding="utf-8")


def discover_model_tags(artifacts_dir: Path) -> list[str]:
	tags = []
	for path in artifacts_dir.glob("model_*.pt"):
		tags.append(path.stem.replace("model_", ""))
	return sorted(set(tags))


def launch_gui(
	artifacts_dir: Path,
	device: torch.device,
	variant_tags: list[str],
	evidence_dir: Path,
	evidence_max_docs: int,
) -> None:
	import tkinter as tk
	from tkinter import filedialog, messagebox, scrolledtext, ttk

	model_cache: dict[str, ModelBundle] = {}
	embedder_cache: dict[str, Any] = {}
	verifier: ClaimVerifier | None = None
	verifier_failed = False
	arbiter = DecisionArbiter()

	def get_verifier() -> ClaimVerifier | None:
		nonlocal verifier, verifier_failed
		if verifier_failed:
			return None
		if verifier is not None:
			return verifier
		try:
			index = LocalEvidenceIndex.from_dataset_dir(evidence_dir, max_docs=evidence_max_docs)
		except Exception:
			verifier_failed = True
			return None
		verifier = ClaimVerifier(index)
		return verifier

	def get_bundle(tag: str) -> ModelBundle | None:
		if tag in model_cache:
			return model_cache[tag]
		path = artifacts_dir / f"model_{tag}.pt"
		if not path.exists():
			messagebox.showerror("Missing model", f"Model artifacts not found for {tag}. Run training first.")
			return None
		bundle = load_model_artifacts(path, device)
		model_cache[tag] = bundle
		return bundle

	def render_prediction(text: str) -> None:
		if not text.strip():
			messagebox.showerror("Input error", "Provide non-empty text.")
			return
		bundle = get_bundle(variant_var.get())
		if bundle is None:
			return
		try:
			label, prob_fake, feature_info = predict_text(text, bundle, device, embedder_cache)
		except Exception as exc:
			messagebox.showerror("Prediction error", str(exc))
			return
		analysis = AnalysisResult(label=label, prob_fake=prob_fake, feature_info=feature_info, feature_type=bundle.feature_type)
		verification = None
		verifier_local = get_verifier()
		if verifier_local is not None:
			verification = verifier_local.verify(text)
		arbitration = arbiter.run(text, analysis, verification=verification)
		label_str = "FAKE NEWS" if arbitration.label == 1 else "TRUE"
		result_var.set(f"Prediction: {label_str}")
		rationale_var.set(f"Rationale: {arbitration.rationale}")
		features_var.set(feature_info)
		if verification is not None:
			verification_var.set(f"Evidence: support_true={verification.support_true:.2f} score={verification.best_score:.3f}")
		else:
			verification_var.set("Evidence: not available (missing local corpus)")

	def on_classify_text() -> None:
		selection = text_input.tag_ranges("sel")
		if selection:
			text = text_input.get("sel.first", "sel.last").strip()
		else:
			text = text_input.get("1.0", "end-1c").strip()
		render_prediction(text)

	def on_classify_url() -> None:
		url = url_entry.get().strip()
		if not url:
			messagebox.showerror("Input error", "Provide a URL.")
			return
		try:
			text = extract_text_from_url(url)
		except Exception as exc:
			messagebox.showerror("URL error", str(exc))
			return
		render_prediction(text)


	root = tk.Tk()
	root.title("Fake News Classifier")
	root.geometry("980x720")

	variant_frame = ttk.Frame(root)
	variant_frame.pack(fill="x", padx=12, pady=10)

	variant_var = tk.StringVar(value=variant_tags[0])
	variant_label = ttk.Label(variant_frame, text="Variant")
	variant_label.pack(side="left")
	variant_combo = ttk.Combobox(variant_frame, textvariable=variant_var, values=variant_tags, state="readonly", width=20)
	variant_combo.pack(side="left", padx=8)

	result_var = tk.StringVar(value="Prediction: -")
	result_label = ttk.Label(variant_frame, textvariable=result_var, font=("Segoe UI", 11, "bold"))
	result_label.pack(side="right")

	rationale_var = tk.StringVar(value="Rationale: -")
	rationale_label = ttk.Label(root, textvariable=rationale_var)
	rationale_label.pack(fill="x", padx=12)

	features_var = tk.StringVar(value="C1=-  C2=-  C3=-  C4=-")
	features_label = ttk.Label(root, textvariable=features_var)
	features_label.pack(fill="x", padx=12)

	verification_var = tk.StringVar(value="Evidence: -")
	verification_label = ttk.Label(root, textvariable=verification_var)
	verification_label.pack(fill="x", padx=12)

	notebook = ttk.Notebook(root)
	notebook.pack(fill="both", expand=True, padx=12, pady=12)

	text_tab = ttk.Frame(notebook)
	url_tab = ttk.Frame(notebook)

	notebook.add(text_tab, text="Text")
	notebook.add(url_tab, text="URL")

	text_input = scrolledtext.ScrolledText(text_tab, wrap="word", height=20)
	text_input.pack(fill="both", expand=True, padx=10, pady=10)
	text_btn = ttk.Button(text_tab, text="Classify text", command=on_classify_text)
	text_btn.pack(pady=8)

	url_entry = ttk.Entry(url_tab)
	url_entry.pack(fill="x", padx=10, pady=8)
	url_btn = ttk.Button(url_tab, text="Fetch and classify", command=on_classify_url)
	url_btn.pack(pady=6)
	url_hint = ttk.Label(url_tab, text="Wklej adres URL i uruchom klasyfikacje.")
	url_hint.pack(padx=10, pady=10)

	root.mainloop()


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Fake news classifier pipeline")
	parser.add_argument("--mode", choices=["train", "etl", "etl_liar", "train_liar", "train_embed", "wiki_corpus", "gui", "agent"], default="gui")
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--samples", type=int, default=1200)
	parser.add_argument("--dataset-dir", default="data/processed")
	parser.add_argument("--wiki-lang", default="pl,en")
	parser.add_argument("--wiki-pages", type=int, default=1000)
	parser.add_argument("--wiki-min-chars", type=int, default=500)
	parser.add_argument("--wiki-sleep", type=float, default=0.1)
	parser.add_argument("--wiki-dump", default=None)
	parser.add_argument("--wiki-out", default="data/evidence")
	parser.add_argument("--wiki-max-docs", type=int, default=50000)
	parser.add_argument("--wiki-prefix", default="wiki")
	parser.add_argument("--input", action="append", default=[])
	parser.add_argument("--text-field", default="text")
	parser.add_argument("--label-field", default="label")
	parser.add_argument("--label-map", default=None)
	parser.add_argument("--min-chars", type=int, default=200)
	parser.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--embed-tag", default="embed")
	parser.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15])
	parser.add_argument("--liar-dir", default="data/liar")
	parser.add_argument("--liar-train", default="train.tsv")
	parser.add_argument("--liar-valid", default="valid.tsv")
	parser.add_argument("--liar-test", default="test.tsv")
	parser.add_argument("--agent-type", choices=["text", "url", "file"], default="text")
	parser.add_argument("--agent-input", default=None)
	parser.add_argument("--agent-tag", default="v1")
	parser.add_argument("--agent-threshold", type=float, default=0.5)
	parser.add_argument("--agent-verify", action="store_true")
	parser.add_argument("--evidence-dir", default="data/evidence")
	parser.add_argument("--evidence-topk", type=int, default=3)
	parser.add_argument("--evidence-min-score", type=float, default=0.15)
	parser.add_argument("--evidence-max-docs", type=int, default=8000)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	seed = 42
	set_seed(seed)

	if not torch.cuda.is_available():
		raise RuntimeError("CUDA is required for this project.")

	device = torch.device("cuda")
	torch.backends.cudnn.benchmark = True
	torch.backends.cuda.matmul.allow_tf32 = True
	torch.backends.cudnn.allow_tf32 = True
	torch.set_float32_matmul_precision("high")

	configs = [
		ExperimentConfig(tag="v1", folder="v1_n02_o20_s10", label_noise=0.02, overlap=0.20, spread_scale=1.0, seed_offset=0),
		ExperimentConfig(tag="v2", folder="v2_n04_o40_s10", label_noise=0.04, overlap=0.40, spread_scale=1.0, seed_offset=11),
		ExperimentConfig(tag="v3", folder="v3_n06_o55_s12", label_noise=0.06, overlap=0.55, spread_scale=1.2, seed_offset=23),
	]

	root_dir = Path(__file__).resolve().parents[1]
	doc_dir = root_dir / "Dokumentacja"
	fig_root = doc_dir / "figures"
	metrics_path = doc_dir / "metryki_systemu.txt"
	artifacts_dir = root_dir / "Kod_Zrodlowy" / "artifacts"
	dataset_dir = Path(args.dataset_dir)
	if not dataset_dir.is_absolute():
		dataset_dir = root_dir / dataset_dir
	label_map_path = None
	if args.label_map:
		label_map_path = Path(args.label_map)
		if not label_map_path.is_absolute():
			label_map_path = root_dir / label_map_path

	def resolve_path(base: Path, value: str) -> Path:
		path = Path(value)
		return path if path.is_absolute() else base / path

	if args.mode == "train":
		fig_root.mkdir(parents=True, exist_ok=True)
		artifacts_dir.mkdir(parents=True, exist_ok=True)
		sns.set_theme(style="whitegrid", palette="viridis")
		train_variants(
			configs=configs,
			device=device,
			seed=seed,
			n_samples=args.samples,
			epochs=args.epochs,
			fig_root=fig_root,
			artifacts_dir=artifacts_dir,
			metrics_path=metrics_path,
		)
		return

	if args.mode == "wiki_corpus":
		if not args.wiki_dump:
			raise RuntimeError("Provide --wiki-dump pointing to a local Wikipedia dump file.")
		wiki_dump = resolve_path(root_dir, args.wiki_dump)
		wiki_out = resolve_path(root_dir, args.wiki_out)
		build_wikipedia_corpus_from_dump(
			dump_path=wiki_dump,
			out_dir=wiki_out,
			seed=seed,
			split=(args.split[0], args.split[1], args.split[2]),
			min_chars=args.wiki_min_chars,
			max_docs=args.wiki_max_docs,
			prefix=args.wiki_prefix,
		)
		return

	if args.mode == "etl":
		languages = [lang.strip() for lang in args.wiki_lang.split(",") if lang.strip()]
		label_map = load_label_map(label_map_path)
		labeled_paths = [Path(p) for p in args.input]
		labeled_paths = [p if p.is_absolute() else root_dir / p for p in labeled_paths]
		wiki_texts = fetch_wikipedia_texts(languages, args.wiki_pages, args.wiki_min_chars, args.wiki_sleep)
		labeled_samples = load_labeled_samples(
			labeled_paths,
			text_field=args.text_field,
			label_field=args.label_field,
			label_map=label_map,
			min_chars=args.min_chars,
		)
		build_dataset(
			true_texts=wiki_texts,
			labeled_samples=labeled_samples,
			out_dir=dataset_dir,
			seed=seed,
			split=(args.split[0], args.split[1], args.split[2]),
		)
		return

	if args.mode in {"etl_liar", "train_liar"}:
		liar_dir = resolve_path(root_dir, args.liar_dir)
		train_path = resolve_path(liar_dir, args.liar_train)
		val_path = resolve_path(liar_dir, args.liar_valid)
		test_path = resolve_path(liar_dir, args.liar_test)
		label_map = load_label_map(label_map_path) if label_map_path else DEFAULT_LIAR_LABEL_MAP.copy()
		build_liar_dataset(
			train_path=train_path,
			val_path=val_path,
			test_path=test_path,
			label_map=label_map,
			min_chars=args.min_chars,
			text_field=args.text_field,
			label_field=args.label_field,
			out_dir=dataset_dir,
		)
		if args.mode == "etl_liar":
			return

	if args.mode == "train_embed":
		fig_dir = fig_root / f"embed_{args.embed_tag}"
		metrics_embed = doc_dir / f"metryki_embedding_{args.embed_tag}.txt"
		fig_dir.mkdir(parents=True, exist_ok=True)
		artifacts_dir.mkdir(parents=True, exist_ok=True)
		sns.set_theme(style="whitegrid", palette="viridis")
		train_embedding_model(
			dataset_dir=dataset_dir,
			device=device,
			seed=seed,
			embedder_name=args.embedder,
			epochs=args.epochs,
			batch_size=args.batch_size,
			fig_dir=fig_dir,
			artifacts_dir=artifacts_dir,
			metrics_path=metrics_embed,
			tag=args.embed_tag,
		)
		return

	if args.mode == "train_liar":
		fig_dir = fig_root / f"embed_{args.embed_tag}"
		metrics_embed = doc_dir / f"metryki_embedding_{args.embed_tag}.txt"
		fig_dir.mkdir(parents=True, exist_ok=True)
		artifacts_dir.mkdir(parents=True, exist_ok=True)
		sns.set_theme(style="whitegrid", palette="viridis")
		train_embedding_model(
			dataset_dir=dataset_dir,
			device=device,
			seed=seed,
			embedder_name=args.embedder,
			epochs=args.epochs,
			batch_size=args.batch_size,
			fig_dir=fig_dir,
			artifacts_dir=artifacts_dir,
			metrics_path=metrics_embed,
			tag=args.embed_tag,
		)
		return

	if args.mode == "agent":
		if not args.agent_input:
			raise RuntimeError("Provide --agent-input for agent mode.")
		fetcher = SourceFetcher()
		analyzer = ContentAnalyzer(artifacts_dir, device)
		arbiter = DecisionArbiter(threshold=args.agent_threshold, verify_min_score=args.evidence_min_score)
		verifier = None
		if args.agent_verify:
			evidence_dir = resolve_path(root_dir, args.evidence_dir)
			index = LocalEvidenceIndex.from_dataset_dir(
				evidence_dir,
				max_docs=args.evidence_max_docs,
			)
			verifier = ClaimVerifier(index, top_k=args.evidence_topk, min_score=args.evidence_min_score)
		orchestrator = AgentOrchestrator(fetcher, analyzer, arbiter, verifier=verifier)
		result = orchestrator.run(SourceInput(kind=args.agent_type, payload=args.agent_input), model_tag=args.agent_tag)
		label_str = "FAKE NEWS" if result.arbitration.label == 1 else "TRUE"
		print(f"Source: {result.fetch.origin}")
		print(f"Prediction: {label_str} | P(fake) = {result.arbitration.prob_fake:.4f}")
		print(f"Details: {result.analysis.feature_info}")
		if result.verification is not None:
			verification = result.verification
			print(f"Evidence: support_true={verification.support_true:.2f} score={verification.best_score:.3f}")
			if verification.evidence:
				best = verification.evidence[0]
				snippet = best.text.replace("\n", " ")[:160]
				print(f"Evidence Top: label={best.label} score={best.score:.3f} source={best.source}")
				print(f"Evidence Text: {snippet}...")
		print(f"Rationale: {result.arbitration.rationale}")
		return

	variant_tags = discover_model_tags(artifacts_dir)
	if not variant_tags:
		variant_tags = [cfg.tag for cfg in configs]
	evidence_dir = resolve_path(root_dir, args.evidence_dir)
	launch_gui(
		artifacts_dir=artifacts_dir,
		device=device,
		variant_tags=variant_tags,
		evidence_dir=evidence_dir,
		evidence_max_docs=args.evidence_max_docs,
	)


if __name__ == "__main__":
	main()
