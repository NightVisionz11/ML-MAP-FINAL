"""
evaluate.py — MAP Misconception Detection: Offline MAP@3 Evaluation

Computes MAP@3 on a local held-out split of train.csv, using the same
metric formula as Kaggle. Run this to benchmark your model without using
Kaggle submission slots.

Usage:
    # Evaluate the fine-tuned model on a validation CSV
    python evaluate.py \
        --model_dir models/bi_encoder \
        --val_csv   data/val.csv

    # Create a val split from train.csv first (80/20 split):
    python evaluate.py --create_split --data_dir data/
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# MAP@3 metric
# ---------------------------------------------------------------------------

def average_precision_at_k(predicted: list[str], actual: str, k: int = 3) -> float:
    """
    Average Precision@K for a single query with one correct label.

    Args:
        predicted : ordered list of predicted label strings (up to k)
        actual    : the single ground-truth label string
        k         : rank cutoff

    Returns:
        Score in [0, 1]. Full credit (1.0) if correct label is rank-1.
    """
    for i, pred in enumerate(predicted[:k]):
        if pred == actual:
            return 1.0 / (i + 1)   # precision at rank (i+1)
    return 0.0


def map_at_k(all_predicted: list[list[str]],
             all_actual: list[str],
             k: int = 3) -> float:
    """
    Mean Average Precision@K across all queries.
    Matches the exact formula used in the Kaggle competition.
    """
    scores = [
        average_precision_at_k(pred, actual, k)
        for pred, actual in zip(all_predicted, all_actual)
    ]
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Helpers (must match train.py / predict.py)
# ---------------------------------------------------------------------------

def build_query_text(row: pd.Series) -> str:
    question    = str(row.get("QuestionText",       ""))
    mc_answer   = str(row.get("MC_Answer",          ""))
    explanation = str(row.get("StudentExplanation", ""))
    return f"Question: {question} Answer: {mc_answer} Explanation: {explanation}"


def label_to_text(label: str) -> str:
    category_descriptions = {
        "True_Correct":        "Correct answer with correct reasoning",
        "True_Neither":        "Correct answer but explanation is unclear or incomplete",
        "True_Misconception":  "Correct answer but reasoning reveals a misconception",
        "False_Correct":       "Wrong answer but underlying reasoning is actually correct",
        "False_Neither":       "Wrong answer, explanation is unclear or incomplete",
        "False_Misconception": "Wrong answer due to misconception",
    }
    parts    = label.split(":", 1)
    category = parts[0]
    misc     = parts[1] if len(parts) > 1 else "NA"
    base     = category_descriptions.get(category, category.replace("_", " "))
    if misc != "NA":
        return f"{base}: {misc.replace('_', ' ')}"
    return base


# ---------------------------------------------------------------------------
# Split creation
# ---------------------------------------------------------------------------

def create_val_split(data_dir: str, val_size: float = 0.2, seed: int = 42):
    df = pd.read_csv(f"{data_dir}/train.csv")
    df["Misconception"] = df["Misconception"].fillna("NA")
    df["full_label"]    = df["Category"] + ":" + df["Misconception"]

    # Separate out singleton classes — they can't be stratified, force them to train
    label_counts  = df["full_label"].value_counts()
    singleton_mask = df["full_label"].isin(label_counts[label_counts < 2].index)
    
    singletons  = df[singleton_mask]
    splittable  = df[~singleton_mask]

    print(f"Singleton classes forced to train set: {singleton_mask.sum()} rows")
    print(f"  Labels: {sorted(singletons['full_label'].unique().tolist())}")

    train_split, val_split = train_test_split(
        splittable, test_size=val_size, stratify=splittable["full_label"], random_state=seed
    )

    train_split = pd.concat([train_split, singletons], ignore_index=True)

    train_out = f"{data_dir}/train_split.csv"
    val_out   = f"{data_dir}/val.csv"
    train_split.to_csv(train_out, index=False)
    val_split.to_csv(val_out,    index=False)

    print(f"Train split: {len(train_split)} rows → {train_out}")
    print(f"Val split  : {len(val_split)}   rows → {val_out}")
# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model_dir: str, val_csv: str, batch_size: int = 64):
    """
    Encode the val set and compute MAP@3 against ground-truth full labels.
    """
    # Load model and label list
    model = SentenceTransformer(model_dir)

    labels_path = os.path.join(model_dir, "labels.json")
    with open(labels_path) as f:
        labels = json.load(f)

    label_texts = [label_to_text(lbl) for lbl in labels]

    # Encode the corpus (all 61 labels)
    print(f"Encoding {len(labels)} labels...")
    label_embs = model.encode(label_texts, batch_size=batch_size,
                               show_progress_bar=True, convert_to_numpy=True)

    # Load and encode validation queries
    val_df = pd.read_csv(val_csv)
    val_df["Misconception"] = val_df["Misconception"].fillna("NA")
    val_df["full_label"]    = val_df["Category"] + ":" + val_df["Misconception"]

    queries    = [build_query_text(row) for _, row in val_df.iterrows()]
    print(f"Encoding {len(queries)} validation queries...")
    query_embs = model.encode(queries, batch_size=batch_size,
                               show_progress_bar=True, convert_to_numpy=True)

    # Rank all labels per query
    sims = cosine_similarity(query_embs, label_embs)

    all_predicted = []
    all_actual    = []

    for i, (_, row) in enumerate(val_df.iterrows()):
        top_indices = np.argsort(sims[i])[::-1][:3]
        all_predicted.append([labels[j] for j in top_indices])
        all_actual.append(row["full_label"])

    score = map_at_k(all_predicted, all_actual, k=3)

    # Per-category breakdown for diagnosis
    print(f"\n{'='*40}")
    print(f"Overall MAP@3 : {score:.4f}")
    print(f"{'='*40}")

    category_scores = {}
    for pred, actual in zip(all_predicted, all_actual):
        cat = actual.split(":")[0]
        ap  = average_precision_at_k(pred, actual)
        category_scores.setdefault(cat, []).append(ap)

    print("\nPer-category MAP@3:")
    for cat, scores in sorted(category_scores.items()):
        print(f"  {cat:<22} : {np.mean(scores):.4f}  (n={len(scores)})")

    return score


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MAP@3")
    parser.add_argument("--model_dir",     type=str, default="models/bi_encoder")
    parser.add_argument("--val_csv",       type=str, default="data/val.csv")
    parser.add_argument("--data_dir",      type=str, default="data/")
    parser.add_argument("--batch_size",    type=int, default=64)
    parser.add_argument("--create_split",  action="store_true",
                        help="Create train/val split from train.csv and exit")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.create_split:
        create_val_split(args.data_dir)
    else:
        evaluate(args.model_dir, args.val_csv, args.batch_size)