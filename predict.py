"""
predict.py — MAP Misconception Detection: Inference & Submission Generation

For each row in test.csv, ranks all 61 known 'Category:Misconception' labels
by cosine similarity to the student explanation embedding, then formats the
top-3 predictions into the Kaggle submission format.

Submission format (from sample_submission.csv):
    row_id,Category:Misconception
    36696,True_Correct:NA False_Neither:NA False_Misconception:Incomplete

Usage:
    python predict.py \
        --model_dir models/bi_encoder \
        --data_dir  data/ \
        --output    submission.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Generate MAP@3 submission")
    parser.add_argument("--model_dir",  type=str, default="models/bi_encoder",
                        help="Path to fine-tuned SentenceTransformer model")
    parser.add_argument("--data_dir",   type=str, default="data/",
                        help="Directory containing test.csv")
    parser.add_argument("--output",     type=str, default="submission.csv",
                        help="Output path for the submission CSV")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--top_k",      type=int, default=3,
                        help="Predictions per row (MAP@3 → keep at 3)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Text helpers (must match train.py exactly)
# ---------------------------------------------------------------------------

def build_query_text(row: pd.Series) -> str:
    """Build query string — must match the format used during training."""
    question    = str(row.get("QuestionText",       ""))
    mc_answer   = str(row.get("MC_Answer",          ""))
    explanation = str(row.get("StudentExplanation", ""))
    return f"Question: {question} Answer: {mc_answer} Explanation: {explanation}"


def label_to_text(label: str) -> str:
    """Convert 'Category:Misconception' label to descriptive text — matches train.py."""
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
# Loading
# ---------------------------------------------------------------------------

def load_labels(model_dir: str) -> list[str]:
    """
    Load the list of all 61 unique labels saved by train.py.
    Falls back to deriving them from train.csv if the file isn't found.
    """
    labels_path = os.path.join(model_dir, "labels.json")
    if os.path.exists(labels_path):
        with open(labels_path) as f:
            return json.load(f)
    raise FileNotFoundError(
        f"labels.json not found in {model_dir}. "
        "Run train.py first, or pass --data_dir and let predict.py derive labels."
    )


# ---------------------------------------------------------------------------
# Encoding & ranking
# ---------------------------------------------------------------------------

def encode_label_corpus(model: SentenceTransformer,
                          labels: list[str],
                          batch_size: int) -> np.ndarray:
    """
    Embed all 61 labels into vectors. This is the 'corpus' we rank against.
    Returns np.ndarray of shape (num_labels, embed_dim).
    """
    label_texts = [label_to_text(lbl) for lbl in labels]
    print(f"Encoding {len(label_texts)} label descriptions...")
    return model.encode(label_texts, batch_size=batch_size,
                        show_progress_bar=True, convert_to_numpy=True)


def encode_queries(model: SentenceTransformer,
                   test_df: pd.DataFrame,
                   batch_size: int) -> np.ndarray:
    """Embed all test queries. Returns np.ndarray of shape (num_rows, embed_dim)."""
    queries = [build_query_text(row) for _, row in test_df.iterrows()]
    print(f"Encoding {len(queries)} test queries...")
    return model.encode(queries, batch_size=batch_size,
                        show_progress_bar=True, convert_to_numpy=True)


def rank_labels(query_embs: np.ndarray,
                label_embs: np.ndarray,
                labels: list[str],
                top_k: int) -> list[list[str]]:
    """
    Compute cosine similarity between every query and every label,
    then return the top_k label strings per query (descending similarity).
    """
    # sims shape: (num_queries, num_labels)
    sims = cosine_similarity(query_embs, label_embs)

    ranked = []
    for sim_row in sims:
        top_indices = np.argsort(sim_row)[::-1][:top_k]
        ranked.append([labels[i] for i in top_indices])
    return ranked


# ---------------------------------------------------------------------------
# Submission formatting
# ---------------------------------------------------------------------------

def build_submission(test_df: pd.DataFrame,
                     ranked_labels: list[list[str]]) -> pd.DataFrame:
    """
    Format predictions into the required Kaggle submission structure:
        row_id,Category:Misconception
        36696,True_Correct:NA False_Neither:NA False_Misconception:Incomplete
    """
    rows = []
    for (_, test_row), top_labels in zip(test_df.iterrows(), ranked_labels):
        rows.append({
            "row_id":                test_row["row_id"],
            "Category:Misconception": " ".join(top_labels),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print(f"Loading model from: {args.model_dir}")
    model  = SentenceTransformer(args.model_dir)
    labels = load_labels(args.model_dir)

    test_df = pd.read_csv(f"{args.data_dir}/test.csv")
    print(f"Test rows: {len(test_df)} | Labels: {len(labels)}")

    label_embs = encode_label_corpus(model, labels, args.batch_size)
    query_embs = encode_queries(model, test_df, args.batch_size)

    ranked_labels = rank_labels(query_embs, label_embs, labels, args.top_k)
    submission    = build_submission(test_df, ranked_labels)

    submission.to_csv(args.output, index=False)
    print(f"\nSubmission saved to: {args.output}")
    print(submission.to_string())


if __name__ == "__main__":
    main()