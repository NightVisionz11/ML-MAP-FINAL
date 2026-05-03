"""
train.py — MAP Misconception Detection: Model Training Pipeline

Dataset structure (from train.csv):
    - QuestionText      : The math question (may include [Image: ...] references)
    - MC_Answer         : The student's selected multiple-choice answer
    - StudentExplanation: The student's written reasoning
    - Category          : One of 6 categories (True_Correct, False_Misconception, etc.)
    - Misconception     : Specific misconception name, or NaN (non-misconception rows)

Target label (Category:Misconception) has 61 unique values, e.g.:
    True_Correct:NA  |  False_Misconception:Additive  |  False_Neither:NA

Approach: Fine-tune a bi-encoder (SentenceTransformer) with contrastive loss.
The model learns to embed each student explanation close to its correct label
and away from all other labels. At inference, we rank all 61 labels by
cosine similarity and return the top 3.

Usage:
    python train.py --data_dir data/ --output_dir models/bi_encoder
"""

import argparse
import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from collections import Counter



# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train bi-encoder for MAP task")
    parser.add_argument("--data_dir",    type=str, default="data/",
                        help="Directory containing train.csv")
    parser.add_argument("--output_dir",  type=str, default="models/bi_encoder",
                        help="Where to save the fine-tuned model")
    parser.add_argument("--model_name",  type=str,
                        default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Base SentenceTransformer model to fine-tune")
    parser.add_argument("--epochs",      type=int, default=3)
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--warmup_steps",type=int, default=100)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def build_query_text(row: pd.Series) -> str:
    """
    Combine all available context about a student response into one string.
    This becomes the 'query' embedding that the model learns to rank.
    """
    question    = str(row.get("QuestionText",       ""))
    mc_answer   = str(row.get("MC_Answer",          ""))
    explanation = str(row.get("StudentExplanation", ""))
    return f"Question: {question} Answer: {mc_answer} Explanation: {explanation}"


def label_to_text(label: str) -> str:
    """
    Convert a 'Category:Misconception' label into a human-readable sentence
    so the model can embed it meaningfully.

    Examples:
        'True_Correct:NA'                → 'Correct answer with correct reasoning'
        'False_Misconception:Additive'   → 'Wrong answer due to misconception: Additive'
        'False_Neither:NA'               → 'Wrong answer, explanation unclear or missing'
    """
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

    base = category_descriptions.get(category, category.replace("_", " "))
    if misc != "NA":
        misc_readable = misc.replace("_", " ")
        return f"{base}: {misc_readable}"
    return base


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_training_examples(data_dir: str):
    train_df = pd.read_csv(f"{data_dir}/train.csv")

    train_df["Misconception"] = train_df["Misconception"].fillna("NA")
    train_df["full_label"]    = train_df["Category"] + ":" + train_df["Misconception"]

    all_labels = sorted(train_df["full_label"].unique().tolist())

    # ------------------------------------------------------------
    # STEP 1: count how common each label is
    # ------------------------------------------------------------
    label_counts = Counter(train_df["full_label"])
    median_count = sorted(label_counts.values())[len(label_counts) // 2]

    print("Median label frequency:", median_count)

    # ------------------------------------------------------------
    # STEP 2: build oversampled training examples
    # ------------------------------------------------------------
    examples = []

    for _, row in train_df.iterrows():
        label = row["full_label"]

        query      = build_query_text(row)
        label_text = label_to_text(label)

        base_example = InputExample(texts=[query, label_text])

        # --------------------------------------------------------
        # STEP 3: compute how many times to repeat this example
        # --------------------------------------------------------
        # Rare labels → repeat more
        repeat = max(1, round(median_count / label_counts[label]))

        # safety cap (prevents explosion)
        repeat = min(repeat, 5)

        examples.extend([base_example] * repeat)

    print(f"Original rows: {len(train_df)}")
    print(f"Oversampled examples: {len(examples)}")
    print(f"Unique labels: {len(all_labels)}")

    return examples, all_labels

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    examples, all_labels = load_training_examples(args.data_dir)

    model = SentenceTransformer(args.model_name)

    # Shuffle so each batch gets diverse in-batch negatives
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)

    # MultipleNegativesRankingLoss: all other items in the same batch act as negatives
    loss_fn = losses.MultipleNegativesRankingLoss(model)

    print(f"\nFine-tuning '{args.model_name}' for {args.epochs} epoch(s)...")
    model.fit(
        train_objectives=[(loader, loss_fn)],
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        output_path=args.output_dir,
        show_progress_bar=True,
    )

    # Save the label list alongside the model so predict.py can load it
    import json, os
    labels_path = os.path.join(args.output_dir, "labels.json")
    with open(labels_path, "w") as f:
        json.dump(all_labels, f)

    print(f"\nModel saved to : {args.output_dir}")
    print(f"Labels saved to: {labels_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    train(args)