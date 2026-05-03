"""
eda.py — MAP Misconception Detection: Exploratory Data Analysis

Run this first to understand the dataset before training.
Saves charts to plots/ directory.

Usage:
    python eda.py --data_dir data/ --output_dir plots/
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args():
    parser = argparse.ArgumentParser(description="EDA for MAP dataset")
    parser.add_argument("--data_dir",    type=str, default="data/")
    parser.add_argument("--output_dir",  type=str, default="plots/")
    return parser.parse_args()


def load_and_prepare(data_dir: str) -> pd.DataFrame:
    """Load train.csv and build the composite full_label column."""
    df = pd.read_csv(f"{data_dir}/train.csv")
    df["Misconception"] = df["Misconception"].fillna("NA")
    df["full_label"]    = df["Category"] + ":" + df["Misconception"]
    df["explanation_length"] = df["StudentExplanation"].str.split().str.len()
    return df


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_category_distribution(df: pd.DataFrame, output_dir: str):
    """Bar chart of how many rows fall into each of the 6 categories."""
    counts = df["Category"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.set_title("Category Distribution in Training Set")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    path = os.path.join(output_dir, "category_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_top_misconceptions(df: pd.DataFrame, output_dir: str, top_n: int = 20):
    """Horizontal bar chart of the top-N most common specific misconceptions."""
    # Only rows that actually have a misconception (False_Misconception + True_Misconception)
    misc_df = df[df["Misconception"] != "NA"]
    counts  = misc_df["Misconception"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    counts[::-1].plot(kind="barh", ax=ax, color="coral", edgecolor="white")
    ax.set_xlabel("Count")
    ax.set_title(f"Top {top_n} Most Frequent Misconceptions")
    plt.tight_layout()
    path = os.path.join(output_dir, "top_misconceptions.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_explanation_length(df: pd.DataFrame, output_dir: str):
    """Histogram of student explanation lengths (word count)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["explanation_length"].dropna(), bins=50,
            color="mediumseagreen", edgecolor="white")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Student Explanation Lengths")
    plt.tight_layout()
    path = os.path.join(output_dir, "explanation_length.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_length_by_category(df: pd.DataFrame, output_dir: str):
    """Box plot of explanation word count broken down by Category."""
    fig, ax = plt.subplots(figsize=(10, 5))
    order = df.groupby("Category")["explanation_length"].median().sort_values().index
    df.boxplot(column="explanation_length", by="Category", ax=ax,
               vert=True, patch_artist=True)
    ax.set_xlabel("Category")
    ax.set_ylabel("Word Count")
    ax.set_title("Explanation Length by Category")
    plt.suptitle("")  # Remove default pandas subtitle
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    path = os.path.join(output_dir, "length_by_category.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_full_label_distribution(df: pd.DataFrame, output_dir: str, top_n: int = 25):
    """Bar chart of top-N most common full 'Category:Misconception' labels."""
    counts = df["full_label"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(12, 6))
    counts[::-1].plot(kind="barh", ax=ax, color="mediumpurple", edgecolor="white")
    ax.set_xlabel("Count")
    ax.set_title(f"Top {top_n} Most Frequent Category:Misconception Labels")
    plt.tight_layout()
    path = os.path.join(output_dir, "full_label_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame):
    print("=" * 55)
    print("DATASET SUMMARY")
    print("=" * 55)
    print(f"Total training rows       : {len(df)}")
    print(f"Unique questions          : {df['QuestionId'].nunique()}")
    print(f"Unique Category labels    : {df['Category'].nunique()}")
    print(f"Unique Misconception tags : {df['Misconception'].nunique()}")
    print(f"Unique full labels        : {df['full_label'].nunique()}")
    print(f"\nCategory breakdown:")
    print(df["Category"].value_counts().to_string())
    print(f"\nExplanation length stats (words):")
    print(df["explanation_length"].describe().round(1).to_string())
    print(f"\nSample rows:")
    print(df[["StudentExplanation", "Category", "Misconception"]].head(4).to_string())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_and_prepare(args.data_dir)
    print_summary(df)

    plot_category_distribution(df, args.output_dir)
    plot_top_misconceptions(df, args.output_dir)
    plot_explanation_length(df, args.output_dir)
    plot_length_by_category(df, args.output_dir)
    plot_full_label_distribution(df, args.output_dir)

    print(f"\nAll plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()