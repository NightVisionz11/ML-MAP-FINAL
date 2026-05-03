# MAP Misconception Detection — Starter Code

## Project Overview
Build a model that ranks math misconceptions from student written explanations.
Evaluated using **MAP@3** (Mean Average Precision @ 3).

## File Structure
```
map_misconception/
├── train.py        # Fine-tune bi-encoder on (query, misconception) pairs
├── predict.py      # Encode test queries → rank misconceptions → submission.csv
├── evaluate.py     # Compute MAP@3 locally on a validation split
├── eda.py          # Exploratory data analysis and plots
└── requirements.txt
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the data
Go to https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings
and download:
- `train.csv`
- `test.csv`
- `misconception_mapping.csv`

Place them in a `data/` directory at the project root.

### 3. Explore the data
```bash
python eda.py --data_dir data/ --output_dir plots/
```
Open `plots/` to see charts. **Check the column names printed in the summary**
and update the `TODO` fields in `train.py`, `predict.py`, and `eda.py`.

### 4. Train the bi-encoder
```bash
python train.py --data_dir data/ --output_dir models/bi_encoder --epochs 3
```

### 5. Generate a submission
```bash
python predict.py --model_dir models/bi_encoder --data_dir data/ --output submission.csv
```

### 6. Evaluate locally (optional but recommended)
Create a `data/val.csv` split from your training data, then:
```bash
python evaluate.py --model_dir models/bi_encoder --data_dir data/ --val_csv data/val.csv
```

---

## TODOs Before Running

Search all files for `# TODO` comments. Key ones:

| File | TODO |
|------|------|
| `train.py` | Update CSV column names for question text, student answer, misconception ID |
| `predict.py` | Same column names; update Category:Misconception label format |
| `evaluate.py` | Same column names |
| `eda.py` | Same column names |

## Improving Results

Once the baseline is running, try these in order:

1. **Better base model** — swap `all-MiniLM-L6-v2` for a math/science-aware model:
   - `BAAI/bge-base-en-v1.5`
   - `intfloat/e5-base-v2`
   - `thenlper/gte-base`

2. **Richer query text** — add more context to `build_query_text()`:
   - Include topic/subject tags if available
   - Include the answer choices/options

3. **Hard negative mining** — instead of random in-batch negatives, mine
   misconceptions that are similar but wrong (harder for the model to distinguish).

4. **Cross-encoder re-ranker** — use the bi-encoder top-20 as candidates,
   then re-rank with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
   for better precision.

5. **Ensemble** — average similarity scores from 2–3 different models.