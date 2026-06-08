# 🔍 Plagiarism Detector — String Matching Algorithms

> A complete, industry-grade plagiarism detection system built with classic DSA algorithms: KMP, Rabin-Karp, Winnowing, MinHash+LSH, and TF-IDF.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![DSA](https://img.shields.io/badge/DSA-String%20Matching-green?style=flat-square)
![Algorithms](https://img.shields.io/badge/Algorithms-KMP%20%7C%20Rabin--Karp%20%7C%20Winnowing-orange?style=flat-square)
![Flask](https://img.shields.io/badge/Web-Flask%20Dashboard-red?style=flat-square)

---

## Problem Statement

Plagiarism — copying text from a source without attribution — is a major problem in academia, publishing, and content creation. Manual detection is slow and incomplete. This project builds an **automated multi-stage plagiarism detector** using classic Data Structures & Algorithms.

---

## Architecture

```
Input Documents
      │
      ▼
┌─────────────────────┐
│   1. Preprocess     │  → Normalize, tokenize, sentence-split
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  2. Exact Matching  │  → KMP algorithm (pattern matching)
│     KMP Algorithm   │  → Rabin-Karp (rolling hash)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  3. Fingerprinting  │  → k-shingling + Winnowing
│     Winnowing       │  → Near-duplicate detection
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  4. MinHash + LSH   │  → Corpus-scale candidate finding
│  Locality Sen. Hash │  → O(1) similarity lookup
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  5. Similarity      │  → TF-IDF Cosine similarity
│     TF-IDF / Jacc.  │  → N-gram Jaccard overlap
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  6. Blended Score   │  → Weighted combination (0–100%)
│     + Verdict       │  → Original / Low / Moderate / High / Severe
└─────────┬───────────┘
          │
          ▼
      Reports
  (Text + JSON + Dashboard)
```

## 📊 Screenshots

### Dashboard

![Dashboard](images/dashboard.png)

### Input Files

![Input Files](images/input_files.png)

### Preprocessing

![Preprocessing](images/preprocessing.png)

### Analysis

![Analysis](images/analysis.png)

### Algorithms

![Algorithms](images/algorithms.png)

### Plagiarism Score

![Plagiarism Score](images/plagiarism_score.png)

---

## DSA Concepts Used

| Concept             | Where Used                                 |
| ------------------- | ------------------------------------------ |
| **KMP Algorithm**   | Exact substring search in O(n+m)           |
| **LPS Array**       | Core of KMP — failure function             |
| **Rabin-Karp**      | Rolling hash-based sentence matching       |
| **Hashing**         | Shingle hashing, sentence fingerprinting   |
| **Sliding Window**  | Rabin-Karp window sliding, Winnowing       |
| **Hash Map / Dict** | Inverted fingerprint index, LSH buckets    |
| **Sets**            | Jaccard similarity, fingerprint comparison |
| **MinHash**         | Probabilistic Jaccard estimation           |
| **LSH**             | Near-duplicate candidate retrieval         |
| **TF-IDF**          | Statistical text similarity                |

---

## Features

- **KMP Algorithm** — exact phrase detection with O(n+m) complexity
- **Rabin-Karp** — rolling hash window matching
- **Winnowing Fingerprints** — robust near-duplicate detection
- **MinHash + LSH** — scalable similarity for large corpora
- **TF-IDF Cosine** — semantic overlap scoring
- **N-gram Jaccard** — lexical similarity metric
- **Blended 0–100 Score** — weighted combination of all signals
- **Sentence-level analysis** — per-sentence similarity matrix
- **Professional Web Dashboard** — Flask + modern HTML/CSS/JS
- **CLI Interface** — terminal-based detection
- **Text + JSON Reports** — exportable results

---

## Folder Structure

```
Plagiarism-Detector-String-Matching/
│
├── documents/               # Sample input documents
│   ├── original.txt         # Reference document
│   └── submitted.txt        # Submitted document
│
├── src/                     # Core algorithm modules
│   ├── __init__.py
│   ├── preprocess.py        # Text cleaning, tokenization
│   ├── exact.py             # KMP + Rabin-Karp algorithms
│   ├── winnow.py            # Shingling + Winnowing fingerprints
│   ├── lsh.py               # MinHash + LSH
│   ├── similarity.py        # TF-IDF, Jaccard, blended score
│   ├── report.py            # Report generation
│   └── detector.py          # Main orchestration pipeline
│
├── static/                  # Web dashboard (HTML/CSS/JS)
│   └── index.html
│
├── outputs/                 # Generated reports (auto-created)
├── images/                  # Screenshots for GitHub
├── reports/                 # Saved analysis reports
├── docs/                    # Documentation
│
├── main.py                  # CLI entry point
├── web_app.py               # Flask web server
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation & Setup

### Prerequisites

- Python 3.8+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Sonia068/Plagiarism-Detector-System.git
cd Plagiarism-Detector-String-System

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run CLI (interactive)
python main.py

# 4. Run CLI (direct)
python main.py -o documents/original.txt -s documents/submitted.txt

# 5. Launch Web Dashboard
python main.py --web
# Open http://localhost:5000
```

### Windows

```cmd
python main.py --web
```

### macOS / Linux

```bash
python3 main.py --web
```

---

## How to Run

### CLI Mode

```bash
# Interactive (prompts for file paths)
python main.py

# Direct with arguments
python main.py -o documents/original.txt -s documents/submitted.txt

# Custom output directory
python main.py -o orig.txt -s sub.txt -d reports/
```

### Web Dashboard

```bash
python main.py --web
# Visit: http://localhost:5000
```

## 🎥 Demo Video

[![Watch Demo](https://img.youtube.com/vi/7wKgsO1X-QU/0.jpg)](https://youtu.be/7wKgsO1X-QU)

👉 **Click the image above to watch the full demo**

🔗 **Demo Link:** https://youtu.be/7wKgsO1X-QU

---

## Sample Output

```
============================================================
  PLAGIARISM DETECTOR — RUNNING PIPELINE
============================================================
  Stage 1/6: Preprocessing documents...
    Original: 150 words, 15 sentences
    Submitted: 148 words, 15 sentences
  Stage 2/6: Running KMP exact matching...
    Found 6 exact matches
  Stage 2b: Rabin-Karp sentence hashing...
    Rabin-Karp: 4 exact sentence matches
  Stage 3/6: Computing Winnowing fingerprints...
    Winnowing similarity: 0.412
  Stage 4/6: MinHash + LSH similarity...
    MinHash Jaccard estimate: 0.380
    LSH candidate detected: True
  Stage 5/6: Computing n-gram Jaccard and TF-IDF cosine...
    4-gram Jaccard: 0.281
    TF-IDF Cosine: 0.742
  Stage 6/6: Building sentence similarity matrix...
    Found 9 sentence pairs above threshold
──────────────────────────────────────────────────────────
  OVERALL PLAGIARISM SCORE: 52%
  VERDICT:  MODERATE PLAGIARISM
──────────────────────────────────────────────────────────
```

---

## Learning Outcomes

After building this project you will understand:

1. **KMP Algorithm** — how LPS array enables O(n+m) string search
2. **Rabin-Karp** — rolling polynomial hash for efficient window comparison
3. **Winnowing** — the academic algorithm used in real plagiarism checkers
4. **MinHash** — probabilistic set similarity for large-scale comparison
5. **LSH** — sublinear similarity retrieval using band-based bucketing
6. **TF-IDF** — term frequency-inverse document frequency weighting
7. **Jaccard Similarity** — set-based overlap measure
8. **Blended Scoring** — combining multiple signals for robust decisions

---

## Author

**Sonia Thakur**

- GitHub: [@Sonia068](https://github.com/Sonia068)
- LinkedIn: https://www.linkedin.com/in/sonia-thakur-6ab93b349/

⭐ **If you found this project helpful, please give it a star!**
