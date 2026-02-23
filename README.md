# Embeddings and Text Data Preparation for LLMs
### Based on Chapter 2 — *Build a Large Language Model (From Scratch)* by Sebastian Raschka

---

## Overview

This repository solves the following lab assignment:

> *"Follow the excellent guide found in Chapter 2 of Build a Large Language Model (From Scratch) by Sebastian Raschka. Download the chapter notebook and text file, run it end-to-end, and create `embeddings.ipynb` containing the core code, at least 4 personal markdown explanations, and one experiment varying `max_length` and `stride` to analyze how many training samples are produced and why overlap is useful."*

The result is `embeddings.ipynb` — a fully executable notebook that implements and explains the complete pipeline for transforming raw text into input tensors ready for a transformer-based LLM.

---

## Problem Statement

Large Language Models cannot process raw text directly. They require text to be converted into numerical representations that:
1. Neural networks can compute on
2. Preserve the semantic meaning of words and their relationships
3. Encode positional information (the model needs to know word order)

The challenge explored in this notebook is: **how do you go from a plain `.txt` file to a tensor that a transformer can actually train on?** This involves several non-trivial steps — tokenization, vocabulary construction, data sampling, and embedding — each of which has important design decisions that affect model quality.

---

## Solution: The Text-to-Embedding Pipeline

The notebook implements all steps of this pipeline from scratch, following Chapter 2 of Raschka's book:

```
Raw text (the-verdict.txt)
         │
         ▼
 ┌─────────────────┐
 │  Tokenization   │  Split text into tokens using regex, then BPE
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │   Vocabulary    │  Map every unique token to an integer ID
 └────────┬────────┘
          │
          ▼
 ┌──────────────────────┐
 │  Special Tokens      │  Add <|endoftext|> and <|unk|>
 └────────┬─────────────┘
          │
          ▼
 ┌──────────────────────┐
 │  BPE (tiktoken)      │  GPT-2's subword tokenizer — handles any word
 └────────┬─────────────┘
          │
          ▼
 ┌──────────────────────┐
 │  Sliding Window      │  Generate (input, target) training pairs
 │  Data Sampling       │  with configurable max_length and stride
 └────────┬─────────────┘
          │
          ▼
 ┌──────────────────────┐
 │  Token Embeddings    │  nn.Embedding(vocab_size, dim)
 │  + Positional Emb.   │  nn.Embedding(context_length, dim)
 └────────┬─────────────┘
          │
          ▼
   Final input tensor
   shape: [batch, seq_len, embed_dim]
   → Ready for transformer attention layers
```

---

## Tools and Technologies Used

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.9+ | Programming language |
| PyTorch (`torch`) | 2.x | Embedding layers, tensors, DataLoader |
| tiktoken | 0.7.x | OpenAI's BPE tokenizer (used by GPT-2) |
| matplotlib | 3.x | Visualizing experiment results |
| Jupyter Notebook | — | Interactive execution environment |

No API keys, no paid services, no GPU required. Everything runs locally on CPU.

---

## Project Structure

```
embeddings-repo/
│
├── embeddings.ipynb         # Main notebook — all code, explanations, and experiment
├── the-verdict.txt          # Auto-downloaded on first run (gitignored)
├── stride_vs_samples.png    # Chart generated automatically by the experiment
├── .gitignore
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Install dependencies

```bash
pip install torch tiktoken matplotlib
```

![images/Install dependencies.png](<images/Install dependencies.png>)
---

## How to Run

```bash
jupyter notebook embeddings.ipynb
```

Once open, go to **Kernel → Restart & Run All** to execute every cell from top to bottom.

> On first run, the notebook automatically downloads `the-verdict.txt` from GitHub. Internet access is required only for this step.

After running, every cell should display output below it with no red error boxes.

![images/Restart & Run All.png](<images/Restart & Run All.png>)

---

## What the Notebook Does — Step by Step

### Step 1 — Tokenization
The raw text (*The Verdict* by Edith Wharton, 20,479 characters) is split into tokens using a regex that separates on punctuation and whitespace. This produces 4,690 tokens. We build two custom tokenizer classes to understand the concept before upgrading to BPE:

- `SimpleTokenizerV1` — basic encode/decode, crashes on words not in the vocabulary
- `SimpleTokenizerV2` — handles unknown words with `<|unk|>` and marks document boundaries with `<|endoftext|>`

![images/Tokenization.png](images/Tokenization.png)

### Step 2 — Byte Pair Encoding (BPE) with tiktoken
We upgrade to GPT-2's BPE tokenizer via the `tiktoken` library. BPE encodes the same text into 5,145 subword tokens and handles any word — including completely new ones — by decomposing them into known subword pieces. This eliminates the need for `<|unk|>` entirely, which is critical for real-world deployment.

![images/bpe_output.png](images/bpe_output.png)

### Step 3 — Sliding Window Data Sampling
We implement `GPTDatasetV1`, a PyTorch `Dataset` that slides a window of size `max_length` across the tokenized text with a given `stride`, producing `(input, target)` pairs where the target is the input shifted one position to the right. This is the core of self-supervised LLM pretraining.

![alt text](<images/Sliding Window Data Sampling.png>)

### Step 4 — Token and Positional Embeddings
Two `nn.Embedding` layers are created:
- **Token embedding** (`vocab_size=50257`, `dim=256`) — maps each token ID to a 256-dimensional dense vector
- **Positional embedding** (`context_length=4`, `dim=256`) — maps each position index to a 256-dimensional vector

Both are summed together to produce the final input tensor of shape `[8, 4, 256]` (batch=8, sequence=4, features=256), which is exactly what the transformer's attention layers expect as input.

![alt text](<images/Token and Positional Embeddings.png>)

---

## Experiment: How `max_length` and `stride` Affect Training Sample Count

### What we tested
We systematically varied `max_length` (the context window size in tokens) and `stride` (how many tokens the window advances each step) across 11 configurations using the full text of *The Verdict*.

### Results

| max_length | stride | Has overlap? | num_samples |
|-----------|--------|:-----------:|-------------|
| 4 | 1 | ✅ | ~5,141 |
| 4 | 2 | ✅ | ~2,570 |
| 4 | 4 | ❌ | ~1,285 |
| 16 | 4 | ✅ | ~321 |
| 16 | 8 | ✅ | ~160 |
| 16 | 16 | ❌ | ~80 |
| 64 | 16 | ✅ | ~80 |
| 64 | 32 | ✅ | ~40 |
| 64 | 64 | ❌ | ~20 |
| 256 | 128 | ✅ | ~19 |
| 256 | 256 | ❌ | ~19 |

### Chart — Sample count vs. stride (fixed max_length=64)

The chart below is generated **automatically** when you run Section 7 of the notebook and saved as `stride_vs_samples.png` in the repo folder:

![alt text](images/stride_vs_samples.png)

### Conclusions

**Observation 1 — Stride directly controls sample count:**
With `max_length=4`, going from `stride=1` to `stride=4` reduces samples from ~5,141 to ~1,285 — a 4x reduction. The relationship is approximately `num_samples ≈ (total_tokens - max_length) / stride`.

**Observation 2 — Why overlap (stride < max_length) is useful:**

- **Data multiplication:** A stride of 1 with `max_length=4` gives 4x more samples than no overlap. For small datasets, this is a significant advantage — we extract every possible training signal from the available text.
- **Full context coverage:** Every token appears in multiple windows at different positions. The model learns to predict each token from many different preceding contexts, improving generalization.
- **No boundary artifacts:** Without overlap, sentences that span a window boundary are split in half, creating broken training examples. Overlap ensures that boundary regions always appear in complete windows.
- **Trade-off:** Very small strides (high overlap) generate highly correlated consecutive samples, which can slow convergence and waste compute. In practice, GPT-style models use strides around `max_length // 2`.

---

## Personal Explanations Included in the Notebook

The notebook contains more than 4 personal markdown cells addressing:

1. **Why embeddings encode meaning and their relation to NN concepts** — The embedding layer is a `[vocab_size × embed_dim]` weight matrix. During training, gradient descent nudges each token's row based on prediction errors. After billions of updates, words that appear in similar contexts end up with geometrically similar vectors. This is the same mechanism as any other neural network weight — just applied to a lookup table.

2. **Why the training corpus matters** — The embedding space can only reflect patterns present in the training data. A corpus with limited vocabulary or domain will produce embeddings that fail to generalize outside that domain.

3. **Why tokenization strategy affects model quality** — A word-level tokenizer wastes model capacity learning that `run`, `runs`, `running`, and `runner` are related. BPE handles this by sharing the `run` subtoken, freeing capacity for actual semantic learning.

4. **Why vocabulary size is a design decision** — Too small → frequent `<|unk|>`, information loss. Too large → memory explosion and slower training. GPT-4 uses ~100,000 tokens, carefully tuned with BPE.

5. **Why positional embeddings are necessary** — Without them, the model is permutation-invariant: `dog bit man` and `man bit dog` would look identical. Positional embeddings give the model a coordinate system for sequence order.

6. **Why BPE is essential for agentic systems** — Agents encounter arbitrary inputs: user names, code snippets, product IDs, domain jargon. BPE guarantees any input can be represented without `<|unk|>`, which is critical for reliable agent behavior.

---

## Source

Based on Chapter 2 of:

> Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning Publications.
> - Book: https://mng.bz/orYv
> - Original chapter notebook: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb
> - Original text file: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/the-verdict.txt
