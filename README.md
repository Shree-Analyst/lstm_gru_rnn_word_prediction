# WhatsNext — Next Word Prediction with LSTM & GRU RNNs

## Overview

| Summary Component | Description |
| :-------------: | ------ |
| **Dataset Size** | 25,732 sequences from Shakespeare's *Hamlet* (4,818-word vocabulary) |
| **Problem Type** | Multi-class Classification (next-word prediction) |
| **Tools Used** | Python, TensorFlow/Keras, NLTK, Streamlit |
| **Key Metric** | Train Accuracy ~80% (GRU); Val Accuracy ~5% |
| **Outcome** | Trained LSTM and GRU next-word predictors and deployed both as Streamlit apps. |

Jump to:
- [Executive Summary](#executive-summary)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Model Architecture & Training](#model-architecture--training)
- [Results](#results)
- [How to Run](#how-to-run)
- [Caveats & Next Steps](#caveats--next-steps)

# Project Background

WhatsNext is a mini autofill: given a sequence of words, predict the next one. This project trains and compares two recurrent architectures — an LSTM RNN and a GRU RNN — on Shakespeare's *Hamlet*, then serves predictions through Streamlit apps.

The project covers:
- Building n-gram input sequences from the raw text
- Training LSTM and GRU next-word models
- Saving models and tokenizers
- Deploying interactive Streamlit demos

**Question:** Given an input word sequence, what is the most likely next word?

# Executive Summary

Two models were trained on sequences built from *Hamlet*. Both use an Embedding layer, two recurrent layers with dropout, and a softmax output over the 4,818-word vocabulary.

Key results:
- **LSTM:** ~45% train accuracy at 50 epochs, ~67% at 100 epochs; validation accuracy ~5%
- **GRU:** ~80% train accuracy at 100 epochs; validation accuracy ~5%
- **Early stopping** (patience=10) stalled training at ~10% accuracy after 11 epochs due to rising validation loss, so it was removed for the final runs

Saved artifacts: `next_word_lstm_rnn.keras` and `tokenizer.pickle`. Both models are served via Streamlit.

# Dataset & Preprocessing

- **Source:** NLTK Gutenberg corpus — `shakespeare-hamlet.txt`
- **Vocabulary size:** 4,818 words
- **Input sequences:** 25,732 n-grams
- **Max sequence length:** 14 tokens
- **Split:** 80% train / 20% test

Preprocessing steps:
1. Loaded and lowercased the raw text
2. Fit a `Tokenizer` on the full text
3. Built n-gram sequences per line
4. Left-padded all sequences to `max_seq_len` with `pad_sequences`
5. Split each sequence into `X` (all but last token) and `y` (last token)
6. One-hot encoded `y` over the vocabulary

# Model Architecture & Training

**LSTM RNN (~1.22M params)**

| Layer | Details |
| :--- | :--- |
| Embedding | Vocab 4,818, dim 100 |
| LSTM | 150 units, `return_sequences=True` |
| Dropout | 0.2 |
| LSTM | 100 units |
| Dense | 4,818 units, Softmax |
| Optimizer | Adam |
| Loss | Categorical Crossentropy |
| Metric | Accuracy |

**GRU RNN (~1.16M params)**

Same structure, with two GRU layers (150 → 100 units) in place of the LSTM layers.

Both models were trained for up to 100 epochs. Early stopping was initially used but removed after it halted training prematurely (see Results).

# Results

| Model | Epochs | Train Acc | Val Acc | Val Loss |
| :---: | :---: | :---: | :---: | :---: |
| LSTM | 50 | ~0.45 | ~0.05 | ~11.5 |
| LSTM | 100 | 0.67 | 0.05 | 14.05 |
| GRU | 100 | 0.80 | 0.05 | 12.27 |

Example prediction: input `"To be or not to be"` → next word **`hamlet`**.

Observations:
- Accuracy started as low as 3% and climbed steadily on training data.
- Validation loss rose across epochs (LSTM: ~7 → ~8 within the first 13 epochs), indicating overfitting.
- Early stopping (patience=10) stopped training at ~10% accuracy after 11 epochs; it was removed to observe longer-run behavior.
- GRU outperformed LSTM on training accuracy (~80% vs 67%) but performed similarly poorly on validation data.

# How to Run

## Streamlit Apps
- LSTM demo: [https://lstm-rnn-word-prediction.streamlit.app/](https://lstm-rnn-word-prediction.streamlit.app/)
- GRU demo: [https://gru-rnn-word-prediction.streamlit.app/](https://gru-rnn-word-prediction.streamlit.app/)

# Caveats & Next Steps

- **Poor generalization:** Both models fit *Hamlet* well but perform poorly on unseen text (e.g., modern English). Validation accuracy sits around 5% across runs.
- **Overfitting:** Validation loss rises continuously while training loss falls; regularization and a larger, more diverse corpus would help.
- **Single-source corpus:** Training on one play limits vocabulary and style coverage.
- **Next steps:** Add more Shakespeare texts or broader corpora, tune dropout/regularization, and evaluate on held-out modern text before treating predictions as meaningful.
