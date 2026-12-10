# Harry Potter GPT from Scratch
 
A character-level, decoder-only Transformer language model, implemented from scratch in PyTorch and trained on the full text of the seven *Harry Potter* books. The model has **~19M parameters** and learns to generate text in the style of the series one character at a time.
 
Every component is written by hand, without `nn.Transformer` or any pretrained weights: embeddings, sinusoidal positional encoding, layer normalization, causal multi-head self-attention, feed-forward blocks and residual connections.
 
> **Note:** The *Harry Potter* books are copyrighted by J.K. Rowling, so the training text is **not** included in this repository. You need your own legally obtained copy to reproduce the results.
 
---
 
## Table of Contents
 
- [Sample Output](#sample-output)
- [Results](#results)
- [Model Architecture](#model-architecture)
- [Hyperparameters](#hyperparameters)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Training](#training)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Acknowledgements](#acknowledgements)
 
---
 
## Sample Output
 
Prompt: `"harry met ron "`. Temperature: `0.8`.
 
```text
harry met ron into the passage and began to keep his head and then he did not
see him. "you're out of the lake," said harry. "got out of the marble side of
magic and dear." he started at the overhead. "she's told you," said harry
through a door nervously. "he said," said parvati ron, moving his gazing at
harry, "maybe they see?" "hermione," said harry, still brightly glancing at
harry, looking down to his shoulder and flew out of his cheek. "where's these
weeks of being to find out a questions alone — " "so,"
```
 
Working purely at the character level, the model learned to:
 
- spell English words correctly
- format dialogue, including quotation marks, speaker attributions such as `said harry`, and em-dashes for interrupted speech
- use the series' characters, places and vocabulary
- write grammar that holds together over short spans
 
---
 
## Results
 
| Metric | Train | Validation |
|---|---|---|
| Cross-entropy loss (nats/char) | **1.0604** | **1.1046** |
| Perplexity (per character) | 2.89 | 3.02 |
| Bits per character | 1.53 | 1.59 |
 
### Loss progression
 
| Step | Train Loss | Val Loss |
|---:|---:|---:|
| 0 | 4.0266 | 4.0244 |
| 500 | 1.6310 | 1.6253 |
| 1000 | 1.3278 | 1.3474 |
| 1500 | 1.2262 | 1.2457 |
| 2000 | 1.1610 | 1.1928 |
| 2500 | 1.1315 | 1.1636 |
| 3000 | 1.1061 | 1.1414 |
| 3500 | 1.0871 | 1.1271 |
| 4000 | 1.0754 | 1.1179 |
| 4500 | 1.0653 | 1.1123 |
| 4999 | **1.0604** | **1.1046** |
 
Validation loss falls steadily through all 5,000 iterations. Train and validation loss end only about 0.04 apart, so there is no significant overfitting, thanks to the high dropout (0.3) and weight decay.
 
---
 
## Model Architecture
 
A GPT-style decoder-only Transformer with **pre-layer normalization**:
 
```text
Input characters
      │
      ▼
Token Embedding (48 → 512)
      │
      ▼
Sinusoidal Positional Encoding + Dropout
      │
      ▼
┌──────────────────────────────────────┐
│  Decoder Block  × 6                  │
│                                      │
│  x = x + Dropout(MHA(LayerNorm(x)))  │  ← causal masked, 8 heads
│  x = x + Dropout(FFN(LayerNorm(x)))  │  ← 512 → 2048 → 512, ReLU
└──────────────────────────────────────┘
      │
      ▼
Final LayerNorm
      │
      ▼
Linear Projection (512 → 48)
      │
      ▼
Next-character logits
```
 
### Components
 
| Component | Implementation |
|---|---|
| `InputEmbeddings` | Learned lookup table, `nn.Embedding(vocab_size, d_model)` |
| `PositionalEncoding` | Fixed sinusoidal encoding (Vaswani et al., 2017), followed by dropout |
| `LayerNormalization` | Custom layer norm with learnable scale (`alpha`) and shift (`bias`) |
| `MultiHeadAttentionBlock` | Scaled dot-product attention with a lower-triangular causal mask and attention dropout |
| `FeedForwardBlock` | Two linear layers with ReLU activation and dropout in between |
| `ResidualConnection` | Pre-norm residual: `x + Dropout(sublayer(Norm(x)))` |
| `ProjectionLayer` | Linear map from hidden states to vocabulary logits |
 
**Total parameters: 18,964,528 (~19.0M)**
 
---
 
## Hyperparameters
 
| Hyperparameter | Value |
|---|---|
| Layers (`N`) | 6 |
| Attention heads (`n_heads`) | 8 |
| Model dimension (`d_model`) | 512 |
| Head dimension (`d_k`) | 64 |
| Feed-forward dimension (`d_ff`) | 2048 |
| Context length (`block_size`) | 256 characters |
| Vocabulary size | 48 characters |
| Batch size | 128 |
| Dropout | 0.3 |
| Training iterations | 5,000 |
| Tokens seen per iteration | 32,768 |
| Total tokens seen | ~164M (~27.6 epochs) |
| Optimizer | AdamW (β₁ = 0.9, β₂ = 0.99) |
| Weight decay | 0.1 |
| Peak learning rate | 6e-4 |
| Minimum learning rate | 6e-5 |
| LR schedule | Linear warmup (200 iters) followed by cosine decay |
| Loss function | Cross-entropy |
| Random seed | 42 |
 
---
 
## Dataset & Preprocessing
 
| Property | Value |
|---|---|
| Source | *Harry Potter* books 1–7 (plain text) |
| Total characters (after cleaning) | 6,249,135 |
| Vocabulary | 48 unique characters |
| Train split | 5,936,678 characters (95%) |
| Validation split | 312,457 characters (5%) |
 
### Cleaning pipeline
 
1. **Lowercasing:** all text is converted to lowercase to shrink the vocabulary.
2. **Header removal:** repeated page headers such as `Page | 12 Harry Potter and the ... - J.K. Rowling` are stripped with a regex.
3. **Character filtering:** digits `1–9` and noise symbols (`• ■ □ % \ / ~ |`) are removed.
4. **Whitespace normalization:** runs of whitespace and newlines are collapsed into single spaces.
 
### Tokenization
 
Character-level tokenization: each unique character maps to an integer ID through `stoi` / `itos` lookup tables.
 
```python
encode("hi , i am kamal")
# [24, 25, 0, 8, 0, 25, 0, 17, 29, 0, 27, 17, 29, 17, 28]
```
 
---
 
## Training
 
- Each step samples a random batch of 128 sequences of 256 characters from the training split. The targets are the same sequences shifted by one character.
- The learning rate is set manually every step: linear warmup for the first 200 iterations, then cosine decay from `6e-4` down to `6e-5`.
- Train and validation loss are estimated every 500 iterations, each averaged over 50 batches, with dropout disabled.
- Training runs on a CUDA GPU when one is available and falls back to CPU otherwise.
 
### Text generation
 
Generation is autoregressive with temperature-scaled multinomial sampling. The context is cropped to the last 256 characters at every step.
 
```python
user_input = "harry met ron "
context = torch.tensor([encode(user_input)], dtype=torch.long, device=device)
out = generate(model, context, max_new_tokens=500, temperature=0.8)
print(decode(out[0].tolist()))
```
 
Lower temperatures (for example 0.6) give safer, more repetitive text. Higher temperatures (for example 1.0 and above) give more varied but less coherent text.
 
---
 
## Getting Started
 
### Requirements
 
- Python 3.9+
- PyTorch
- tqdm
- matplotlib
 
```bash
pip install torch tqdm matplotlib
```
 
### Setup
 
1. Clone the repository:
 
   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```
 
2. Put the seven books as plain-text files in a folder named `Harry_Potter_books1-7/`:
 
   ```text
   Harry_Potter_books1-7/
   ├── Book1.txt
   ├── Book2.txt
   ├── ...
   └── Book7.txt
   ```
 
3. Open the notebook and run all cells:
 
   ```bash
   jupyter notebook Harry_Potter_GPT_from_Scratch_.ipynb
   ```
 
   The notebook also runs on Google Colab: upload the book folder and choose a GPU runtime.
 
---
 
## Project Structure
 
```text
.
├── Harry_Potter_GPT_from_Scratch_.ipynb   # Full pipeline: data → model → training → generation
├── Harry_Potter_books1-7/                 # Training text (not included)
└── README.md
```
 
### Notebook sections
 
1. **Setup & Imports**: libraries, random seed and hyperparameters
2. **Data Loading & Preprocessing**: reading and cleaning the corpus
3. **Character-Level Tokenization**: vocabulary, encoder and decoder
4. **Train / Validation Split**: 95 / 5 split and batch sampling
5. **Model Architecture**: every Transformer component, built from scratch
6. **Training**: AdamW, warmup plus cosine LR schedule, loss tracking
7. **Evaluation**: train and validation loss curves
8. **Text Generation**: autoregressive sampling with temperature
 
---
 
## Acknowledgements
 
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017), the original Transformer architecture
- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and *Let's build GPT* lecture, which inspired the training setup
- *Harry Potter* by J.K. Rowling, used here for personal, non-commercial educational purposes only

 
