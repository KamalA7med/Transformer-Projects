# Harry Potter GPT from Scratch

A character-level, decoder-only Transformer language model, implemented from scratch in PyTorch and trained on the full text of the seven *Harry Potter* books. The model has **~19M parameters**, reads a **512-character context window**, and generates text in the style of the series one character at a time.

Every component is written by hand, without `nn.Transformer` or any pretrained weights: embeddings, sinusoidal positional encoding, layer normalization, causal multi-head self-attention, feed-forward blocks and residual connections.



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

Prompt: `"harry looked at ron and hermione, who were standing by the fire. "`

```text
harry looked at ron and hermione, who were standing by the fire. “oh yeah,
okay,” harry said angelina. “you’ll like it. i’ve been asking me to tell him
that.” “if you are going to join him at all,” said ron. “you won’t make him in
the world, harry, an’ you were the sound of sight.” “you don’t think that’s
so,” said harry, looking at her little shock. “i’m going to be able to stay up
for your mum and stuff at the weird — ” “okay,” said hermione, pressing her
keeper. “excellent to your mother and don’t be interested with spells to past
him out of rage — ” “well, i don’t worry about it,” said harry calmly. “i
don’t know why that will not make sure you is my last year at that,” said ron.
“i was coming from now.” “sirius is not a good first to the holidays.” “no,”
said harry fervently, “i know you’re a bit of the back of the chamber with
percy!” the crowd looked at hermione nervously. “so you think it would get her
head and goyle, i was at the country. ...” said harry, returning to more than
hermione with the world.
```

Working purely at the character level, the model learned to:

- spell English words correctly, including contractions and Hagrid-style dialect (`an’`)
- format long stretches of dialogue: curly quotation marks, speaker attributions such as `said harry` and `said ron`, and em-dashes for interrupted speech
- vary the speech verbs and adverbs the way the books do (`said harry calmly`, `said harry fervently`, `looked at hermione nervously`)
- use the series' characters and places: Hermione, Ron, Sirius, Percy, Angelina, Goyle, the chamber
- keep the conversation going between several speakers over a few hundred characters

It does not yet follow a plot. Individual sentences read like the books, but meaning drifts from one sentence to the next, which is expected for a ~19M-parameter character-level model.

---

## Results

| Metric | Train | Validation |
|---|---|---|
| Cross-entropy loss (nats/char) | `<fill in>` | `<fill in>` |
| Bits per character | `<fill in>` | `<fill in>` |

### Effect of a longer context

This model is the second iteration of the project. The architecture and parameter count are unchanged, and the only major difference is the context length (plus early stopping and best-checkpoint saving).

| | Baseline | This model |
|---|---|---|
| Context length (`block_size`) | 256 | **512** |
| Batch size | 128 | 32 |
| Characters per step | 32,768 | 16,384 |
| Iterations | 5,000 | up to 10,000 |
| Early stopping | No | Yes |
| Final train loss | 1.0604 | `<fill in>` |
| Final validation loss | 1.1046 | `<fill in>` |
| Final validation bits/char | 1.59 | `<fill in>` |

The baseline's final losses were measured with the 256-character context. Losses at different context lengths are not strictly comparable, because a longer context gives the model more to condition on and lowers the loss on its own.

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

**Total parameters: 18,964,528 (~19.0M).** The positional encoding is a fixed buffer, so doubling the context length adds no parameters.

---

## Hyperparameters

| Hyperparameter | Value |
|---|---|
| Layers (`N`) | 6 |
| Attention heads (`n_heads`) | 8 |
| Model dimension (`d_model`) | 512 |
| Head dimension (`d_k`) | 64 |
| Feed-forward dimension (`d_ff`) | 2048 |
| Context length (`block_size`) | **512 characters** |
| Vocabulary size | 48 characters |
| Batch size | 32 |
| Dropout | 0.3 |
| Max training iterations | 10,000 |
| Characters per iteration | 16,384 |
| Max characters seen | ~164M (~27.6 epochs) |
| Optimizer | AdamW (β₁ = 0.9, β₂ = 0.99) |
| Weight decay | 0.1 |
| Peak learning rate | 6e-4 |
| Minimum learning rate | 6e-5 |
| LR schedule | Linear warmup (200 iters) followed by cosine decay |
| Evaluation | Every 500 iterations, averaged over 50 batches |
| Early stopping | Patience of 4 evaluations, minimum improvement 0.002 |
| Loss function | Cross-entropy |
| Random seed | 42 |
| Hardware | `<fill in>` (e.g. Google Colab T4) |
| Training time | `<fill in>` |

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

Character-level tokenization: each unique character maps to an integer ID through `stoi` / `itos` lookup tables. Prompts must be lowercase and use only characters from this vocabulary.

```python
encode("hi , i am kamal")
# [24, 25, 0, 8, 0, 25, 0, 17, 29, 0, 27, 17, 29, 17, 28]
```

---

## Training

- Each step samples a random batch of 32 sequences of 512 characters from the training split. The targets are the same sequences shifted by one character.
- The learning rate is set manually every step: linear warmup for the first 200 iterations, then cosine decay from `6e-4` down to `6e-5`.
- Train and validation loss are estimated every 500 iterations, each averaged over 50 batches, with dropout disabled.
- **Early stopping:** if validation loss fails to improve by at least 0.002 for 4 evaluations in a row, training stops, which guards against overfitting.
- **Best checkpoint:** the weights with the lowest validation loss are saved to disk and restored at the end of training, so the final model is the best one rather than the last one.
- Training runs on a CUDA GPU when one is available and falls back to CPU otherwise.

### Memory considerations

The attention scores are computed explicitly, so memory grows with `batch_size × block_size²`. Going from 256 to 512 characters of context quadruples the size of the attention matrices, so the batch size was reduced from 128 to 32 to fit on a 15 GB GPU.

### Text generation

Generation is autoregressive with temperature-scaled multinomial sampling. The context is cropped to the last 512 characters at every step.

```python
user_input = "harry looked at ron and hermione, who were standing by the fire. "
context = torch.tensor([encode(user_input)], dtype=torch.long, device=device)
out = generate(model, context, max_new_tokens=1000, temperature=0.8)
print(decode(out[0].tolist()))
```

Lower temperatures (for example 0.6) give safer, more repetitive text. Higher temperatures (for example 1.0 and above) give more varied but less coherent text.

### Loading saved weights

```python
model = BigramLanguageModel(N, n_heads, d_model, len(chars), block_size, d_ff, dropout)
model.load_state_dict(torch.load("Model/best_model.pt", map_location=device))
model.to(device).eval()
```

The vocabulary (`stoi` / `itos`) must match the one used in training.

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
├── Model/
│   └── best_model.pt                      # Best checkpoint by validation loss
└── README.md
```

### Notebook sections

1. **Setup & Imports**: libraries, random seed and hyperparameters
2. **Data Loading & Preprocessing**: reading and cleaning the corpus
3. **Character-Level Tokenization**: vocabulary, encoder and decoder
4. **Train / Validation Split**: 95 / 5 split and batch sampling
5. **Model Architecture**: every Transformer component, built from scratch
6. **Training**: AdamW, warmup plus cosine LR schedule, early stopping, best-checkpoint saving
7. **Evaluation**: train and validation loss curves
8. **Text Generation**: autoregressive sampling with temperature

---

## Acknowledgements

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017), the original Transformer architecture
- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and *Let's build GPT* lecture, which inspired the training setup
- *Harry Potter* by J.K. Rowling, used here for personal, non-commercial educational purposes only
