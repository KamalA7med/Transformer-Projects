# Dialogue Summarization with T5-Base and LoRA (SAMSum)
 
Fine-tuning [`google-t5/t5-base`](https://huggingface.co/google-t5/t5-base) to summarize chat-style dialogues, using LoRA (Low-Rank Adaptation) through Hugging Face PEFT.
 
**Notebook:** `t5-base-lora-samsum-summarization.ipynb`
 
## Results
 
Test set (819 examples):
 
| Metric | Score |
|---|---|
| Loss | 1.4057 |
| ROUGE-1 | 0.4774 |
| ROUGE-2 | 0.2333 |
| ROUGE-L | 0.3930 |
| ROUGE-Lsum | 0.3931 |
| BLEU | 0.1709 |
 
These scores come from greedy decoding (`num_beams=1`) with a maximum length of 64.
 
## Dataset
 
[`knkarthick/samsum`](https://huggingface.co/datasets/knkarthick/samsum): messenger-style conversations with human-written summaries.
 
| Split | Examples |
|---|---|
| Train | 14,731 |
| Validation | 818 |
| Test | 819 |
 
SAMSum is released under CC BY-NC-ND 4.0, which restricts commercial use.
 
## Model and Training Configuration
 
**LoRA**
 
| Setting | Value |
|---|---|
| Rank (`r`) | 32 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| Target modules | `q`, `v` |
| Trainable parameters | 3,538,944 of 226,442,496 (1.56%) |
 
**Training**
 
| Setting | Value |
|---|---|
| Learning rate | 1e-3 |
| Batch size per device | 4 |
| Gradient accumulation steps | 4 |
| Gradient checkpointing | Enabled |
| Mixed precision (`fp16`) | Disabled |
| Epochs | 1 in the code (see [Known Issues](#known-issues)) |
| Best model selected by | ROUGE-L |
| Seed | 42 |
 
The saved training output shows 3 epochs, 1,383 steps and a runtime of about 81 minutes.
 
## Requirements
 
- Python 3.13 (version used in the saved run)
- A CUDA GPU
- Main packages:
 
| Package | Version used |
|---|---|
| `torch` | 2.11.0 |
| `transformers` | 5.20.2 |
| `datasets` | 4.8.5 |
| `peft` | 0.21.2 |
| `evaluate` | 0.4.6 |
| `numpy` | 2.1.3 |
| `pandas` | 2.3.3 |
 
```bash
pip install torch transformers datasets evaluate peft rouge_score numpy pandas matplotlib huggingface_hub
```
 
The notebook also uninstalls `torchao` before importing the libraries.
 
## How to Run
 
The notebook is written for **Kaggle**.
 
1. Upload the notebook to Kaggle.
2. Enable a GPU accelerator and internet access.
3. Add a Kaggle secret named `HF_token` containing a Hugging Face token with write access.
4. In the training and upload cells, set your own output repository (see [Known Issues](#known-issues)).
5. Run all cells.
 
To run it elsewhere, replace the first cell (`kaggle_secrets`) with:
 
```python
from huggingface_hub import login
login()
```
 
## Notebook Structure
 
1. Environment setup
2. Dataset loading and exploration
3. Preprocessing and tokenization (inputs are prefixed with `summarize: `)
4. Zero-shot baseline on validation samples
5. LoRA setup
6. Training and evaluation with ROUGE and BLEU
7. Loss and metric plots, test evaluation and upload to the Hub
8. Loading the saved adapter and running inference
9. Analysis of the results
 
## Inference
 
```python
import torch
from transformers import AutoTokenizer
from peft import AutoPeftModelForSeq2SeqLM
 
repo = "kamal-ahmed/t5-base-samsum-lora"
device = "cuda" if torch.cuda.is_available() else "cpu"
 
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoPeftModelForSeq2SeqLM.from_pretrained(repo).to(device)
model.eval()
 
dialogue = """Eva: i think i'm allergic to my roommate's cat
Maria: why?
Eva: i'm itchy all the time :-(
Maria: you should try an antihistamine
Eva: i'll give it a try"""
 
inputs = tokenizer("summarize: " + dialogue, return_tensors="pt", truncation=True).to(device)
output = model.generate(**inputs, max_new_tokens=128, num_beams=4)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```
 
## Limitations
 
- **Factual errors:** the model can state things the dialogue does not say. In one test sample, a character asks whether insurance covers hospital costs, and the model reports that it does.
- **Humor and implied meaning:** it may repeat a joke literally instead of describing it.
- **Baseline comparison:** the zero-shot baseline is qualitative only, with no metrics. Its outputs were also cut off by the default generation length of 21, so it is not a like-for-like comparison.
 
## Known Issues
 
- **Epoch count:** the code sets `num_train_epochs=1`, but the saved output reports 3 epochs. The reported results therefore appear to come from a 3-epoch run. Set it to `3` to match.
- **Repository name:** `trainer.push_to_hub()` uploaded to `kamal-ahmed/Model`, while the inference cell loads `kamal-ahmed/t5-base-samsum-lora`. Check that the second repository holds the intended adapter, or set `hub_model_id` in the training arguments so both match.
 
