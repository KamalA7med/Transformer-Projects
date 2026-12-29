# Email Spam Classification
 
Fine-tuning [DistilBERT](https://huggingface.co/distilbert-base-uncased) to classify English emails as **spam** or **ham** (not spam). It reaches **99.15% accuracy** on the test set.
 
- **Notebook:** [DistilBERT_Enron_Spam_Classification.ipynb](DistilBERT_Enron_Spam_Classification.ipynb)
- **Model:** [kamal-ahmed/distilbert-enron-spam](https://huggingface.co/kamal-ahmed/distilbert-enron-spam)
 
## Dataset
 
[SetFit/enron_spam](https://huggingface.co/datasets/SetFit/enron_spam): emails from the Enron-Spam corpus.
 
| Label | Meaning |
|:-----:|:-------:|
| 0 | ham |
| 1 | spam |
 
| Split | Emails |
|-------|-------:|
| Train | 29,716 |
| Validation | 2,000 |
| Test | 2,000 |
 
The validation split is taken from the original training set. The classes are roughly balanced.
 
## Approach
 
1. Load the dataset and create a validation split.
2. Tokenize the `text` column (subject and body), truncated to the model's 512-token limit.
3. Fine-tune `distilbert-base-uncased` with the Hugging Face `Trainer`.
4. Track accuracy, precision, recall and F1.
5. Evaluate on the test set and push the model to the Hugging Face Hub.
 
## Training setup
 
| Setting | Value |
|---------|-------|
| Learning rate | 2e-5 |
| Train batch size | 64 |
| Eval batch size | 32 |
| Epochs | 3 |
| Mixed precision | fp16 |
| Seed | 42 |
| Hardware | Google Colab (T4 GPU) |
 
## Results
 
| Split | Loss | Accuracy | Precision | Recall | F1 |
|-------|:----:|:--------:|:---------:|:------:|:--:|
| Validation | 0.0131 | 0.9965 | 0.9970 | 0.9960 | 0.9965 |
| Test | 0.0415 | 0.9915 | 0.9911 | 0.9921 | 0.9916 |
 
## Usage
 
```bash
pip install transformers torch
```
 
```python
from transformers import pipeline
 
classifier = pipeline("text-classification", model="kamal-ahmed/distilbert-enron-spam")
 
email = "subject: you have won !\nclick here to claim your prize ."
print(classifier(email, truncation=True))
```
 
The model returns `ham` or `spam` with a confidence score.
 
## Limitations
 
- The training emails are old and mostly corporate, so modern spam and phishing may be missed.
- A recent course newsletter from DeepLearning.AI was classified as spam (score 0.94), so promotional or newsletter emails may be flagged.
- English only.
 
