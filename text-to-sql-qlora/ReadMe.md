# Text-to-SQL with Qwen2.5 and QLoRA
 
Fine-tuning [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) to turn a table schema and an English question into a SQL query, using QLoRA on a single free T4 GPU.
 
## Example
 
**Input**
 
```
Context: CREATE TABLE students (name TEXT, age INT);
 Question: List the names of students older than 20.
 SQL:
```
 
**Expected output** (illustrative)
 
```sql
SELECT name FROM students WHERE age > 20;
```
 
## Results
 
500 test examples:
 
| Model | Execution accuracy | Exact match |
|---|---|---|
| Base model | _to be added_ | _to be added_ |
| Fine-tuned (QLoRA) | 66.6% | 23.0% |
 
- **Execution accuracy:** the query returns the same rows as the reference query on SQLite. Measured on the 302 examples whose reference query runs and returns rows.
- **Exact match:** same text as the reference, ignoring case, extra spaces and a final semicolon.
 
## Dataset
 
[gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql): synthetic English questions, table schemas and SQL queries (Apache 2.0).
 
## Method
 
- Base model loaded in 4-bit with `bitsandbytes`
- LoRA adapter with `peft`
- Training with `SFTTrainer` from `trl`
- Prompt and completion format, so the loss covers only the SQL
 
| Setting | Value |
|---|---|
| LoRA r / alpha | 16 / 32 |
| Target modules | `q_proj`, `v_proj` |
| Learning rate | 2e-4 |
| Batch size / accumulation | 8 / 2 |
 
## How to run
 
1. Open `qwen-qlora-text-to-sql.ipynb` on Kaggle or Colab.
2. Enable a T4 GPU and internet access.
3. Install the libraries:
 
```bash
pip install -r requirements.txt
pip uninstall -y torchao
```
 
4. On Kaggle with two GPUs, run this before importing `torch`:
 
```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
```
 
5. Run the cells in order.
 
## Limitations
 
- Generated queries can be wrong. Review them, and use read-only access on real databases.
- The data is synthetic, and the model was not tested on real databases or Arabic questions.
 
## Future work
 
- Train on more examples
- Target all attention layers
- Use the chat template
- Evaluate on the Spider benchmark
 
