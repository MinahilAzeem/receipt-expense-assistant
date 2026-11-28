# Receipt Desk — Receipt-to-Expense Assistant

Convert printed receipt images into reviewed expense records. Upload one or several JPG/PNG receipts, extract text and fields, correct the details, confirm the currency, assign a category, and save to a local SQLite ledger. Filter records and export CSV. Exact same image bytes update one existing record; different photos of the same receipt are not automatically deduplicated.

## Run on Windows

The saved classifier uses **scikit-learn 1.6.1**. Use Python **3.11, 3.12 or 3.13** in a separate project environment; scikit-learn 1.6.1 does not offer a Python 3.15 Windows wheel. The supplied Colab notebook ran on Python 3.13. Do not change your other course environments. If Python 3.15 is a mandatory submission requirement, this frozen-model dependency setup needs to be discussed or the model retrained and re-evaluated with a compatible newer stack.

Open this extracted folder in VS Code, then PowerShell:

```powershell
py -0p
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --timeout 120 --retries 5
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use `py -3.13` instead of `py -3.11` if that is the installed compatible version. Calling the environment's executable directly avoids activation-policy issues. Open the localhost URL printed in the terminal. Setup downloads packages and needs internet. After setup, the included OCR weights allow image extraction offline; no API key is used.

## Files included

- `app.py`: Streamlit interface, review form, ledger, results, explanation.
- `receipt_utils.py`: matching training context features, predictions, amount parser, SQLite persistence and CSV export.
- `models/receipt_context_model.joblib`: selected fitted feature pipeline and classifier.
- `models/receipt_neural_best.pt`, `neural_preprocessing.joblib`, `neural_config.json`: saved PyTorch comparison.
- `ocr_models/english_g2.pth`, `craft_mlt_25k.pth`: pretrained EasyOCR weights, bundled for offline use.
- `results/`: original validation/test predictions and OCR sample output.
- `notebooks/Receipt_Project.ipynb`: training notebook, with extraction syntax/encoding fixes.
- `docs/`: presentation and code guide.
- `data/expenses.sqlite3`: created on first run; stores reviewed records locally, not in Git.

## Experiment

Dataset: [SROIE v2 on Kaggle](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2). Download the dataset separately and follow its applicable use terms. Original dataset is not bundled. Receipt JSON fields are approximately aligned to text boxes to create five line classes: company, address, date, total, other. Alignment is noisy; repeated identical amounts can be assigned to the wrong physical text box.

626 training receipts were processed; 61 receipts lacking all four approximate field matches were excluded. The remaining receipts were split by receipt ID into **452 train and 113 validation**. Fit TF-IDF and position scaling on training only. Compare a balanced Logistic Regression against a PyTorch MLP using training-fitted SVD-128 features. The MLP is 128 → 64 → 32 → 5, trained for 15 epochs. EasyOCR was **not** trained from scratch.

| Model | Validation line Macro F1 | Validation receipt total exact match |
|---|---:|---:|
| Context Logistic Regression | 0.809 | 82.3% |
| PyTorch MLP | 0.803 | 73.5% |

Selected Logistic Regression using validation results, then evaluated it on **all 347 separate test receipts**. Correct totals: **268/347 = 77.2%**. One unparsed expected total remains in the denominator. These figures use **supplied text annotations**, not OCR output from images. The notebook's one uploaded-image example predicted 33.80 and matched the expected value; this is a demonstration, not an end-to-end benchmark. Similar layouts across receipts and filtered validation can make results optimistic. Do not tune against the final test and keep calling it untouched.

## How predictions become expenses

EasyOCR supplies text boxes → normalised box coordinates → nearby text context (two boxes before/after) → trained text classifier → select highest total-class score among parsed amounts → user reviews fields → SQLite ledger → CSV.

Company/date use the highest-score box predicted in that class; address joins boxes predicted as address. End-to-end accuracy of those fields is not evaluated. Currency and expense category are **manual**. No currency conversion; spending sums are grouped by currency. Model scores are uncalibrated. The review warnings are heuristics, not calibrated uncertainty. Parser supports two-decimal amounts with a decimal point, not every international format. There is no tax reconciliation, item-sum verification or fraud detection.

## Quick demo

1. Upload a clear receipt and click **Extract receipt**.
2. Show the image next to the proposed fields.
3. Expand OCR/model decisions and explain competing total amounts.
4. Correct an entry, confirm its currency, choose a category and tick review.
5. Save, switch to Expense ledger and download CSV.
6. Open Model results and explain why Logistic Regression was selected.

Records survive app restart. Keep `data/` backed up to preserve your ledger. Review drafts and uploaded images are session-only. OCR weights are excluded from Git; users cloning the repository must copy the two files from their EasyOCR cache or generate them once with `easyocr.Reader(['en'], model_storage_directory='ocr_models', gpu=False)` while online.

## GitHub

Create an empty repository named `receipt-expense-assistant` in your GitHub account. From this folder:

```powershell
git init
git add .
git commit -m "Build receipt extraction and reviewed expense ledger"
git branch -M main
git remote add origin https://github.com/MinahilAzeem/receipt-expense-assistant.git
git push -u origin main
```

The ignore file keeps private expense records, virtual environment, and large OCR weights out of the repository. Include the supplied trained field models and results. Do not upload personal receipts or expense records without checking their contents.
