# Code walkthrough

Read `receipt_utils.py` first, then `app.py`, then the notebook.

| Function | What / why |
|---|---|
| `ocr_to_table` | Converts OCR polygons into text and normalised position features, matching training inputs. |
| `add_context` | Sorts boxes by vertical then horizontal position; adds two neighbouring boxes on either side. Preserves input index. |
| `predict_fields` | Runs the fitted pipeline, assigns classes, gathers fields and ranks total amounts. |
| `extract_amount` | Finds decimal-point amounts with exactly two decimals. Same parser as evaluation. |
| `save_expense` | Validates total/currency; parameterised SQLite insert/update; same image SHA256 avoids repeat imports. |
| `read_expenses` | Loads saved records after app restart. |
| `export_csv` | Encodes reviewed records as CSV; escapes formula-like text for spreadsheet use. |
| `load_classifier` | Caches the saved model so widget changes do not reload it. |
| `load_ocr` | Loads local pretrained weights, downloads disabled; a lock protects concurrent OCR calls. |

`st.session_state` remembers each extraction during the browser session. A form batches edits until Save. SQLite keeps reviewed records after closing the app. Hashing identifies identical image bytes, not all photos of the same paper receipt.

## Training notebook sequence
Drive mount / ZIP extraction → inspect dataset → read text boxes → approximate labels → receipt split → initial baseline → diagnose class imbalance → context features → Logistic Regression → total candidate ranking → PyTorch MLP comparison → frozen-model final test → actual OCR example → save files.

## Important distinctions
- `fit`: learns from training. `predict`: uses learned parameters.
- TF-IDF is numerical text representation, not OCR.
- SVD compresses sparse text features for a small dense network.
- Cross entropy measures classification error; Adam updates neural weights.
- Validation selects the model. Test reports its later performance.
- SQLite ledger is application functionality, not machine learning.
