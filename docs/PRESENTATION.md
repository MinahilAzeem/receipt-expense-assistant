# Five-minute presentation

**Opening (30 seconds)**
“Entering receipt details into spreadsheets is repetitive. My project reads printed receipts and converts them into editable expense records. I keep a review step because OCR and amount selection can make mistakes.”

**Data (45 seconds)**
“I used SROIE, which contains real scanned receipts, text boxes and four annotated fields. I created five text-box classes: company, address, date, total and other. I split by receipt, not random text lines, so boxes from one receipt cannot appear in both training and validation.”

**Models (45 seconds)**
“I trained Logistic Regression with text, neighbouring text and position features. I also trained a small PyTorch network on compressed features. OCR is a separate pretrained component. Training was quick because my classifiers learned from text features, not high-resolution image pixels.”

**Results (45 seconds)**
“Logistic Regression achieved 0.809 validation Macro F1 and 82.3% receipt total exact match. The neural network achieved 0.803 and 73.5%. I selected Logistic Regression, then tested it on all 347 test receipts: 268 correct totals, or 77.2%, using supplied text. This is not end-to-end OCR accuracy.”

**Live demo (90 seconds)**
Upload a receipt → Extract → show competing total candidates → correct fields → choose currency/category → confirm review → save → expense ledger → CSV → results tab.

**Closing (25 seconds)**
“The output is a reviewed expense ledger. The next improvement would be measuring end-to-end OCR extraction on a fixed image set and adding better relationships between total labels and amounts.”

# Teacher questions

- **What did you train?** A text-box field classifier: Logistic Regression and a PyTorch MLP. Not the OCR recogniser.
- **Why not CNN?** Our supervised inputs are text and layout features. A CNN would learn visual patterns from pixels; EasyOCR already provides recognition.
- **Why did DL lose?** This small MLP and compressed representation performed worse on validation. This does not mean all deep-learning approaches are worse.
- **Why Macro F1?** Other dominates the dataset. Macro F1 gives each class equal weight, exposing weak total classification.
- **Why can line F1 be low but total match higher?** Receipt total selection ranks amount candidates. It needs one correct value per receipt, unlike classification of every box.
- **Forward/backward?** Forward produces logits; loss compares them to labels; backward computes gradients; optimizer updates weights.
- **Why no softmax before CrossEntropyLoss?** It receives raw logits and handles the needed transformation internally. We use softmax for inference scores.
- **How is spending calculated?** Sum user-reviewed receipt totals, separately by currency. Category is manually assigned.
- **What is excluded?** 61 training receipts without complete approximate label alignment, not a hidden test set.
- **What remains uncertain?** OCR error, weak company alignment, repeated amounts, similar layouts, and unevaluated end-to-end field extraction.

# Roman Urdu reminder

Photo ko EasyOCR parhta hai. Hamara model us text ka role pehchanta hai. User verify karta hai. Phir expense record save hota hai. 77.2% wala result supplied text par hai; image OCR accuracy nahi.
