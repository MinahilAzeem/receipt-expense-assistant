"""Run with: python -m streamlit run app.py"""
from pathlib import Path
import hashlib
import io
import json
import threading
from decimal import Decimal
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
from receipt_utils import (ROOT, ocr_to_table, predict_fields, save_expense,
                           read_expenses, delete_expense, export_csv)

st.set_page_config(page_title='Receipt Desk', page_icon='🧾', layout='wide')
st.markdown('''<style>
.block-container {padding-top:2rem; max-width:1300px;}
[data-testid="stMetric"] {background:#edf5f2;border-radius:12px;padding:16px;}
h1,h2,h3 {letter-spacing:-.025em;}
</style>''', unsafe_allow_html=True)
DB = ROOT / 'data' / 'expenses.sqlite3'

@st.cache_resource
def load_classifier():
    return joblib.load(ROOT / 'models' / 'receipt_context_model.joblib')

@st.cache_resource
def load_ocr():
    import easyocr
    folder = ROOT / 'ocr_models'
    missing = [n for n in ['craft_mlt_25k.pth', 'english_g2.pth'] if not (folder/n).exists()]
    if missing:
        raise FileNotFoundError('OCR weights missing: '+', '.join(missing)+'. Copy them into ocr_models first.')
    return easyocr.Reader(['en'], gpu=False, model_storage_directory=str(folder),
                          download_enabled=False), threading.Lock()

st.title('Receipt Desk')
st.caption('Turn printed receipts into reviewed expense records.')
with st.sidebar:
    st.subheader('Receipt-to-Expense Assistant')
    st.write('1. Upload receipts\n\n2. Extract & review\n\n3. Save & export')
    st.caption('Local processing • No API key • Currency is confirmed by you')
    st.divider()
    st.write('Selected model: Context Logistic Regression')
    st.caption('77.2% test total exact match using supplied text. Live OCR performance is not measured by this figure.')

upload_tab, ledger_tab, results_tab, explain_tab = st.tabs(['Scan & review', 'Expense ledger', 'Model results', 'How it works'])
with upload_tab:
    uploads = st.file_uploader('Upload clear printed receipts', type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    if not uploads:
        st.info('Choose a JPG or PNG receipt. You will review all extracted details before saving.')
    else:
        chosen = st.selectbox('Receipt to review', range(len(uploads)), format_func=lambda i: uploads[i].name)
        file = uploads[chosen]
        raw = file.getvalue()
        receipt_hash = hashlib.sha256(raw).hexdigest()
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
            preview, review = st.columns([1, 1.25], gap='large')
            with preview:
                st.image(image, caption=file.name, width='stretch')
            with review:
                st.subheader('Extract, then check')
                if st.button('Extract receipt', type='primary', key='extract_'+receipt_hash):
                    try:
                        with st.spinner('Reading receipt and identifying fields…'):
                            reader, lock = load_ocr()
                            with lock:
                                output = reader.readtext(np.array(image), detail=1, paragraph=False, workers=0)
                            table = ocr_to_table(output, image.size, receipt_hash)
                            fields, predictions, notes = predict_fields(table, load_classifier())
                            st.session_state['scan_'+receipt_hash] = (fields, predictions, notes)
                    except Exception as error:
                        st.error('Extraction failed: '+str(error))
                scan = st.session_state.get('scan_'+receipt_hash)
                if scan:
                    fields, predictions, notes = scan
                    for note in notes:
                        st.warning(note)
                    st.caption('Read the image and correct any mistakes. Category and currency are manual entries.')
                    previous = read_expenses(DB)
                    previous = previous[previous['receipt_hash'] == receipt_hash]
                    defaults = previous.iloc[0].to_dict() if not previous.empty else fields
                    with st.form('review_'+receipt_hash):
                        company = st.text_input('Company / merchant', value=str(defaults.get('company', '')))
                        date = st.text_input('Printed receipt date', value=str(defaults.get('date', '')))
                        address = st.text_area('Address', value=str(defaults.get('address', '')), height=80)
                        a, b = st.columns(2)
                        total = a.text_input('Final total', value=str(defaults.get('total', '')))
                        currency = b.text_input('Currency code (confirm from receipt)', value=str(defaults.get('currency', '')), placeholder='MYR')
                        categories = ['Uncategorised', 'Groceries', 'Meals', 'Transport', 'Office', 'Shopping', 'Other']
                        cat = defaults.get('category', 'Uncategorised')
                        category = st.selectbox('Expense category (manual)', categories, index=categories.index(cat) if cat in categories else 0)
                        user_notes = st.text_input('Your notes', value=str(defaults.get('notes', '')))
                        confirmed = st.checkbox('I checked these details against the receipt.')
                        submitted = st.form_submit_button('Save reviewed expense', type='primary')
                    if submitted:
                        if not confirmed:
                            st.error('Review the receipt and tick the confirmation box first.')
                        else:
                            try:
                                save_expense(DB, receipt_hash, file.name, dict(company=company, date=date,
                                    address=address, total=total, currency=currency, category=category, notes=user_notes), fields)
                                st.success('Saved locally. Re-saving this same image updates its record.')
                            except (ValueError, ArithmeticError) as error:
                                st.error(str(error))
                    with st.expander('See OCR text and model decisions'):
                        st.caption('Scores are model outputs, not guarantees of correctness. Candidate warnings are review heuristics.')
                        st.dataframe(predictions[['text', 'predicted', 'ocr_score', 'total_score', 'amount']], width='stretch')
                        candidates = predictions[predictions['amount'].notna()].sort_values('total_score', ascending=False)
                        st.write('Top total candidates')
                        st.dataframe(candidates[['text', 'amount', 'total_score']].head(5), width='stretch')
                else:
                    st.write('Click Extract receipt to start. OCR runs only when requested.')
        except (OSError, ValueError) as error:
            st.error('Cannot open this image: '+str(error))

with ledger_tab:
    st.subheader('Reviewed expenses')
    ledger = read_expenses(DB)
    st.caption('Records are stored in data/expenses.sqlite3 and survive app restarts. Original images are not saved.')
    if ledger.empty:
        st.info('Save a reviewed receipt to start your expense ledger.')
    else:
        filter_a, filter_b = st.columns(2)
        currencies = ['All'] + sorted(ledger['currency'].unique().tolist())
        curr = filter_a.selectbox('Currency', currencies)
        cats = ['All'] + sorted(ledger['category'].unique().tolist())
        selected_cat = filter_b.selectbox('Category', cats)
        shown = ledger.copy()
        if curr != 'All': shown = shown[shown['currency'] == curr]
        if selected_cat != 'All': shown = shown[shown['category'] == selected_cat]
        st.metric('Receipts in view', len(shown))
        totals = [{'Currency': c, 'Reviewed spending': f'{sum(Decimal(x) for x in g.total):.2f}'} for c,g in shown.groupby('currency')]
        if totals: st.dataframe(pd.DataFrame(totals), hide_index=True, width='stretch')
        st.caption('Different currencies are kept separate; no currency conversion is applied.')
        columns = ['id', 'filename', 'company', 'date', 'total', 'currency', 'category', 'address', 'notes']
        st.dataframe(shown[columns], hide_index=True, width='stretch')
        st.download_button('Download expenses CSV', export_csv(shown[columns]), 'reviewed_expenses.csv', 'text/csv')
        if not shown.empty and shown['currency'].nunique() == 1:
            chart = shown.assign(amount=shown.total.astype(float)).groupby('category')['amount'].sum()
            st.write('Spending by category · '+str(shown.iloc[0]['currency']))
            st.bar_chart(chart)
        with st.expander('Remove a saved record'):
            record = st.selectbox('Record ID', ledger['id'].tolist())
            sure = st.checkbox('Delete this record permanently')
            if st.button('Delete record', disabled=not sure):
                delete_expense(DB, record)
                st.rerun()

with results_tab:
    st.subheader('What we measured')
    st.info('These are field-extraction results using dataset text annotations, not end-to-end OCR accuracy.')
    comparison_path = ROOT/'results/model_comparison.csv'
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        st.dataframe(comparison.round(3), hide_index=True, width='stretch')
        st.bar_chart(comparison.set_index('Model'))
    test_path = ROOT/'results/final_test_total_predictions.csv'
    if test_path.exists():
        tests = pd.read_csv(test_path, dtype={'expected_total':str, 'predicted_total':str})
        correct = tests['correct'].astype(str).str.lower().eq('true')
        a,b,c = st.columns(3)
        a.metric('Test total exact match', f'{correct.mean():.1%}')
        b.metric('Correct receipts', f'{correct.sum()} / {len(tests)}')
        c.metric('Incorrect / unparsed', int((~correct).sum()))
        st.caption('The selected model was frozen before this test. One unparsed expected total remains in the denominator.')
        errors = st.checkbox('Show incorrect test examples only')
        st.dataframe(tests.loc[~correct] if errors else tests, hide_index=True, width='stretch')
    history_path = ROOT/'models/neural_training_history.csv'
    if history_path.exists():
        st.write('PyTorch training history')
        history = pd.read_csv(history_path)
        st.line_chart(history.set_index('epoch'))
    st.caption('Validation: 452 training receipts, 113 validation receipts; 61 receipts excluded for incomplete approximate label alignment. Final test includes all 347 receipts. Similar receipt layouts can make estimates optimistic.')

with explain_tab:
    st.subheader('From paper receipt to an expense record')
    st.markdown('''1. **EasyOCR reads the image.** Its pretrained detector and recognizer return text and bounding boxes.
2. **Prepare the features.** Normalise positions and add two nearby text boxes on each side.
3. **Our trained classifier labels text.** TF-IDF text/context features and scaled positions feed Logistic Regression.
4. **Select a total.** Among parsed amounts, choose the highest total-class score.
5. **You review and save.** Correct fields, confirm currency, choose a category, then export the ledger.''')
    st.write('Why was training fast?')
    st.write('We trained on text features, not image pixels. The PyTorch comparison uses SVD to compress features to 128 values and a small 128 → 64 → 32 → 5 neural network. We did not train EasyOCR from scratch.')
    st.write('Limits to explain in class')
    st.markdown('''- OCR can misread blurred text or split lines differently from the dataset.
- Several receipt amounts look similar; subtotal, item price or cash can be selected incorrectly.
- Company/address/date extraction is implemented, but its end-to-end field accuracy has not been measured.
- The amount parser supports decimal-point amounts with two decimal places.
- This app records reviewed expenses; it does not recalculate item totals or detect fraud.''')
