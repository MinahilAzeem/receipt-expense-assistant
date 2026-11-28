"""Receipt extraction and a small local expense ledger."""
from pathlib import Path
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone
import hashlib
import json
import re
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLUMNS = ['text', 'context', 'x', 'y', 'width', 'height']


def add_context(table):
    if table.empty:
        return table.assign(context=pd.Series(dtype=str))
    parts = []
    for _, receipt in table.groupby('receipt_id', sort=False):
        receipt = receipt.sort_values(['y', 'x']).copy()
        texts = receipt['text'].tolist()
        receipt['context'] = [' '.join(texts[max(0, i-2):i+3]) for i in range(len(texts))]
        parts.append(receipt)
    return pd.concat(parts).loc[table.index]


def extract_amount(text):
    # Keep the same parser used for the reported test result.
    amounts = re.findall(r'(?<!\d)(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}(?!\d)', str(text))
    return amounts[-1].replace(',', '') if amounts else None


def ocr_to_table(output, size, receipt_id):
    width, height = size
    rows = []
    for box, text, confidence in output:
        if not text.strip():
            continue
        xs, ys = zip(*box)
        rows.append(dict(receipt_id=receipt_id, text=text.strip(),
                         x=min(xs)/width, y=min(ys)/height,
                         width=(max(xs)-min(xs))/width,
                         height=(max(ys)-min(ys))/height,
                         ocr_score=float(confidence)))
    return pd.DataFrame(rows)


def predict_fields(table, model):
    if table.empty:
        raise ValueError('No readable text found. Try a clearer, upright receipt.')
    table = add_context(table)
    probabilities = model.predict_proba(table[COLUMNS])
    classes = list(model.named_steps['classifier'].classes_)
    table['predicted'] = model.predict(table[COLUMNS])
    for label in classes:
        table[label + '_score'] = probabilities[:, classes.index(label)]
    table['amount'] = table['text'].apply(extract_amount)
    fields = dict(company='', date='', address='', total='')
    for label in ['company', 'date']:
        candidates = table[table['predicted'] == label]
        if not candidates.empty:
            fields[label] = str(candidates.loc[candidates[label+'_score'].idxmax(), 'text'])
    # Keep the printed date, without the time if a common date format is found.
    match = re.search(r'\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b', fields['date'])
    if match:
        fields['date'] = match.group()
    address = table[table['predicted'] == 'address'].sort_values(['y', 'x'])
    fields['address'] = ' '.join(address['text'].tolist())
    candidates = table[table['amount'].notna()].sort_values('total_score', ascending=False)
    notes = []
    if not candidates.empty:
        fields['total'] = candidates.iloc[0]['amount']
        top = float(candidates.iloc[0]['total_score'])
        if top < .5:
            notes.append('The total has a weak model score. Check it carefully.')
        different = candidates[candidates['amount'] != fields['total']]
        if not different.empty and top - float(different.iloc[0]['total_score']) < .15:
            notes.append('Several different amounts have similar scores. Check the final payable total.')
    else:
        notes.append('No amount with two decimal places was found. Enter the total manually.')
    if any(not fields[k] for k in ['company', 'date']):
        notes.append('Some fields are missing. You can fill them in below.')
    return fields, table, notes


def connect(db_path):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute('''CREATE TABLE IF NOT EXISTS expenses (
        id INTEGER PRIMARY KEY, receipt_hash TEXT UNIQUE, filename TEXT,
        company TEXT, date TEXT, address TEXT, total TEXT, currency TEXT,
        category TEXT, notes TEXT, predicted_json TEXT, saved_at TEXT)''')
    return con


def save_expense(db_path, receipt_hash, filename, fields, predicted):
    try:
        amount = Decimal(str(fields['total']).strip())
    except InvalidOperation:
        raise ValueError('Enter a valid total, for example 33.80.')
    if not amount.is_finite() or amount < 0 or amount != amount.quantize(Decimal('.01')):
        raise ValueError('Total must be non-negative, with at most two decimal places.')
    currency = fields['currency'].strip().upper()
    if not re.fullmatch('[A-Z]{3}', currency):
        raise ValueError('Enter a three-letter currency code, such as MYR or PKR.')
    record = [receipt_hash, filename, fields['company'].strip(), fields['date'].strip(),
              fields['address'].strip(), f'{amount:.2f}', currency, fields['category'],
              fields['notes'], json.dumps(predicted), datetime.now(timezone.utc).isoformat()]
    with connect(db_path) as con:
        con.execute('''INSERT INTO expenses
            (receipt_hash,filename,company,date,address,total,currency,category,notes,predicted_json,saved_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(receipt_hash) DO UPDATE SET
            company=excluded.company,date=excluded.date,address=excluded.address,total=excluded.total,
            currency=excluded.currency,category=excluded.category,notes=excluded.notes,
            predicted_json=excluded.predicted_json,saved_at=excluded.saved_at''', record)


def read_expenses(db_path):
    with connect(db_path) as con:
        return pd.read_sql_query('SELECT * FROM expenses ORDER BY id DESC', con)


def delete_expense(db_path, record_id):
    with connect(db_path) as con:
        con.execute('DELETE FROM expenses WHERE id=?', (int(record_id),))


def export_csv(table):
    # Prevent spreadsheet formulas in user/OCR text from executing when opened.
    safe = table.copy()
    for col in safe.select_dtypes(include=['object', 'string']):
        safe[col] = safe[col].map(lambda v: "'"+v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')) else v)
    return safe.to_csv(index=False).encode('utf-8-sig')
