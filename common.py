from pathlib import Path
import csv
import io
import json
import zipfile
import hashlib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'matched_prompt_research_data.zip'
RESULTS = ROOT / 'results'
ARMS = ['base', 'control', 'hack', 'prompted', 'mixed']
PREFIXES = (16, 32, 64)

def read_data(name):
    with zipfile.ZipFile(DATA) as archive:
        with io.TextIOWrapper(archive.open(name), encoding='utf-8-sig') as stream:
            if name.endswith('.jsonl'):
                return [json.loads(line) for line in stream]
            return list(csv.DictReader(stream))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f'Empty table: {path}')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()

def select(rows, n):
    return sorted(rows, key=lambda r: fingerprint(r.get('prompt_id', r.get('id'))))[:n]
