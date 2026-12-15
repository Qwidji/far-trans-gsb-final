#!/usr/bin/env python3
"""Copy one method's rows from a multi-method predictions.csv into a submission file."""
import argparse, csv
p = argparse.ArgumentParser()
p.add_argument('--predictions', required=True)
p.add_argument('--method', default='llmrank')
p.add_argument('--out', required=True)
a = p.parse_args()
with open(a.predictions, newline='') as f:
    rows = [r for r in csv.DictReader(f) if r['method'] == a.method]
with open(a.out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['method', 'user_id', 'rank', 'ISIN'])
    w.writerows([r['method'], r['user_id'], r['rank'], r['ISIN']] for r in rows)
print(f'{len(rows)} rows ({a.method}) -> {a.out}')
