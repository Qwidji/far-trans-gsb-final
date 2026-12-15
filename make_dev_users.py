#!/usr/bin/env python3
"""Build a development user list with the official selection rule at an earlier cutoff.

Rule (copied from the GSB protocol): as-of customer profile; at least one eligible Buy
in [selection_start, cutoff); at least three distinct eligible Buy ISINs in
[cutoff, cutoff + horizon). Order: sha256('42:' + id). Run with the official cutoff
(2021-09-01, start 2021-06-01) to check it reproduces users.txt.
"""
import argparse, hashlib, importlib.util
from collections import defaultdict
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--starter-dir', type=Path, required=True)
p.add_argument('--data-dir', type=Path, required=True)
p.add_argument('--cutoff', required=True)
p.add_argument('--selection-start', required=True)
p.add_argument('--horizon-days', type=int, default=60)
p.add_argument('--max-users', type=int, default=0)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()

spec = importlib.util.spec_from_file_location('starter', a.starter_dir / 'starter.py')
st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
assets, profiles, history, truth, end, _ = st.load_data(a.data_dir, a.cutoff, a.horizon_days)
events = st.scan_recent_events(a.data_dir, a.cutoff, assets)
recent_buyers = {uid for uid, ev in events.items()
                 if any(k == 'Buy' and t >= a.selection_start for t, _, k in ev)}
users = [u for u in profiles if u in recent_buyers and len(truth.get(u, ())) >= 3]
users.sort(key=lambda u: (hashlib.sha256(('42:' + u).encode()).hexdigest(), u))
if a.max_users:
    users = users[:a.max_users]
a.out.write_text(''.join(u + '\n' for u in users))
print(f'{len(users)} users -> {a.out}  (cutoff {a.cutoff}, eval end {end})')
