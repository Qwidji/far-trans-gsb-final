"""2x2 order x history-time ablation and extra permutations on the official users.
Usage: python3 ablation_analysis.py RUNS_DIR"""
import json, sys, random, statistics as st, collections
R = sys.argv[1].rstrip('/') + '/'
runs = {'A_time_recency': 'official_latest50', 'S42_time_shuffled': 'official_latest50_shuffle42',
        'S1_time_shuffled': 'official_latest50_shuffle1', 'S2_time_shuffled': 'official_latest50_shuffle2',
        'N_notime_recency': 'official_latest50_notime', 'NS42_notime_shuffled': 'official_latest50_notime_shuffle42'}
score, valid = {}, {}
ctrl = {}
for k, d in runs.items():
    s = {}
    for r in json.load(open(R + d + '/per_user.json')):
        s.setdefault(r['user_id'], {})[r['method']] = r['ndcg_at_10']
    score[k] = {u: v['llmrank'] for u, v in s.items()}
    ctrl = {u: v['candidate_order_first10'] for u, v in s.items()}
    fr = [json.loads(l) for l in open(R + d + '/final_responses.jsonl')]
    valid[k] = {r['user_id'] for r in fr if not r['fallback']}
    c = collections.Counter(r['error'].split(':')[1].strip()[:22] for r in fr if r['fallback'])
    print(f"{k:22s} all={st.mean(score[k].values()):.4f} valid={len(valid[k])} fallbacks={dict(c)}")
users = list(ctrl)
def boot(d, n=10000):
    rng = random.Random(0); m = len(d)
    xs = sorted(st.mean(rng.choices(d, k=m)) for _ in range(n))
    return f"{st.mean(d):+.4f} [{xs[int(.025*n)]:+.4f}, {xs[int(.975*n)]:+.4f}]"
print('control all', round(st.mean(ctrl.values()), 4))
print('shuffle seeds all-user mean', round(st.mean(st.mean(score[k].values()) for k in ('S42_time_shuffled','S1_time_shuffled','S2_time_shuffled')), 4))
common = sorted(set.intersection(*valid.values()))
print('common valid cohort (all six runs):', len(common))
for k in runs: print(f"  {k:22s} common mean={st.mean(score[k][u] for u in common):.4f}")
print('  control                common mean=%.4f' % st.mean(ctrl[u] for u in common))
def diff(a, b, us): return boot([score[a][u] - score[b][u] for u in us])
print('ALL USERS paired:')
print('  remove time, recency order   N - A   ', diff('N_notime_recency', 'A_time_recency', users))
print('  remove time, shuffled order  NS - S42', diff('NS42_notime_shuffled', 'S42_time_shuffled', users))
print('  shuffle, with time           S42 - A ', diff('S42_time_shuffled', 'A_time_recency', users))
print('  shuffle, without time        NS - N  ', diff('NS42_notime_shuffled', 'N_notime_recency', users))
print('  interaction (NS-S42)-(N-A)', boot([(score['NS42_notime_shuffled'][u]-score['S42_time_shuffled'][u])-(score['N_notime_recency'][u]-score['A_time_recency'][u]) for u in users]))
print('COMMON COHORT paired:')
print('  remove time, recency order   N - A   ', diff('N_notime_recency', 'A_time_recency', common))
print('  remove time, shuffled order  NS - S42', diff('NS42_notime_shuffled', 'S42_time_shuffled', common))
print('  shuffle, with time           S42 - A ', diff('S42_time_shuffled', 'A_time_recency', common))
print('  shuffle, without time        NS - N  ', diff('NS42_notime_shuffled', 'N_notime_recency', common))
for k in ('S1_time_shuffled', 'S2_time_shuffled'):
    print(f'  {k} - A', diff(k, 'A_time_recency', common))
print('  A - control', boot([score['A_time_recency'][u] - ctrl[u] for u in common]))
