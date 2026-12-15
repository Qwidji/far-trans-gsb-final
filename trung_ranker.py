#!/usr/bin/env python3
"""LLM reranker over a Latest-buy candidate pool (Bui Duc Trung, LLM4Rec GSB final).

Put this file in far_trans_llm_baselines/ next to ranker.py. It reuses the course
ranker unchanged (prompt, parser, validation, fallback, logging); the only change is
the candidate pool:
  --pool cbf      course default: CBF top-N
  --pool latest   every eligible asset the user BOUGHT before the cutoff, newest first
                  (ISIN tie-break), then popularity fill to N. Its first 10 equal the
                  official latest_buy baseline, so the matched control is Latest buy.
"""
import json
import data_adapter
import ranker


def latest_pool(context, events, pop, n):
    allowed = set(context['eligible_asset_ids'])
    last = {}
    for ts, isin, kind in events:
        if kind == 'Buy' and isin in allowed and ts > last.get(isin, ''):
            last[isin] = ts
    from datetime import date
    prefix = sorted(last, key=lambda i: (-date.fromisoformat(last[i]).toordinal(), i))
    pool, seen = prefix[:n], set(prefix[:n])
    for isin in sorted(allowed, key=lambda i: (-pop[i], i)):
        if len(pool) >= n:
            break
        if isin not in seen:
            pool.append(isin); seen.add(isin)
    return pool, len(prefix)


TIME_KEYS = ('recent_buy_events_oldest_to_newest', 'most_recent_buy', 'chronology_note')
TIME_SENTENCE = ('Recent Buy events are chronological, with the most recent explicitly identified; '
                 'repeated Buy events are retained and repeat purchases are allowed. ')


def drop_history_time():
    original_payload, original_build = ranker.prompt_payload, ranker.build_prompt

    def payload(*a, **k):
        p = original_payload(*a, **k)
        for key in TIME_KEYS:
            p.pop(key, None)
        return p

    def build(*a, **k):
        text = original_build(*a, **k)
        assert TIME_SENTENCE in text
        return text.replace(TIME_SENTENCE, 'Repeat purchases are allowed. ')

    ranker.prompt_payload, ranker.build_prompt = payload, build


def main(argv=None):
    parser = data_adapter.arguments('LLMRank over a Latest-buy candidate pool')
    parser.add_argument('--pool', choices=['cbf', 'latest'], default='latest')
    parser.add_argument('--shuffle-seed', type=int)
    parser.add_argument('--history-events', type=int, default=15)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--drop-history-time', action='store_true',
                        help='History ablation: remove dated Buy events, the most recent Buy and the '
                             'chronology note from the prompt; keep profile, per-asset buy counts and '
                             'the candidate list (and its order) unchanged')
    args = parser.parse_args(argv)
    if args.drop_history_time:
        drop_history_time()
    bundle = data_adapter.load(args)
    starter, assets, history, truth, contexts, baseline, events, pop, manifest = bundle
    stats = {'drop_history_time': args.drop_history_time, 'pool': args.pool, 'history_prefix_sizes': [], 'control_equals_latest_buy': 0}
    if args.pool == 'latest':
        for uid in manifest['users']:
            pool, n_hist = latest_pool(contexts[uid], events.get(uid, ()), pop,
                                       args.candidate_count)
            contexts[uid]['candidate_assets'] = [{'id': i} for i in pool]
            stats['history_prefix_sizes'].append(n_hist)
            stats['control_equals_latest_buy'] += int(pool[:10] == baseline[uid]['latest_buy'])
        assert stats['control_equals_latest_buy'] == len(manifest['users']), \
            'initial order must equal latest_buy for every user'
    sizes = sorted(stats.pop('history_prefix_sizes') or [0])
    stats['past_buy_assets_median'] = sizes[len(sizes) // 2]
    stats['past_buy_assets_max'] = sizes[-1]
    manifest['candidate_pool'] = stats
    print(json.dumps(stats))
    ranker.run(args, bundle)


if __name__ == '__main__':
    main()
