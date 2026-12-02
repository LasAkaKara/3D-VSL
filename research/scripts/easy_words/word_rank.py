"""Rank words by held-out accuracy and margin; pick a list on tune signers, report on report signers."""
import json, unicodedata, collections
import numpy as np

D = str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'results') + '/'  # word_sweep.npz from word_sweep.ipy
a = np.load(D + 'word_sweep.npz')
S, y, rep, labels = a['S'], a['y'], a['report'], list(a['labels'])
n, V = S.shape
order = np.argsort(S, 1)
own = S[np.arange(n), y]
other = S.copy(); other[np.arange(n), y] = np.inf
gap = other.min(1) - own                       # > 0: correct, by this margin over the nearest other word
scale = np.median(np.abs(np.diff(np.sort(S, 1)[:, :2], axis=1)))  # typical top1-top2 gap
gap_n = gap / scale
top1 = order[:, 0] == y
top5 = (order[:, :5] == y[:, None]).any(1)

ext = collections.defaultdict(list)
nfc = lambda s: unicodedata.normalize('NFC', s).strip().lower()
li = {nfc(l): i for i, l in enumerate(labels)}
for r in json.load(open(D + 'external_corpora.json'))['queries']:
    if nfc(r['label']) in li: ext[li[nfc(r['label'])]].append(r['rank_kall'] == 1)

def stats(mask, cand=None):
    """Per word: (queries, top1, top5, median normalised gap, top confuser) over queries in mask, candidates cand."""
    Sm = S if cand is None else np.where(np.isin(np.arange(V), cand)[None, :], S, np.inf)
    o = Sm.copy(); o[np.arange(n), y] = np.inf
    g = np.minimum((o.min(1) - own) / scale, 1e6); conf = o.argmin(1)
    out = {}
    for l in (range(V) if cand is None else cand):
        m = mask & (y == l)
        if not m.any(): continue
        t1 = (g[m] > 0).mean()
        out[l] = dict(n=int(m.sum()), top1=float(t1), gap=float(np.median(g[m])), p10gap=float(np.percentile(g[m], 10)),
                      confuser=labels[collections.Counter(conf[m]).most_common(1)[0][0]])
    return out

tune = stats(~rep)
# score: worst-case-ish separation on tune signers; ties broken by accuracy
print("tune p10 gap quantiles", np.percentile([v["p10gap"] for v in tune.values()], [10,50,75,90]).round(2), "tune top1==1 words", sum(v["top1"]==1 for v in tune.values()))
cands = sorted(tune, key=lambda l: (tune[l]['top1'], tune[l]['p10gap']), reverse=True)

# greedy list: add words in score order unless the new word or an already-chosen word drops below 100% tune
# Top-1 or below a minimum gap inside the restricted vocabulary
def build(N, min_gap=1.0):
    chosen = []
    for l in cands:
        if len(chosen) == N: break
        trial = chosen + [l]
        st = stats(~rep, trial)
        if all(st[c]['top1'] == 1.0 and st[c]['p10gap'] >= min_gap for c in trial):
            chosen = trial
    return chosen

full_rep = stats(rep)
rows = []
for N in (20, 30, 50):
    ch = build(N)
    r_full = np.mean([top1[rep & (y == l)].mean() for l in ch])
    st = stats(rep, ch)
    r_list = np.mean([st[l]['top1'] for l in ch])
    rows.append((N, len(ch), r_full, r_list))
    if N == 30: chosen30 = ch
    if N == 50: chosen50 = ch
for N, got, f, l in rows:
    print(f'list of {N} (got {got}): report-signer Top-1 {100*f:.1f}% against all 400 words, {100*l:.1f}% within the list only')

res = dict(scale=float(scale), lists={})
for name, ch in (('30', chosen30), ('50', chosen50)):
    st_list = stats(rep, ch)
    res['lists'][name] = [dict(word=labels[l], tune_top1=tune[l]['top1'], report_top1_all400=full_rep[l]['top1'],
                               report_top1_in_list=st_list[l]['top1'], report_gap_all400=full_rep[l]['gap'],
                               report_gap_in_list=st_list[l]['gap'], nearest_in_400=full_rep[l]['confuser'],
                               nearest_in_list=st_list[l]['confuser'], report_queries=full_rep[l]['n'],
                               external_top1=(f"{sum(ext[l])}/{len(ext[l])}" if ext[l] else '')) for l in ch]
# whole-vocabulary per-word table, for reference
res['all_words'] = [dict(word=labels[l], tune_top1=tune[l]['top1'], report_top1=full_rep[l]['top1'], report_gap=full_rep[l]['gap'],
                         nearest=full_rep[l]['confuser']) for l in cands]
json.dump(res, open(D + 'easy_words.json', 'w'), ensure_ascii=False, indent=1)
print('worst words (report):', [(labels[l], round(full_rep[l]['top1'], 2), full_rep[l]['confuser']) for l in sorted(full_rep, key=lambda l: full_rep[l]['top1'])[:8]])
