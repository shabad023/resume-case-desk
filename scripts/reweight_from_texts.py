"""Recompute a family's JD weights from its saved cleaned JD texts (<jd_weights_X_texts.json>), with whatever
abilities.py sits next to this script. Used to test lexicon changes without re-reading the JD folders.
Usage: python3 -I reweight_from_texts.py <texts.json> <old jd_weights.csv> <out.csv>
Proxy rows keep their proxy (jd_source 'proxy:NNN'); tools are re-read from the text."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abilities import ABILITIES, ability_hits, tools_in

tj, old, outp = sys.argv[1:4]
texts = {int(k): v for k, v in json.load(open(tj)).items()}
O = pd.read_csv(old)
raw = {}
for c, t in texts.items():
    h = ability_hits(t)
    v = np.array([np.sqrt(h[a]) for a in ABILITIES], float)
    raw[c] = dict(w=v / v.sum(), tools=sorted(tools_in(t)), words=len(t.split()))
prior = np.mean([raw[c]['w'] for c in raw], axis=0)
out = []
for _, r in O.iterrows():
    src = int(r.company_no) if r.jd_source == 'jd' else int(r.jd_source.split(':')[1])
    b = raw[src]
    w = 0.85 * b['w'] + 0.15 * prior
    rec = {'company_no': int(r.company_no), 'jd_source': r.jd_source, 'jd_words': b['words'], 'jd_tools': ';'.join(b['tools'])}
    rec.update({f'w_{a}': round(x, 4) for a, x in zip(ABILITIES, w)})
    out.append(rec)
pd.DataFrame(out).to_csv(outp, index=False)
