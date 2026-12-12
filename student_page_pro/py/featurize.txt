"""Every model feature for ONE resume text, with the same code paths that built the training data (12 Dec 2026).

featurize(text, family, selection_process, jd_weights, tiers, dept_of_program) -> dict
  jd_weights : dict w_<ability> for the job (a known company's row in jd_weights_<family>.csv, or weights_from_jd_text()).
check_featurize.py confirms that this reproduces the training rows.
"""
import os, re, sys, tempfile, warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from abilities import ABILITIES, ability_hits
from resume_features import extract, _pe
from build_org_tiers import resume_tiers
import importlib.util
_s = importlib.util.spec_from_file_location('por_project_quality', os.path.join(HERE, 'por_project_quality.py'))
PQ = importlib.util.module_from_spec(_s); _s.loader.exec_module(PQ)

TYPE_W = {'internship': 1.0, 'research_project': 0.9, 'publication': 0.8, 'project': 0.6, 'por': 0.5, 'award': 0.3}
POR = ['por_top2_score', 'por_best_score', 'has_inst_lead_por', 'por_log_reach', 'por_quant_share']

# ---------- core-engineering evidence (word list of core_probe.py) ----------
CORE_WORDS = [r'vlsi|\brtl\b|verilog|systemverilog|\buvm\b|\bfpga\b|asic', r'cadence|virtuoso|spice|\bhspice\b|ltspice|synopsys',
    r'analog|mixed[- ]signal|\bamplifier|\bop[- ]?amp|\badc\b|\bdac\b|\bpll\b',
    r'embedded|microcontroller|arduino|\bstm32\b|raspberry pi|firmware|\brtos\b', r'\bpcb\b|circuit|soldering', r'matlab|simulink|labview',
    r'signal processing|\bdsp\b|filter design|\bfft\b', r'power electronics|inverter|converter|motor drive|battery|\bbms\b|electric vehicle',
    r'solidworks|catia|autocad|creo|fusion 360|\bnx\b|\bcad\b', r'ansys|abaqus|comsol|\bfea\b|finite element|\bcfd\b|fluent|openfoam',
    r'thermodynamic|heat transfer|fluid|combustion|\bhvac\b', r'manufactur|machining|\bcnc\b|additive|3d print|welding|casting|assembly line|shop[- ]floor',
    r'\bsix sigma\b|\blean\b|kaizen|\boee\b|quality control|process optimi', r'aspen|hysys|unisim|process simulation|reactor|distillation|catalys',
    r'semiconductor|fabrication|cleanroom|lithograph|thin film|wafer', r'robot|\bros\b|actuator|kinematics|mechatronic', r'\bplc\b|scada|control system|\bpid\b',
    r'antenna|\brf\b|microwave|\bhfss\b', r'structural|\bstaad\b|\betabs\b|concrete|geotechn', r'prototype|test rig|experiment(al)? setup|validation']
_CP = [re.compile(p, re.I) for p in CORE_WORDS]
_CTW = {'internship': 1.0, 'research_project': 0.9, 'project': 0.6}
CORE_COLS = ['ev_core', 'core_intern', 'core_proj_top2', 'n_core_entries']


def _top2(v):
    v = np.sort(np.asarray(v, float))[::-1]
    return (v[0] + 0.5 * (v[1] if len(v) > 1 else 0)) / 1.5 if len(v) else 0.0


def core_evidence(e):
    """e: entries DataFrame (resume_id, kind, header, body). Returns one row per resume_id."""
    e = e[e.kind.isin(_CTW)].copy()
    txt = e.header.fillna('') + ' . ' + e.body.fillna('')
    e['h'] = [sum(1 for p in _CP if p.search(t)) for t in txt]
    e['s'] = np.minimum(1, e.h / 4) * e.kind.map(_CTW)
    return pd.DataFrame({'ev_core': e.groupby('resume_id').s.agg(_top2),
                         'core_intern': e[e.kind == 'internship'].groupby('resume_id').s.max(),
                         'core_proj_top2': e[e.kind == 'project'].groupby('resume_id').s.agg(_top2),
                         'n_core_entries': e[e.h >= 3].groupby('resume_id').size()}).reindex(columns=CORE_COLS)


def entry_scores(E):
    """Per-entry ability evidence s_<a> and type weight, as in entry_abilities.py."""
    rows = []
    for e in E:
        h = ability_hits((e['header'] or '') + ' . ' + (e['body'] or ''))
        s = {a: min(1.0, h[a] / 3.0) for a in ABILITIES}
        w = TYPE_W.get(e['kind'], 0.3)
        if e['section'] == 'por' and e['is_lead']:
            s['leadership'] = 1.0; w = 0.6
        rows.append((e['kind'], e['section'], w, s))
    return rows


def weights_from_jd_text(text, family_prior):
    """JD weights for a company not in the data: 0.85 x JD lexicon share (sqrt-damped) + 0.15 x family prior."""
    h = ability_hits(text)
    v = np.array([np.sqrt(h[a]) for a in ABILITIES], float)
    if v.sum() == 0:
        return dict(family_prior)
    v = v / v.sum()
    return {f'w_{a}': 0.85 * x + 0.15 * family_prior[f'w_{a}'] for a, x in zip(ABILITIES, v)}


def por_quality(text):
    """POR / project columns via por_project_quality.main (bullets newline-joined, as parse_all.py)."""
    src = open(os.path.join(HERE, 'parse_entries.py')).read().replace("body = ' '.join(e['bullets'])", "body = '\\n'.join(e['bullets'])")
    ns = {}; exec(compile(src.split("if __name__ == '__main__':")[0], 'parse_entries_nl', 'exec'), ns)
    E = ns['parse'](text)
    if not E:
        return {c: np.nan for c in POR}
    # a fixed anchor resume with one POR and one project rides along so no intermediate table is ever empty
    # (pandas 3 string columns fail on empty selections); every feature is computed per resume, so 'r' is unaffected
    anchor = [{'section': 'por', 'kind': 'por', 'header': 'Secretary | Anchor Club  Jan 2025 - Dec 2025', 'body': 'Led a team of 10',
               'n_bullets': 1, 'is_lead': 1, 'is_research': 0},
              {'section': 'project', 'kind': 'project', 'header': 'Anchor Project | Self  Jan 2025', 'body': 'Built a thing used by 10 users',
               'n_bullets': 1, 'is_lead': 0, 'is_research': 0}]
    rows = [dict(e, resume_id='r', entry_no=i) for i, e in enumerate(E)] + [dict(e, resume_id='zz_anchor', entry_no=i) for i, e in enumerate(anchor)]
    with tempfile.TemporaryDirectory() as td:
        pd.DataFrame(rows).to_parquet(f'{td}/e.parquet', index=False)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            PQ.main(f'{td}/e.parquet', f'{td}/q.csv')
        q = pd.read_csv(f'{td}/q.csv').set_index('resume_id').loc['r']
    return {c: q[c] for c in POR}


def featurize(text, family, selection_process, jd_weights, tiers, dept_of_program, edits=None):
    """edits (what-if, used by advise.py): {'boost_best_intern' / 'boost_top_projects': {ability: min_s or 'plus1'},
    'extra_entries': [(kind, {ability: s})]}"""
    f = extract(text)
    E = _pe.parse(text)
    sc = entry_scores(E)
    if edits:
        wv = {a: jd_weights[f'w_{a}'] for a in ABILITIES}
        fit = lambda j: sum(wv[a] * sc[j][3][a] for a in ABILITIES)
        for kinds, n_best, key in [(('internship', 'research_project'), 1, 'boost_best_intern'), (('project',), 2, 'boost_top_projects')]:
            b = edits.get(key)
            idx = sorted([i for i, e in enumerate(sc) if e[0] in kinds], key=fit, reverse=True)[:n_best]
            for i in (idx if b else []):
                k, sec, w0, s0 = sc[i]
                up = lambda a: (min(0.67, s0[a] + 1 / 3) if b.get(a) == 'plus1' else b.get(a, 0))
                sc[i] = (k, sec, w0, {a: max(s0[a], up(a)) for a in ABILITIES})
        for k, sv in edits.get('extra_entries', []):
            sc.append((k, k, TYPE_W.get(k, 0.3), {a: sv.get(a, 0.0) for a in ABILITIES}))
    for a in ABILITIES:
        f[f'ev_{a}'] = _top2([w * s[a] for _, _, w, s in sc]) if sc else 0.0
    w = np.array([jd_weights[f'w_{a}'] for a in ABILITIES], float)
    ev = np.array([f[f'ev_{a}'] for a in ABILITIES])
    f['jd_fit'] = float((w * ev).sum())
    top = np.argsort(-w)[:3]
    f['jd_fit_top3'] = float((w[top] * ev[top]).sum() / w[top].sum())
    fit_of = lambda s: float(sum(w[i] * s[a] for i, a in enumerate(ABILITIES)))
    fi = [fit_of(s) for k, _, _, s in sc if k in ('internship', 'research_project')]
    fp = sorted([fit_of(s) for k, _, _, s in sc if k == 'project'], reverse=True)
    f['best_intern_fit'] = max(fi) if fi else 0.0
    f['top2_project_fit'] = float(np.mean(fp[:2])) if fp else 0.0
    f.update(por_quality(text))
    ro = float(selection_process == 'resume_only')
    for c in POR:
        f[f'{c}_x_ro'] = (f[c] * ro) if pd.notna(f[c]) else np.nan
    best, n1 = resume_tiers([(e['header'], e['kind']) for e in E], tiers)
    f['best_intern_tier'], f['n_tier1_interns'], f['neg_best_intern_tier'] = best, n1, -best
    f['cf_rating0'] = f['cf_max_rating'] or 0
    f['dept'] = dept_of_program.get(f['program_full'], 'unknown')
    f['program'] = f['program'] or 'unknown'
    ce = core_evidence(pd.DataFrame([dict(e, resume_id='r') for e in E]) if E else
                       pd.DataFrame(columns=['resume_id', 'kind', 'header', 'body']))
    isc = float(family == 'Core/Hardware')
    for c in CORE_COLS:
        v = ce[c].iloc[0] if len(ce) and pd.notna(ce[c].iloc[0]) else 0.0
        f[c] = float(v); f[f'{c}_x_core'] = float(v) * isc
    return f
