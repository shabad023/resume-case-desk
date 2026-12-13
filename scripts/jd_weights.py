"""JD ability weights per role family (Data/Analytics/AI, Consulting/Strategy/Business, ...).

weights = 0.85 * (JD term-hit share, sqrt-damped) + 0.15 * family prior.
Profiles with no usable JD (a few profiles) borrow weights from the closest JD
by role title (listed in FALLBACK) and are flagged jd_source = 'proxy'.
Usage: python3 -I jd_weights.py <jd_txt_dir> <out.csv> [data|consulting|sde|core|finance|quant|product]   (default data)
<jd_txt_dir>/<NNN>.txt = notice text + JD PDF text of company NNN.
"""
import re, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from abilities import ABILITIES, ability_hits, tools_in

# which part of each extracted JD file is the real role text (folder had several notices)
SLICE = {
    240: ('Business Analyst I', None),                 # folder also holds the APM JD
    252: ('NOTICE ID: 21234', 'NOTICE ID: 21235'),     # Product Analyst notice only
}
JD_COMPANIES = [7, 52, 86, 87, 102, 140, 206, 211, 240, 249, 252]          # Data/Analytics/AI
# 13 Dec 2026: profiles added from the channeli interview notices (texts: build_interview_jd_texts.py)
JD_COMPANIES += [40, 63, 104, 168, 169, 269, 314]
JD_COMPANIES += [363]   # profile 363 (13 Dec 10:07: offered students = interview list)
FALLBACK = {   # no JD text -> closest JD by title
    28: 140,   # no usable role text -> closest JD by role title
    29: 86,    # no usable role text -> closest JD by role title
    160: 211,  # no usable role text -> closest JD by role title
    49: 240,   # no usable role text -> closest JD by role title
    # 13 Dec 2026 (interview-notice profiles; their notices hold only dates / pay / eligibility / links)
    393: 7,    # no usable role text -> closest JD by role title
    380: 140,  # no usable role text -> closest JD by role title
    268: 52,   # no usable role text -> closest JD by role title
    315: 314,  # no usable role text -> closest JD by role title
}
NOISE = re.compile(r'ctc|lpa|lakh|salary|bonus|gratuity|esop|deadline|eligib|cgpa|m\.tech\.|int\. m\.tech|ph\.d|'
                   r'b\.tech\.|bs-ms|integrated dual|notice id|title:|ppt|zoom|teams\.microsoft|passcode|meeting id|'
                   r'googleform|google form|location|relocation|insurance|allowance|backlog|view this file|date and time', re.I)
JD_102_TEXT = """Curiosity to deeply understand user behavior, business problems, and product journeys.
Understanding of customer experience, product metrics, experimentation frameworks, and A/B testing methodologies.
Analyze user journeys, funnels, retention, growth metrics, and feature impact to drive product and business decisions.
Solve ambiguous business problems using structured thinking and data-driven analysis.
High ownership of projects from problem identification to execution, automation, and impact measurement.
Drive automation and build scalable reporting/monitoring solutions wherever possible.
Ability to collaborate effectively with cross-functional teams including Product, Business, Engineering, Design, and Operations.
Proficiency in SQL, Excel, Python, or data visualization tools is a plus."""  # transcribed from the JD image


# Consulting/Strategy/Business (added 11 Dec 2026)
CONSULTING_COMPANIES = [9, 12, 13, 93, 98, 195, 200, 204, 215, 243, 279, 366, 369]
CONSULTING_COMPANIES += [97, 155, 280]   # 13 Dec 2026 interview-notice profiles (Jio Manager 180 moved to Core, Shabad)
CONSULTING_FALLBACK = {
    258: 195,  # no usable role text -> closest JD by role title
    221: 93,   # no usable role text -> closest JD by role title
    42: 98,    # no usable role text -> closest JD by role title
}
# SDE (added 11 Dec 2026 night). JD texts built by build_sde_jd_texts.py (role text only, company blurbs cut).
# Two profiles had only one of their several role JDs attached.
SDE_COMPANIES = [10, 46, 73, 84, 89, 103, 134, 151, 154, 187, 238, 241, 248, 253, 273, 282, 328, 387]
SDE_COMPANIES += [255, 159, 245, 188, 291, 171, 319]   # 13 Dec 2026 interview-notice profiles
SDE_FALLBACK = {   # notice has no role text and no JD file -> closest JD by title
    220: 134,  # no usable role text -> closest JD by role title
    362: 134,  # no usable role text -> closest JD by role title
    335: 387,  # no usable role text -> closest JD by role title
    25: 10,    # no usable role text -> closest JD by role title
    27: 134,   # no usable role text -> closest JD by role title
    58: 134,   # no usable role text -> closest JD by role title
    270: 387,  # no usable role text -> closest JD by role title
    74: 10,    # no usable role text -> closest JD by role title
    234: 134,  # no usable role text -> closest JD by role title
    203: 10,   # no usable role text -> closest JD by role title
}
# Core/Hardware (added 11 Dec 2026 late night). JD texts built by build_core_jd_texts.py.
CORE_COMPANIES = [72, 227, 297, 298, 311, 348, 388]
CORE_COMPANIES += [36, 261, 260, 136, 135, 329, 293, 294, 295, 296, 180]   # 13 Dec 2026 interview-notice profiles
CORE_COMPANIES += [288, 143]   # profiles 288, 143 (13 Dec 10:07: offered students = interview list)
# 180 'Manager': JD = AI Data Center Engineer (GET) for Civil / Electrical / Mechanical / B.Arch -> Core (Shabad, 13 Dec)
CORE_FALLBACK = {   # no role text (notices list only branches / pay) -> closest JD by title
    300: 297,  # no usable role text -> closest JD by role title
    32: 311,   # no usable role text -> closest JD by role title
    34: 311,   # no usable role text -> closest JD by role title
    33: 348,   # no usable role text -> closest JD by role title
    354: 311,  # no usable role text -> closest JD by role title
    355: 311,  # no usable role text -> closest JD by role title
    357: 311,  # no usable role text -> closest JD by role title
    59: 348,   # no usable role text -> closest JD by role title
    2: 297,    # no usable role text -> closest JD by role title
    65: 72,    # no usable role text -> closest JD by role title
    199: 388,  # no usable role text -> closest JD by role title
    274: 297,  # no usable role text -> closest JD by role title
}
# Finance/Risk (added 12 Dec 2026). JD texts built by build_finance_jd_texts.py (role text only).
FINANCE_COMPANIES = [153, 239, 197]   # 197 L&T Finance added 13 Dec 2026 (its folder's JD = Analytics)
FINANCE_FALLBACK = {   # no role text (notice lists only eligibility / pay / dates) -> closest JD by title
    48: 239,   # no usable role text -> closest JD by role title
    152: 197,  # no usable role text -> closest JD by role title
}
# Quant/Trading (added 12 Dec 2026). JD texts built by build_quant_jd_texts.py (role text only). All 5 have a JD.
QUANT_COMPANIES = [114, 267, 277, 332, 333, 116]   # 116 added 13 Dec 2026
QUANT_FALLBACK = {}
# Product (added 12 Dec 2026). JD texts built by build_product_jd_texts.py (role text only). Product profiles are weighted here
# for the scorer and the advice layer.
# 13 Dec 2026: Product is one GENERAL family - APM / program manager / product analyst / product specialist. Shortlists now
# recorded for 242, 56 (resume only) and 101, 102, 252, 205 (resume + test); 102 / 252 moved here from Data/Analytics/AI
# (their Data rows in jd_weights_data.csv are left as they were, so Data weights do not move).
PRODUCT_COMPANIES = [141, 242, 101, 102, 252, 205]
PRODUCT_FALLBACK = {   # no role text -> closest JD by title
    56: 242,   # no usable role text -> closest JD by role title
}
FAMILIES = {'data': (JD_COMPANIES, FALLBACK), 'consulting': (CONSULTING_COMPANIES, CONSULTING_FALLBACK),
            'sde': (SDE_COMPANIES, SDE_FALLBACK), 'core': (CORE_COMPANIES, CORE_FALLBACK),
            'finance': (FINANCE_COMPANIES, FINANCE_FALLBACK),
            'quant': (QUANT_COMPANIES, QUANT_FALLBACK),
            'product': (PRODUCT_COMPANIES, PRODUCT_FALLBACK)}
# consulting JDs list client industries ("banking, insurance, ...") - only drop insurance as a perk
NOISE_V2 = re.compile(NOISE.pattern.replace('insurance|', r'(health|medical|group|life) insurance|insurance cover|'), re.I)


def clean(cno, txt, noise=NOISE):
    if cno == 102:
        txt = JD_102_TEXT
    if cno in SLICE:
        a, b = SLICE[cno]
        i = txt.find(a); txt = txt[i:] if i >= 0 else txt
        if b:
            j = txt.find(b); txt = txt[:j] if j >= 0 else txt
    lines = [l for l in txt.split('\n') if l.strip() and not noise.search(l)]
    return '\n'.join(lines)


def raw_weights(text):
    h = ability_hits(text)
    v = np.array([np.sqrt(h[a]) for a in ABILITIES], float)
    return v / v.sum(), h


if __name__ == '__main__':
    d, outp = sys.argv[1], sys.argv[2]
    fam = sys.argv[3] if len(sys.argv) > 3 else 'data'
    companies, fallback = FAMILIES[fam]
    noise = NOISE if fam == 'data' else NOISE_V2
    rows, texts = {}, {}
    for c in companies:
        t = clean(c, open(f'{d}/{c:03d}.txt', errors='ignore').read(), noise)
        texts[c] = t
        w, h = raw_weights(t)
        rows[c] = dict(w=w, hits=h, tools=sorted(tools_in(t)), words=len(t.split()), src='jd')
    prior = np.mean([rows[c]['w'] for c in rows], axis=0)
    out = []
    for c in companies + list(fallback):
        base = rows[c] if c in rows else rows[fallback[c]]
        w = 0.85 * base['w'] + 0.15 * prior
        rec = {'company_no': c, 'jd_source': 'jd' if c in rows else f'proxy:{fallback[c]:03d}',
               'jd_words': base['words'], 'jd_tools': ';'.join(base['tools'])}
        rec.update({f'w_{a}': round(x, 4) for a, x in zip(ABILITIES, w)})
        out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(outp, index=False)
    json.dump({str(k): v for k, v in texts.items()}, open(outp.replace('.csv', '_texts.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(df.drop(columns=['jd_tools']).round(2).to_string())
