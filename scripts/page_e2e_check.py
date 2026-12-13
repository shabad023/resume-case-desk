"""End-to-end check: real portal PDFs through the real page UI (pdf.js + Pyodide in headless Chrome),
compared with the desktop scorer (pdftotext -> portal_pdf -> score_resume.py / advise.py on the full models).
usage: python3 e2e.py <site_dir> <shots_dir>"""
import json, os, sys, time, io, contextlib, threading, http.server, functools, glob, math
from playwright.sync_api import sync_playwright

SITE, SHOTS = sys.argv[1], sys.argv[2]
os.makedirs(SHOTS, exist_ok=True)
PROJ = '/root/wt/proj'
PYO = '/root/pyo/pyodide'
PDFJS = '/tmp/pdfjs/package/build'
CT = {'.wasm': 'application/wasm', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json',
      '.zip': 'application/zip', '.whl': 'application/zip', '.txt': 'text/plain', '.csv': 'text/csv', '.html': 'text/html'}

class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm'}
    def log_message(self, *a): pass
    def end_headers(self):
        self.send_header('access-control-allow-origin', '*'); super().end_headers()

def serve(d, port):
    s = http.server.ThreadingHTTPServer(('127.0.0.1', port), functools.partial(H, directory=d))
    threading.Thread(target=s.serve_forever, daemon=True).start(); return s
srv = serve(SITE, 8765)
# local stand-in for cdn.jsdelivr.net: /pyodide/v314.0.8/full/* and /npm/pdfjs-dist@4.10.38/build/*
cdnroot = '/root/wt/cdn'
os.makedirs(f'{cdnroot}/pyodide/v314.0.8', exist_ok=True); os.makedirs(f'{cdnroot}/npm/pdfjs-dist@4.10.38', exist_ok=True)
for src, dst in [(PYO, f'{cdnroot}/pyodide/v314.0.8/full'), (PDFJS, f'{cdnroot}/npm/pdfjs-dist@4.10.38/build')]:
    if not os.path.exists(dst): os.symlink(src, dst)
cdn = serve(cdnroot, 8766)

# ---------------- desktop truth
sys.path.insert(0, f'{PROJ}/scripts')
import portal_pdf, score_resume, advise, scoring
ORIG_YI = advise.year_info
_REF = (scoring.load_job, advise.jd_text, advise.terms)
import web_api                       # patches the loaders for the browser path; put the desktop ones back
for _m in (scoring, advise, score_resume): _m.load_job = _REF[0]
advise.jd_text, advise.terms = _REF[1], _REF[2]
def run(main, argv):
    old = sys.argv; sys.argv = ['x'] + argv + ['--json']; buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): main()
    finally: sys.argv = old
    return json.loads(buf.getvalue())
def desktop(pdf, o):
    text = portal_pdf.portal_text(pdf)
    rp = '/tmp/_r.txt'; open(rp, 'w').write(text)
    job = ['--company', str(o['company_no'])]
    if (o.get('jd') or '').strip():
        open('/tmp/_jd.txt', 'w').write(o['jd']); job += ['--jd', '/tmp/_jd.txt']
    sd = o.get('semesters_done')
    advise.year_info = (lambda t: ((ORIG_YI(t) or ('UG', 0))[0], int(sd))) if sd not in (None, '') else ORIG_YI
    try:
        sc = run(score_resume.main, [f'{PROJ}/models', rp] + job)
        ad = run(advise.main, [f'{PROJ}/models', rp] + job + ['--months-left', str(o.get('months_left', 0)), '--semesters-left', str(o.get('semesters_left', 0))] + (['--locked'] if o.get('locked') else []))
    finally: advise.year_info = ORIG_YI
    rv = web_api.review(text, o, f'{PROJ}/models', '/tmp/_jd.txt' if '--jd' in job else None)   # desktop loaders (13 Dec)
    return text, sc, ad, rv

def norm(x):
    if isinstance(x, bool) or x is None or isinstance(x, str): return x
    if isinstance(x, (int, float)): return round(float(x), 9)
    if isinstance(x, list): return [norm(v) for v in x]
    return {k: norm(v) for k, v in x.items()}

meta = json.load(open(f'{SITE}/data/ui_meta.json'))
fam_of = {c['company_no']: c['role_family'] for c in meta['companies']}

HOOK = """
(() => { const W = window.Worker; window.__log = [];
  window.Worker = function(url, opts) { const w = new W(url, opts); const post = w.postMessage.bind(w);
    w.postMessage = (m) => { window.__log.push({dir:'out', m}); post(m); };
    w.addEventListener('message', e => { if (e.data && e.data.type === 'result') window.__log.push({dir:'in', m:e.data}); });
    return w; }; })();
"""

pdfs = sorted(glob.glob('/root/wt/pdfs/*.pdf')); pdfs_all = list(pdfs)
if os.environ.get('FIRST_N'): pdfs = pdfs[:int(os.environ['FIRST_N'])]
res = []
def wait_js(page, expr, timeout=240000):
    # 13 Dec 2026 deploy audit: the page now has a Content-Security-Policy without 'unsafe-eval', which blocks
    # Playwright's wait_for_function (it evals in the page); page.evaluate is not affected, so poll with it.
    t0 = time.time()
    while not page.evaluate(f'!!({expr})'):
        if time.time() - t0 > timeout / 1000: raise TimeoutError(expr)
        time.sleep(0.25)
with sync_playwright() as pw:
  if os.environ.get('ONLYUI'): pdfs=[]
  if True:
    b = pw.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox', '--no-proxy-server'])
    ctx = b.new_context(viewport={'width': 1280, 'height': 900})
    def to_local(route):
        rel = route.request.url.split('https://cdn.jsdelivr.net/', 1)[1].split('?')[0]
        p = os.path.join(cdnroot, rel)
        if not os.path.exists(p): return route.fulfill(status=404, body='missing')
        route.fulfill(status=200, body=open(p, 'rb').read(), headers={'content-type': CT.get(os.path.splitext(p)[1], 'application/octet-stream'), 'access-control-allow-origin': '*'})
    ctx.route('https://cdn.jsdelivr.net/**', to_local)
    ctx.route('https://fonts.googleapis.com/**', lambda r: r.abort())
    ctx.route('https://fonts.gstatic.com/**', lambda r: r.abort())
    ctx.add_init_script(HOOK)
    page = ctx.new_page()
    errs = []
    page.on('console', lambda m: m.type == 'error' and errs.append(m.text))
    page.on('pageerror', lambda e: errs.append(str(e)))
    page.on('requestfailed', lambda r: errs.append('FAILED ' + r.url[:80]))
    t0 = time.time()
    page.goto('http://127.0.0.1:8765/index.html')
    wait_js(page, 'window.__rc && (window.__rc.ready() || window.__rc.error())', 240000)
    print('engine ready in %.1fs, error: %s' % (time.time() - t0, page.evaluate('window.__rc.error()')), flush=True)
    for i, pdf in enumerate(pdfs):
        cno = int(os.path.basename(pdf).split('_')[0])
        if cno not in fam_of: print('skip', pdf, 'company not in models'); continue
        page.goto('http://127.0.0.1:8765/index.html#analyse'); page.reload()
        wait_js(page, 'window.__rc && window.__rc.ready()', 240000)
        page.evaluate('window.__log.length = 0')
        page.set_input_files('#file', pdf)
        page.wait_for_selector('#got .got:not(:has(.spinner))', timeout=60000)
        if page.locator('#got .got.err').count():
            print(os.path.basename(pdf), 'PDF refused:', page.inner_text('#got')); continue
        page.click('#next1')
        page.click(f'.role[data-fam="{fam_of[cno]}"]')
        page.select_option('#company', value=str(cno))
        page.click('#next2')
        page.click('#verified .chip[data-k="no"]'); page.click('#months .chip[data-k="2"]'); page.click('#sems .chip[data-k="1"]')
        page.click('#run')
        page.wait_for_selector('#result .hero, #result .warn', timeout=180000)
        time.sleep(0.4)
        log = page.evaluate('window.__log')
        outs = [x['m'] for x in log if x['dir'] == 'out' and isinstance(x['m'], dict) and 'cmd' in x['m']]
        ins = {x['m']['id']: x['m'] for x in log if x['dir'] == 'in' and 'id' in x['m']}
        conv = next(o for o in outs if o['cmd'] == 'convert'); an = next(o for o in outs if o['cmd'] == 'analyse')
        btext = ins[conv['id']]['out']; bres = json.loads(ins[an['id']]['out'])
        opts = an['args']['opts']
        dtext, dsc, dad, drv = desktop(pdf, opts)
        same_rv = norm(json.loads(json.dumps(bres['review'], default=str))) == norm(json.loads(json.dumps(drv, default=str)))
        n_rv = page.locator('#result .rv-e').count()
        same_text = btext == dtext
        if not same_text and os.environ.get('SHOW_TEXT_DIFF'):
            import difflib
            d = [l for l in difflib.unified_diff(dtext.split('\n'), btext.split('\n'), lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
            print('   text diff lines:', len(d), '| e.g.', [x[:90] for x in d[:4]])
        same_score = norm(bres['score']) == norm(dsc)
        same_adv = norm(bres['advice']) == norm(dad)
        shown = page.inner_text('#result .hero .big') if page.locator('#result .hero .big').count() else '-'
        bm = page.locator('#result .bm').count()
        print(f"{os.path.basename(pdf)} company {cno}: text {'=' if same_text else 'DIFF'}, score {'=' if same_score else 'DIFF'}, advice {'=' if same_adv else 'DIFF'}; "
              f"page shows {shown}, desktop pct {dsc.get('percentile_in_pool')}, chance {dad.get('chance_now')}, {len(dad.get('actions', []))} actions, benchmark box {bm}; "
              f"review {'=' if same_rv else 'DIFF'} ({n_rv} entries shown)", flush=True)
        if not same_score:
            for k in dsc:
                if norm(dsc[k]) != norm(bres['score'].get(k)): print('   score.', k, str(bres['score'].get(k))[:200], '| desktop', str(dsc[k])[:200])
        if not same_adv:
            for k in dad:
                if norm(dad[k]) != norm(bres['advice'].get(k)): print('   advice.', k, str(bres['advice'].get(k))[:200], '| desktop', str(dad[k])[:200])
        res.append((same_text, same_score, same_adv, same_rv))
        if i == 0:
            page.screenshot(path=f'{SHOTS}/report_light.png', full_page=True)
            page.emulate_media(color_scheme='dark'); time.sleep(0.3)
            page.screenshot(path=f'{SHOTS}/report_dark.png', full_page=True)
            page.emulate_media(color_scheme='light')
    print(f"\nSUMMARY: {len(res)} PDFs; text same {sum(r[0] for r in res)}, score same {sum(r[1] for r in res)}, advice same {sum(r[2] for r in res)}, review same {sum(r[3] for r in res)}")
    # new-company + internship path
    page.goto('http://127.0.0.1:8765/index.html#analyse'); page.reload()
    wait_js(page, 'window.__rc && window.__rc.ready()', 240000)
    page.set_input_files('#file', pdfs_all[0]); page.wait_for_selector('#got .got:not(:has(.spinner))', timeout=60000)
    page.fill('#jd', 'We need an analyst with SQL, Python, dashboards and stakeholder communication to drive business insights.')
    page.click('#next1'); page.click('.role[data-fam="Data/Analytics/AI"]'); page.select_option('#company', value='new')
    page.click('#sel .chip[data-k="resume+test"]'); page.click('#next2')
    page.click('#verified .chip[data-k="no"]'); page.click('#months .chip[data-k="6"]'); page.click('#sems .chip[data-k="0"]')
    page.click('#run'); page.wait_for_selector('#result .hero', timeout=180000); time.sleep(0.4)
    print('new company path: warnings =', [w[:40] for w in page.locator('#result .warn').all_inner_texts()], '| nearest table rows =', page.locator('#result table tr').count(), '| rank shown', page.inner_text('#result .hero .big'))
    if page.locator('#retier').count():
        page.click('#retier'); page.wait_for_selector('#result .hero', timeout=180000); print('re-tier re-run OK')
    page.screenshot(path=f'{SHOTS}/newco.png', full_page=True)
    # geoscience resume (13 Dec test case): Core, no specific company -> peer view + review with the 'limit' note
    if os.environ.get('GEO_PDF'):
        page.goto('http://127.0.0.1:8765/index.html#analyse'); page.reload()
        wait_js(page, 'window.__rc && window.__rc.ready()', 240000)
        for fam, shot in (('Core/Hardware', 'geo_core'), ('Consulting/Strategy/Business', 'geo_consulting')):
            page.goto('http://127.0.0.1:8765/index.html#analyse'); page.reload()
            wait_js(page, 'window.__rc && window.__rc.ready()', 240000)
            page.set_input_files('#file', os.environ['GEO_PDF']); page.wait_for_selector('#got .got:not(:has(.spinner))', timeout=60000)
            page.click('#next1'); page.click(f'.role[data-fam="{fam}"]'); page.select_option('#company', value='')
            page.click('#next2'); page.click('#verified .chip[data-k="no"]'); page.click('#months .chip[data-k="2"]'); page.click('#sems .chip[data-k="1"]')
            page.click('#run'); page.wait_for_selector('#result .hero, #result .warn', timeout=180000); time.sleep(0.5)
            print(f'geoscience resume, {fam}: review entries shown =', page.locator('#result .rv-e').count(), '| verdict chips =',
                  page.locator('#result .vd').count(), '| notes =', [t[:60] for t in page.locator('#result .rv-note').all_inner_texts()])
            page.screenshot(path=f'{SHOTS}/{shot}.png', full_page=True)
    # steps screenshots + builder + mobile
    page.goto('http://127.0.0.1:8765/index.html#analyse'); page.reload(); page.wait_for_timeout(800)
    page.screenshot(path=f'{SHOTS}/step1.png')
    page.goto('http://127.0.0.1:8765/index.html#build-bullets'); page.wait_for_selector('#bt'); wait_js(page, 'window.__rc.ready()', 240000)
    page.fill('#bt', 'Built a Power BI dashboard tracking 12 sales KPIs for a 40-person team, cutting weekly reporting time by 80%.')
    page.wait_for_timeout(8000)
    print('bullet checker:', page.inner_text('#bfb').replace('\n', ' | ')[:300])
    page.screenshot(path=f'{SHOTS}/guide.png', full_page=True)
    page.set_viewport_size({'width': 390, 'height': 844})
    page.goto('http://127.0.0.1:8765/index.html#analyse'); page.wait_for_timeout(500)
    page.screenshot(path=f'{SHOTS}/mobile.png', full_page=True)
    page.emulate_media(color_scheme='dark'); page.screenshot(path=f'{SHOTS}/mobile_dark.png')
    print('console errors:', [e for e in errs if 'font' not in e.lower()][:8])
    b.close()
