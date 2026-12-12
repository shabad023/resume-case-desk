"""End-to-end check of the student page in headless Chrome, offline (12 Dec 2026; written for the cloud workspace: needs
local copies of Pyodide 314.0.8 core+numpy/pandas wheels and pdfjs-dist 4.10.38, a self-signed cert for cdn.jsdelivr.net
trusted in ~/.pki/nssdb, and cases.json made with web_api.analyse). Paths at the top are workspace paths."""
import json, mimetypes, os, sys, time, threading, http.server, functools
from playwright.sync_api import sync_playwright

SITE = '/mnt/user-data/outputs/student_page'
PYO = '/root/pyo/pyodide'
PDFJS = '/tmp/pdfjs/package/build'
CT = {'.wasm': 'application/wasm', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json',
      '.zip': 'application/zip', '.whl': 'application/zip', '.txt': 'text/plain', '.csv': 'text/csv', '.html': 'text/html'}


class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript', '.json': 'application/json'}
    def log_message(self, *a): pass


srv = http.server.ThreadingHTTPServer(('127.0.0.1', 8765), functools.partial(H, directory=SITE))
threading.Thread(target=srv.serve_forever, daemon=True).start()


class CDN(http.server.SimpleHTTPRequestHandler):
    # stands in for cdn.jsdelivr.net (Chrome maps the host here): /pyodide/... and /npm/pdfjs-dist@.../build/...
    def log_message(self, *a): pass
    def do_GET(self):
        u = self.path.split('?')[0]
        print('CDN GET', u, flush=True)
        if u.startswith('/pyodide/v314.0.8/full/'): p = os.path.join(PYO, u.split('/full/', 1)[1])
        elif u.startswith('/npm/pdfjs-dist@4.10.38/build/'): p = os.path.join(PDFJS, u.split('/build/', 1)[1])
        else: p = None
        if not p or not os.path.exists(p):
            self.send_response(404); self.end_headers(); return
        data = open(p, 'rb').read()
        self.send_response(200)
        self.send_header('content-type', CT.get(os.path.splitext(p)[1], 'application/octet-stream'))
        self.send_header('access-control-allow-origin', '*'); self.send_header('content-length', str(len(data)))
        self.end_headers(); self.wfile.write(data)


import ssl
cdn = http.server.ThreadingHTTPServer(('127.0.0.1', 8443), CDN)
sc = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); sc.load_cert_chain('/root/wt/cert.pem', '/root/wt/key.pem')
cdn.socket = sc.wrap_socket(cdn.socket, server_side=True)
threading.Thread(target=cdn.serve_forever, daemon=True).start()


def serve_local(route, base, prefix):
    name = route.request.url.split(prefix, 1)[1].split('?')[0]
    p = os.path.join(base, name)
    if not os.path.exists(p):
        return route.fulfill(status=404, body='missing ' + name)
    route.fulfill(status=200, body=open(p, 'rb').read(), headers={'content-type': CT.get(os.path.splitext(p)[1], 'application/octet-stream'),
                                                                  'access-control-allow-origin': '*'})


cases = json.load(open('/root/wt/cases.json'))


def norm(x):   # JSON numbers lose int/float distinction in JS (8.0 -> 8); compare values
    if isinstance(x, bool) or x is None or isinstance(x, str): return x
    if isinstance(x, (int, float)): return float(x)
    if isinstance(x, list): return [norm(v) for v in x]
    return {k: norm(v) for k, v in x.items()}
shots = sys.argv[1] if len(sys.argv) > 1 else '/root/wt'
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox', '--no-proxy-server', '--host-resolver-rules=MAP cdn.jsdelivr.net:443 127.0.0.1:8443'])
    ctx = b.new_context(viewport={'width': 1280, 'height': 900})
    ctx.route('https://fonts.googleapis.com/**', lambda r: r.abort())
    ctx.route('https://fonts.gstatic.com/**', lambda r: r.abort())
    page = ctx.new_page()
    errs = []
    page.on('console', lambda m: m.type == 'error' and errs.append(m.text))
    page.on('pageerror', lambda e: errs.append(str(e)))
    t0 = time.time()
    page.goto('http://127.0.0.1:8765/index.html')
    page.screenshot(path=f'{shots}/s1_start.png')
    page.wait_for_function('window.__rc && (window.__rc.ready() || window.__rc.error())', timeout=180000)
    print('engine ready in %.1fs' % (time.time() - t0), 'error:', page.evaluate('window.__rc.error()'))
    same = 0
    for c in cases:
        t1 = time.time()
        got = page.evaluate('([t, o]) => window.__rc.analyseText(t, o)', [c['text'], c['opts']])
        ok = norm(got) == norm(c['expected'])
        same += ok
        print(c['file'], 'identical' if ok else 'DIFFERENT', '%.1fs' % (time.time() - t1))
        if not ok:
            for k in got:
                if json.dumps(got[k], sort_keys=True) != json.dumps(c['expected'].get(k), sort_keys=True):
                    print('   ', k, json.dumps(got[k])[:400], '\n    exp', json.dumps(c['expected'].get(k))[:400])
    print(f'{same}/{len(cases)} browser results identical to CPython web_api (= advise.py / score_resume.py)')

    # PDF path: synthetic portal-like PDF through the file input
    page.set_input_files('#file', '/root/wt/synthetic.pdf')
    page.wait_for_selector('#got .got:not(:has(.spinner))', timeout=60000)
    print('PDF read:', page.inner_text('#got'))
    page.fill('#jd', '')
    page.click('#next1')
    page.click('.role[data-fam="Data/Analytics/AI"]')
    page.select_option('#company', index=1)
    page.screenshot(path=f'{shots}/s2_role.png')
    page.click('#next2')
    page.click('#months .chip[data-k="2"]'); page.click('#sems .chip[data-k="1"]')
    page.screenshot(path=f'{shots}/s3_time.png')
    page.click('#run')
    page.wait_for_selector('.hero', timeout=120000)
    time.sleep(0.5)
    page.screenshot(path=f'{shots}/s4_result.png', full_page=True)
    print('result headline:', page.inner_text('.hero .a')[:200].replace('\n', ' | '))
    # builder
    page.goto('http://127.0.0.1:8765/index.html#build-bullets')
    page.wait_for_function('window.__rc && window.__rc.ready()', timeout=180000)
    page.wait_for_selector('#bt')
    page.fill('#bt', 'Built a Power BI dashboard tracking 12 sales KPIs for a 40-person team, cutting weekly reporting time by 80%.')
    page.wait_for_function("document.querySelector('#bfb') && document.querySelector('#bfb').textContent.includes('Words the model')", timeout=30000)
    print('bullet feedback:', page.inner_text('#bfb').replace('\n', ' | ')[:400])
    page.screenshot(path=f'{shots}/s5_builder.png', full_page=True)
    page.set_viewport_size({'width': 390, 'height': 844})
    page.goto('http://127.0.0.1:8765/index.html#analyse')
    page.screenshot(path=f'{shots}/s6_mobile.png')
    print('console errors:', [e for e in errs if 'fonts' not in e][:8])
    b.close()
srv.shutdown()
