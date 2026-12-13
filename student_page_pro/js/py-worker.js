// Runs the project's Python scorer (py/*.txt) in Pyodide, off the main thread (a module worker: Pyodide 314 needs one).
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
const PY = ['abilities', 'parse_entries', 'resume_features', 'build_org_tiers', 'lookup_tiers', 'por_project_quality',
  'featurize', 'entry_review', 'scoring', 'portal_pdf', 'advise', 'score_resume', 'web_api'];
const DATA = ['final_models.json', 'pools_summary.json', 'jd_terms.json', 'ui_meta.json', 'entry_benchmarks.json', 'org_tiers.csv', 'org_tiers_web.csv',
  'jd_weights_consulting.csv', 'jd_weights_core.csv', 'jd_weights_data.csv', 'jd_weights_finance.csv',
  'jd_weights_product.csv', 'jd_weights_quant.csv', 'jd_weights_sde.csv'];

const say = (stage, pct) => postMessage({ type: 'progress', stage, pct });
let py = null;
const V = new URL(self.location.href).searchParams.get('v') || '';   // release version from app.js (cache-busting)

const ready = (async () => {
  const base = new URL('../', self.location.href);       // site root (worker lives in js/)
  say('Downloading the Python runtime', 5);
  const { loadPyodide } = await import(PYODIDE + 'pyodide.mjs');
  py = await loadPyodide({ indexURL: PYODIDE });
  say('Loading numpy and pandas', 35);
  await py.loadPackage(['numpy', 'pandas']);
  say('Loading the placement models', 80);
  py.FS.mkdirTree('/home/pyodide/py'); py.FS.mkdirTree('/home/pyodide/data');
  await Promise.all([
    ...PY.map(async n => py.FS.writeFile(`/home/pyodide/py/${n}.py`, await (await fetch(new URL(`py/${n}.txt?v=${V}`, base))).text())),
    ...DATA.map(async n => py.FS.writeFile(`/home/pyodide/data/${n}`, new Uint8Array(await (await fetch(new URL(`data/${n}?v=${V}`, base))).arrayBuffer()))),
  ]);
  py.runPython(`import os, sys\nos.chdir('/home/pyodide')\nsys.path.insert(0, '/home/pyodide/py')\nimport web_api`);
  say('Ready', 100);
})();
ready.catch(e => postMessage({ type: 'fatal', error: String(e && e.message || e) }));

onmessage = async ({ data }) => {
  const { id, cmd, args } = data;
  try {
    await ready;
    const api = py.pyimport('web_api');
    let out;
    if (cmd === 'convert') out = api.portal_from_layout(args.raw);
    else if (cmd === 'analyse') out = api.analyse(args.text, JSON.stringify(args.opts));
    else if (cmd === 'bullet') out = api.check_bullet(args.text, args.family);
    else throw new Error('unknown command ' + cmd);
    api.destroy && api.destroy();
    postMessage({ type: 'result', id, out });
  } catch (e) {
    let msg = String(e && e.message || e);
    const m = msg.match(/ValueError: ([^\n]+)\s*$/m);
    postMessage({ type: 'result', id, error: m ? m[1] : msg.split('\n').slice(-2).join(' ') });
  }
};
