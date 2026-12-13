import { pdfToLayoutText } from './layout.js?v=2026-12-13b';
// Release version (13 Dec 2026 deploy audit): bump it on every upload so browsers fetch the new py/ and data/ files together.
export const VERSION = '2026-12-13b';

const PDFJS = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem('rc_' + k)) ?? d; } catch { return d; } },
                set(k, v) { try { localStorage.setItem('rc_' + k, JSON.stringify(v)); } catch {} } };

// ------------------------------------------------------------------ roles (what the data says screens look for)
const ROLES = [
  { fam: 'SDE', name: 'Software (SDE)', group: 'tech', short: 'CGPA, coding contests, awards and internship quality decide these screens. JD keywords do not.' },
  { fam: 'Quant/Trading', name: 'Quant / trading', group: 'tech', short: 'CGPA first, then olympiads and awards, CP rating and internship tier.' },
  { fam: 'Consulting/Strategy/Business', name: 'Consulting / business', group: 'business', short: 'Strong PORs (where the resume alone shortlists), CGPA and work that matches the JD.' },
  { fam: 'Product', name: 'Product', group: 'business', short: 'Product, business and data work with real numbers that matches the JD. CGPA mattered at some screens (nobody below 8.0), not at others.' },
  { fam: 'Data/Analytics/AI', name: 'Data / analytics / AI', group: 'business', short: 'A good internship that fits the JD, JD-matching work and CGPA.' },
  { fam: 'Core/Hardware', name: 'Core engineering', group: 'tech', short: 'CGPA and XII, plus hands-on core work: CAD, FEA, circuits, embedded, process.' },
  { fam: 'Finance/Risk', name: 'Finance / risk', group: 'business', short: 'Few companies in the data (3), so treat results as rough.' },
];
const roleOf = fam => ROLES.find(r => r.fam === fam);
// Product is one general family (13 Dec 2026): APM profiles 242 and 056 (resume only), another Associate
// Program Manager 101, Product Analyst 102, Product Analyst 252 and an Associate Product Specialist 205
// (resume, then a test). APM profile 141 shortlisted from a case-study deck and is left out. The two product analyst screens
// (Product in the model) are also listed under Data / analytics / AI, scored the same way.
const ALSO_DATA = [102, 252];
// 13 Dec 2026: the two Data/Analytics/AI profiles whose JDs are closest to the product JDs (scripts/product_pool_test.py)
// are also listed under Product. They stay Data in the model and are scored as themselves.
const ALSO_PRODUCT = [49, 240];
// 13 Dec 2026: interview lists from channeli notices where a test was given to (almost) every applicant first -
// their shortlist mostly reflects the test, not the resume (interview_notices_summary_13dec.csv, '~all').
const TEST_ALL = [2, 40, 104, 135, 245, 255, 268, 274, 329, 380];
// 13 Dec 2026 (Shabad): no interview list published - the students who got the offer count as the interview list.
const OFFER_AS_LIST = [143, 288, 363];   // offered students counted as the interview list

// ------------------------------------------------------------------ Python engine (Web Worker)
const worker = new Worker(new URL(`./py-worker.js?v=${VERSION}`, import.meta.url), { type: 'module' });
let engineReady = false, engineError = null, reqId = 0;
const pending = new Map();
worker.onmessage = ({ data }) => {
  if (data.type === 'progress') {
    engineReady = data.pct >= 100;
    $('#engine').innerHTML = engineReady ? 'Checker ready · <b>runs in your browser</b>' : `${esc(data.stage)}… ${data.pct}%`;
    document.dispatchEvent(new CustomEvent('engine'));
  } else if (data.type === 'fatal') {
    engineError = data.error;
    $('#engine').textContent = /fetch|import|network|load/i.test(data.error) ? 'Could not load the checker. Check your internet connection and reload the page (some college or office networks block cdn.jsdelivr.net; mobile data usually works).' : 'Could not start the checker: ' + data.error;
    document.dispatchEvent(new CustomEvent('engine'));
  } else if (data.type === 'result') {
    const p = pending.get(data.id); pending.delete(data.id);
    data.error ? p.reject(new Error(data.error)) : p.resolve(data.out);
  }
};
const call = (cmd, args) => new Promise((resolve, reject) => { const id = ++reqId; pending.set(id, { resolve, reject }); worker.postMessage({ id, cmd, args }); });

let pdfjs = null;
async function getPdfjs() {
  if (!pdfjs) {
    pdfjs = await import(PDFJS + 'pdf.min.mjs');
    pdfjs.GlobalWorkerOptions.workerSrc = PDFJS + 'pdf.worker.min.mjs';
  }
  return pdfjs;
}

// ------------------------------------------------------------------ state
const S = { raw: null, head: null, jd: '', fam: store.get('fam', null), company: null, selection: null,
            verified: null, months: null, sems: null, tiers: [], last: null };
let meta = null, bench = null, peers = null;
fetch(new URL(`../data/benchmarks.json?v=${VERSION}`, import.meta.url)).then(r => r.json()).then(b => { bench = b; }).catch(() => {});
// 13 Dec 2026 (Shabad): Two geoscience roles have no 'not shortlisted' students, so no score - peer comparison only.
// They are listed under Core like other companies (data/peer_companies.json, built by scripts/build_peer_companies.py).
function addPeers() {
  if (!meta || !peers || meta.companies.some(c => c.peer)) return;
  meta.companies.push(...peers); if (S.fam) renderCompanies();
}
fetch(new URL(`../data/peer_companies.json?v=${VERSION}`, import.meta.url)).then(r => r.json()).then(p => { peers = p; addPeers(); }).catch(() => {});
fetch(new URL(`../data/ui_meta.json?v=${VERSION}`, import.meta.url)).then(r => r.json()).then(m => {
  meta = m; $('#nres').textContent = m.n_resumes.toLocaleString('en-IN'); renderRoles(); renderBuilder(); addPeers();
});

// ------------------------------------------------------------------ routing
function route() {
  const b = location.hash.startsWith('#build');
  $('#view-build').hidden = !b; $('#view-analyse').hidden = b;
  $('#tab-build').setAttribute('aria-current', b ? 'page' : 'false');
  $('#tab-analyse').setAttribute('aria-current', b ? 'false' : 'page');
  if (b) { const m = location.hash.match(/^#build-(\w+)/); if (m) showBStep(m[1]); }
}
addEventListener('hashchange', route);

function go(n) {
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('on', +p.dataset.p === n));
  document.querySelectorAll('#steps li').forEach(li => { const s = +li.dataset.s; li.className = s === n ? 'on' : s < n ? 'done' : ''; });
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
document.querySelectorAll('[data-go]').forEach(b => b.onclick = () => go(+b.dataset.go));
// 13 Dec 2026: finished steps in the progress line can be clicked to go back (e.g. change company after a report).
document.querySelectorAll('#steps li').forEach(li => li.onclick = () => { if (li.classList.contains('done')) go(+li.dataset.s); });

// ------------------------------------------------------------------ step 1: resume + JD
const drop = $('#drop'), file = $('#file');
drop.onclick = () => file.click();
drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } };
drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) readResume(e.dataTransfer.files[0]); };
file.onchange = () => file.files[0] && readResume(file.files[0]);

function headerInfo(raw) {
  const lines = raw.split('\n');
  const first = lines.findIndex(l => /^\s{10,}(Education|Projects|Internships|Skills)\s*$/.test(l));
  const head = lines.slice(0, first < 0 ? 12 : first).map(l => l.trim().split(/\s{6,}/)[0]).filter(Boolean);
  const yi = head.findIndex(h => /^(UG|PG|PhD|Ph\.D\.?)\s*\(.*Semester\)/i.test(h));
  if (first < 0 || yi < 0) return null;
  const year = head[yi], program = head[yi + 1] && !head[yi + 1].includes(':') ? head[yi + 1] : '';
  const R = { I: 1, II: 2, III: 3, IV: 4, V: 5, VI: 6 };
  const m = year.match(/\((\w+) Year (\w+) Semester/);
  const done = m ? (R[m[1]] - 1) * 2 + R[m[2]] - 1 : null;
  const cg = raw.match(/Roorkee\s{2,}(\d{1,2}\.\d{1,3})\s*$/m);
  return { year, program, done, cgpa: cg ? cg[1] : null };
}

async function readResume(f) {
  const got = $('#got');
  got.innerHTML = `<div class="got"><span class="spinner"></span>Reading ${esc(f.name)}…</div>`;
  try {
    if (f.size > 10e6) throw new Error('This file is over 10 MB. A portal resume PDF is usually under 1 MB - download it again from the channeli portal.');
    let lib; try { lib = await getPdfjs(); } catch { throw new Error('Could not load the PDF reader. Check your internet connection and try again.'); }
    let raw; try { raw = await pdfToLayoutText(lib, new Uint8Array(await f.arrayBuffer())); }
    catch (e) { throw new Error(/no text found/i.test(e.message) ? e.message : /password/i.test(e.message) ? 'This PDF is password-protected. Download it again from the portal.' : 'This file could not be opened as a PDF. Download your resume again from the channeli portal.'); }
    const h = headerInfo(raw);
    if (!h) throw new Error('This does not look like a channeli placement-portal resume (no portal header or section headings found). Download the PDF from the portal, or use the builder.');
    S.raw = raw; S.head = h;
    got.innerHTML = `<div class="got"><span class="dot"></span><span><b>${esc(h.program || 'Programme not found')}</b> · ${esc(h.year)}${h.cgpa ? ` · CGPA ${esc(h.cgpa)}` : ''}</span></div>`;
    $('#next1').disabled = false;
  } catch (e) {
    S.raw = null; $('#next1').disabled = true;
    got.innerHTML = `<div class="got err"><span class="dot"></span><span>${esc(e.message)}</span></div>`;
  }
}
$('#next1').onclick = () => {
  if (jdBusy) { jdStatus('Still reading the job description – one moment, then press Next again.'); return; }
  S.jd = $('#jd').value; go(2);
};

// Job description (13 Dec 2026, Shabad): type / paste text, add PDFs (text layer; scanned pages are read by OCR) or images
// (screenshots / photos, read by OCR). Everything is read inside the browser - nothing is uploaded. OCR = tesseract.js,
// loaded from jsdelivr only when the first image or scanned PDF arrives.
const TESS = 'https://cdn.jsdelivr.net/npm/tesseract.js@7.0.0/dist/tesseract.esm.min.js';
let ocrWorker = null, jdBusy = 0;
const jdStatus = (msg, err) => { const el = $('#jdstatus'); el.textContent = msg || ''; el.style.color = err ? 'var(--bad)' : ''; };
function addJd(t) {
  t = (t || '').replace(/\r/g, '').replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  if (!t) return false;
  const box = $('#jd'); box.value = box.value.trim() ? box.value.trim() + '\n\n' + t : t;
  return true;
}
async function getOcr(note) {
  if (!ocrWorker) {
    note('Loading the text reader (first time only, a few MB)…');
    const T = (await import(TESS)).default;
    ocrWorker = await T.createWorker('eng', 1, { logger: m => { if (m.status === 'recognizing text') note(null, m.progress); } });
  }
  return ocrWorker;
}
async function toPng(src, minWidth = 1600) {   // decode in the browser, upscale small screenshots (OCR reads small text badly)
  const bmp = src instanceof HTMLCanvasElement ? src : await createImageBitmap(src);
  const k = Math.min(3, Math.max(1, minWidth / bmp.width), 4000 / Math.max(bmp.width, bmp.height));   // 13 Dec audit: cap at 4000 px
  const c = document.createElement('canvas'); c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
  const g = c.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.drawImage(bmp, 0, 0, c.width, c.height);
  return new Promise(r => c.toBlob(r, 'image/png'));
}
async function ocr(images, label) {
  let out = '';
  for (let k = 0; k < images.length; k++) {
    const head = images.length > 1 ? `${label} ${k + 1} of ${images.length}` : label;
    const note = (msg, p) => jdStatus(msg || `Reading ${head}… ${Math.round(100 * (p || 0))}%`);
    const w = await getOcr(note); note(null, 0);
    const { data } = await w.recognize(await toPng(images[k]));
    out += (data.text || '') + '\n\n';
  }
  return out;
}
async function pdfJd(f) {
  const lib = await getPdfjs();
  const doc = await lib.getDocument({ data: new Uint8Array(await f.arrayBuffer()), isEvalSupported: false }).promise;
  let t = '';
  for (let p = 1; p <= doc.numPages; p++) {
    const tc = await (await doc.getPage(p)).getTextContent();
    t += tc.items.map(i => i.str + (i.hasEOL ? '\n' : ' ')).join('') + '\n';
  }
  if (t.replace(/\s/g, '').length >= 40) return t;
  // No text layer (a scanned or photographed PDF): draw the pages and read them like images (first 5 pages).
  const pages = [];
  for (let p = 1; p <= Math.min(5, doc.numPages); p++) {
    const page = await doc.getPage(p), vp = page.getViewport({ scale: 2 });
    const c = document.createElement('canvas'); c.width = vp.width; c.height = vp.height;
    await page.render({ canvasContext: c.getContext('2d'), viewport: vp }).promise; pages.push(c);
  }
  return ocr(pages, 'scanned page');
}
async function addJdFiles(files) {
  files = [...files]; if (!files.length) return;
  jdBusy++; ['#jdfile-btn', '#jdimg-btn'].forEach(q => $(q).disabled = true);
  let added = 0, failed = [];
  try {
    for (const f of files) {
      try {
        let t;
        if (/\.pdf$/i.test(f.name) || f.type === 'application/pdf') { jdStatus(`Reading ${f.name}…`); t = await pdfJd(f); }
        else if (f.size > 25e6) { failed.push(`${f.name} (over 25 MB)`); continue; }
        else if (/^image\//.test(f.type) || /\.(png|jpe?g|webp|gif|bmp|heic|heif)$/i.test(f.name)) t = await ocr([f], 'image');
        else if (/\.txt$/i.test(f.name) || f.type === 'text/plain') t = await f.text();
        else { failed.push(`${f.name} (not a PDF, image or text file)`); continue; }
        if (addJd(t)) added++; else failed.push(`${f.name} (no text found)`);
      } catch (e) {
        failed.push(`${f.name || 'pasted image'} (${/decode|source image|InvalidState/i.test(e.message) ? 'could not open this image; try a PNG or JPG screenshot' : e.message})`);
      }
    }
  } finally {
    jdBusy--; ['#jdfile-btn', '#jdimg-btn'].forEach(q => $(q).disabled = false);
  }
  jdStatus((added ? `Added text from ${added} file${added > 1 ? 's' : ''} to the box. Check it and fix anything read wrongly.` : '')
    + (failed.length ? ` Could not read: ${failed.join('; ')}.` : ''), !added && failed.length);
}
$('#jdfile-btn').onclick = () => $('#jdfile').click();
$('#jdimg-btn').onclick = () => $('#jdimg').click();
$('#jdfile').onchange = async e => { await addJdFiles(e.target.files); e.target.value = ''; };
$('#jdimg').onchange = async e => { await addJdFiles(e.target.files); e.target.value = ''; };
$('#jd').addEventListener('paste', e => {   // a pasted screenshot is read; pasted text goes in as usual
  const imgs = [...(e.clipboardData?.files || [])].filter(f => /^image\//.test(f.type));
  if (imgs.length) { e.preventDefault(); addJdFiles(imgs); }
});
$('#jd').addEventListener('dragover', e => { if (e.dataTransfer?.types?.includes('Files')) e.preventDefault(); });
$('#jd').addEventListener('drop', e => { if (e.dataTransfer?.files?.length) { e.preventDefault(); addJdFiles(e.dataTransfer.files); } });

// ------------------------------------------------------------------ step 2: role + company
function renderRoles() {
  $('#roles').innerHTML = ROLES.map(r => `<button class="role" type="button" data-fam="${esc(r.fam)}" aria-pressed="${S.fam === r.fam}">
    <b>${esc(r.name)}</b></button>`).join('');
  document.querySelectorAll('#roles .role').forEach(b => b.onclick = () => { S.fam = b.dataset.fam; store.set('fam', S.fam); $('#cq').value = ''; $('#cq-help').textContent = ''; renderRoles(); renderCompanies(); });
  if (S.fam) renderCompanies();
}
function renderCompanies() {
  $('#company-box').hidden = false;
  const list = meta.companies.filter(c => c.role_family === S.fam || (S.fam === 'Data/Analytics/AI' && ALSO_DATA.includes(c.company_no)) || (S.fam === 'Product' && ALSO_PRODUCT.includes(c.company_no))).sort((a, b) => a.company_role.localeCompare(b.company_role));
  const prev = $('#company').value;
  $('#company').innerHTML = `<option value="">No specific company</option>` + list.map(c => `<option value="${c.company_no}">${esc(c.company_role)}</option>`).join('')
    + `<option value="new">A company not in this list</option>`;
  if (prev && [...$('#company').options].some(o => o.value === prev)) $('#company').value = prev;
  $('#company').onchange = () => { $('#cq').value = ''; $('#cq-help').textContent = ''; onCompany(); }; onCompany();
}
// Company search (13 Dec 2026, Shabad): type a company and pick it directly - the role is set from the company.
const norm = t => (t || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
let cqHits = [], cqAt = -1;
function companyHits(q) {
  const toks = norm(q).split(' ').filter(Boolean); if (!toks.length || !meta) return [];
  return meta.companies.map(c => ({ c, n: norm(c.company_role) }))
    .filter(x => toks.every(t => x.n.includes(t)))
    .sort((x, y) => (y.n.startsWith(toks[0]) - x.n.startsWith(toks[0])) || x.c.company_role.localeCompare(y.c.company_role))
    .slice(0, 40).map(x => x.c);
}
function showHits() {
  const q = $('#cq').value, list = $('#cq-list');
  cqHits = companyHits(q); cqAt = cqHits.length ? 0 : -1;
  if (!q.trim()) { list.hidden = true; $('#cq').setAttribute('aria-expanded', 'false'); return; }
  list.innerHTML = cqHits.length
    ? cqHits.map((c, i) => `<li role="option" id="cq-${i}" data-i="${i}" aria-selected="${i === cqAt}"><span>${esc(c.company_role)}</span><small>${esc((roleOf(c.role_family) || {}).name || c.role_family)}</small></li>`).join('')
    : `<li class="none">No company in our data matches “${esc(q.trim())}”. Pick the role below and choose “A company not in this list”.</li>`;
  list.hidden = false; $('#cq').setAttribute('aria-expanded', 'true');
  list.querySelectorAll('li[data-i]').forEach(li => li.onmousedown = e => { e.preventDefault(); pickCompany(cqHits[+li.dataset.i]); });
}
function moveHit(d) {
  if (!cqHits.length) return; cqAt = (cqAt + d + cqHits.length) % cqHits.length;
  $('#cq-list').querySelectorAll('li[data-i]').forEach(li => li.setAttribute('aria-selected', +li.dataset.i === cqAt));
  $('#cq-' + cqAt)?.scrollIntoView({ block: 'nearest' }); $('#cq').setAttribute('aria-activedescendant', 'cq-' + cqAt);
}
function pickCompany(c) {
  if (!c) return;
  S.fam = c.role_family; store.set('fam', S.fam); renderRoles();
  $('#company').value = String(c.company_no); onCompany();
  $('#cq').value = c.company_role; $('#cq-list').hidden = true; $('#cq').setAttribute('aria-expanded', 'false');
  $('#cq-help').textContent = `Role set to ${(roleOf(c.role_family) || {}).name || c.role_family}. You can change the company or role below.`;
}
$('#cq').addEventListener('input', showHits);
$('#cq').addEventListener('focus', () => { if ($('#cq').value.trim() && !cqHits.length) showHits(); });
$('#cq').addEventListener('blur', () => setTimeout(() => { $('#cq-list').hidden = true; $('#cq').setAttribute('aria-expanded', 'false'); }, 120));
$('#cq').addEventListener('keydown', e => {
  if (e.key === 'ArrowDown') { e.preventDefault(); if ($('#cq-list').hidden) showHits(); else moveHit(1); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); moveHit(-1); }
  else if (e.key === 'Enter') { e.preventDefault(); if (cqAt >= 0) pickCompany(cqHits[cqAt]); }
  else if (e.key === 'Escape') { $('#cq-list').hidden = true; $('#cq').setAttribute('aria-expanded', 'false'); }
});

const SEL = [['resume_only', 'Resume only'], ['resume+test', 'Resume, then an online test'], ['unsure', 'Not sure']];
function onCompany() {
  const v = $('#company').value;
  S.company = v && v !== 'new' ? +v : null;
  const c = meta.companies.find(x => x.company_no === S.company);
  $('#newco').hidden = !!S.company;
  $('#company-help').innerHTML = c && c.peer
    ? `Peer comparison only: ${esc(c.note)} With no one turned away, there is no rank to give - you will see how you compare with these ${c.n} students.`
    : c
    ? `${c.n.toLocaleString('en-IN')} past applicants · ${c.selection_process === 'resume_only' ? 'shortlisted on the resume alone' : 'resume screen, then a test'} · ${Math.round(100 * c.shortlist_rate)}% moved past the resume stage.`
      + (S.fam === 'Data/Analytics/AI' && ALSO_DATA.includes(c.company_no) ? ' A product analyst role: scored with the other product screens.' : '')
      + (S.fam === 'Product' && ALSO_PRODUCT.includes(c.company_no) ? ' A business analyst role close to product: its JD asks for much the same abilities as product JDs.' : '')
    : `You will be compared with all past ${S.fam === 'Product' ? 'product role' : esc(roleOf(S.fam).name)} applicants${S.jd.trim() ? ', using your JD' : ' (paste the JD in step 1 for sharper advice)'}.`
      + (v === 'new' ? '' : ' Pick a company above for a company-specific rank.');
  if (!S.company) {
    $('#sel').innerHTML = SEL.map(([k, l]) => `<button class="chip" type="button" data-k="${k}" aria-pressed="${S.selection === k}">${l}</button>`).join('');
    $('#sel').querySelectorAll('.chip').forEach(b => b.onclick = () => { S.selection = b.dataset.k; onCompany(); });
  }
  $('#next2').disabled = !S.fam;
}
$('#next2').onclick = () => { renderTime(); go(3); };

// ------------------------------------------------------------------ step 3: time
const MONTHS = [[0, 'Under a month'], [1, '1 month'], [2, '2 months'], [3, '3 months'], [4, '4 months'], [6, 'More than 4 months']];
const CAN_DO = m => m < 1 ? 'Only rewording what is already on your resume.'
  : m < 2 ? 'Rewording, plus time for one new project (and a competition).'
  : m <= 4 ? 'Rewording, new projects and a new position of responsibility.'
  : 'Rewording, new projects, a new position of responsibility and a new internship.';
function chips(el, opts, cur, set) {
  el.innerHTML = opts.map(([k, l]) => `<button class="chip" type="button" data-k="${k}" aria-pressed="${String(cur) === String(k)}">${l}</button>`).join('');
  el.querySelectorAll('.chip').forEach(b => b.onclick = () => { set(b.dataset.k); renderTime(); });
}
function renderTime() {
  chips($('#verified'), [['yes', 'Yes, it is verified'], ['no', 'No, not yet']], S.verified, k => S.verified = k);
  $('#time-box').hidden = S.verified !== 'no';
  chips($('#months'), MONTHS, S.months, k => S.months = +k);
  $('#months-help').textContent = S.months == null ? '' : 'What you can still change: ' + CAN_DO(S.months);
  chips($('#sems'), [[0, 'None'], [1, '1'], [2, '2'], [3, '3'], [4, '4']], S.sems, k => S.sems = +k);
  $('#sems-help').innerHTML = semsHelp();
  $('#run').disabled = !(S.verified === 'yes' || (S.verified === 'no' && S.months != null && S.sems != null));
}
// How far CGPA can move: every remaining graded semester at SGPA 10.0 is the ceiling (semesters done come from the portal header).
function semsHelp() {
  if (S.sems == null) return '';
  if (S.sems === 0) return 'CGPA is fixed for this application.';
  const cg = S.head && +S.head.cgpa, done = S.head && S.head.done;
  if (!cg || !done) return 'Your portal header does not show your CGPA or year, so the page cannot work out how far your CGPA can move.';
  const max = (cg * done + 10 * S.sems) / (done + S.sems);
  const g = Math.min(10, cg + 1), real = (cg * done + g * S.sems) / (done + S.sems);
  return `You have ${done} graded semesters done (portal header: “${esc(S.head.year)}”). Even with 10.0 SGPA in all ${S.sems}, `
    + `your CGPA can go from ${cg.toFixed(2)} to <b>at most ${max.toFixed(2)}</b>.`
    + (g < 10 ? ` A realistic SGPA of ${g.toFixed(1)} gives about ${real.toFixed(2)}.` : '');
}

// ------------------------------------------------------------------ run
$('#run').onclick = () => analyse();
async function analyse() {
  go(4);
  const res = $('#result');
  const wait = () => res.innerHTML = `<div class="card"><span class="spinner"></span>${engineReady ? 'Comparing your resume with past applicants…' : esc($('#engine').textContent) + ' (first visit takes a little longer)'}</div>`;
  wait(); document.addEventListener('engine', wait);
  const peer = meta.companies.find(x => x.peer && x.company_no === S.company) || null;
  const opts = {
    family: S.fam, company_no: peer ? null : S.company, selection: peer ? null : S.selection === 'unsure' ? null : S.selection, peer,
    jd: S.jd, months_left: S.verified === 'yes' ? 0 : S.months, locked: S.verified === 'yes',
    semesters_left: S.verified === 'yes' ? 0 : S.sems, tiers: S.tiers,
  };
  try {
    const text = await call('convert', { raw: S.raw });
    const r = JSON.parse(await call('analyse', { text, opts }));
    S.last = r; renderResult(r, opts);
    res.insertAdjacentHTML('afterbegin', `<div class="redo"><button class="btn ghost" type="button" data-go="2">Change role or company</button><button class="btn ghost" type="button" data-go="3">Change time left</button></div>`);
    res.querySelectorAll('.redo [data-go]').forEach(b => b.onclick = () => go(+b.dataset.go));
  } catch (e) {
    res.innerHTML = `<div class="warn"><b>Something went wrong.</b> ${esc(e.message)}</div><button class="btn ghost" data-go="3">Back</button>`;
    res.querySelector('[data-go]').onclick = () => go(3);
  } finally { document.removeEventListener('engine', wait); }
}

// ------------------------------------------------------------------ result
const STEP_FOR = { por: 'pors', numbers: 'bullets', jd_internship: 'internships', jd_projects: 'projects', por_numbers: 'pors', project: 'projects',
  award: 'awards', internship: 'internships', cp: 'awards', cgpa: 'education', core_project: 'projects' };
const WHEN_ORDER = w => /now/.test(w) ? 0 : /semester/.test(w) ? 5 : parseFloat(w) || 9;
const pct = x => `${Math.round(x)}%`;
const orgOf = h => ((h.split('|')[1] || h).split(/\s{2,}/)[0] || '').trim();

function renderResult(r, opts) {
  const sc = r.score, ad = r.advice, fam = roleOf(opts.family);
  const warns = [];
  // 13 Dec 2026 (Shabad): no caution boxes on the report - not for any role, company or resume. The old company / role
  // warnings are in _work/backup_before_deploy_audit_13dec/app_before_no_warnings.js.

  if (opts.peer) {
    const p = opts.peer, P = sc.parsed || {}, cg = +P.cgpa;
    const cgTxt = isNaN(cg) ? 'We could not read your CGPA.' : cg < p.cgpa_p25 ? `Your CGPA ${esc(P.cgpa)} is below most of them (under their lower quarter).` :
      cg >= p.cgpa_median ? `Your CGPA ${esc(P.cgpa)} is at or above their median.` : `Your CGPA ${esc(P.cgpa)} is within their middle half, below the median.`;
    $('#result').innerHTML = `<div class="hero"><div class="a"><h2>Peer comparison instead of a score</h2><p>${esc(p.note)} Nobody was turned away, so the data cannot tell a stronger resume from a weaker one here. The core-engineering model also gives geology and geophysics work little credit.</p></div>
      <div class="b"><h3>What ${esc(p.company_role)}'s ${p.n} students looked like</h3><ul class="tight">
      <li>Middle half of their CGPAs: ${p.cgpa_p25.toFixed(1)}–${p.cgpa_p75.toFixed(1)} (median ${p.cgpa_median.toFixed(1)}). ${cgTxt}</li>
      <li>${p.ml_mentions} of ${p.n} mention machine-learning work.</li>
      <li>Half of them put a number in at least ${p.pct_numbers_median}% of their bullets; typical resume: ${p.internships_median} internships, ${p.projects_median} projects.</li>
      <li>Programmes: ${p.programmes.map(([k, v]) => `${esc(k)} ${v}`).join(', ')}.</li>
      <li>${p.n_offers} ${p.n_offers === 1 ? 'student was' : 'students were'} offered the role.</li></ul>
      <p class="small mut">Your resume: CGPA ${esc(P.cgpa)}, ${esc(P.n_internships)} internships, ${esc(P.n_projects)} projects.</p></div></div>
      ${planHTML(ad, true)}`;
    bindResult(); return;
  }
  if (r.geo_core) {
    $('#result').innerHTML = `${warns.map(w => `<div class="warn">${w}</div>`).join('')}
      <div class="hero"><div class="a"><h2>Peer comparison instead of a score</h2><p>The core-engineering model reads CAD, FEA and circuits. It gives geology and geophysics work no credit yet, so a rank here would mislead you.</p></div>
      <div class="b"><h3>What interviewed geoscience students looked like</h3><ul class="tight">
      <li>One geoscience role in the data interviewed 16 students: middle half of their CGPAs ${(g => g ? `${g.cgpa_p25.toFixed(1)}–${g.cgpa_p75.toFixed(1)} (median ${g.cgpa_median.toFixed(1)})` : '7.3–8.2 (median 7.8)')(meta.companies.find(x => x.peer && x.company_no === 320))}.</li>
      <li>Most of the 16 mention machine-learning work.</li><li>Half of them put a number in at least 36% of their bullets.</li></ul>
      <p class="small mut">Your resume: CGPA ${esc(sc.parsed.cgpa)}, ${esc(sc.parsed.n_internships)} internships, ${esc(sc.parsed.n_projects)} projects.</p></div></div>
      ${planHTML(ad, true)}
      ${reviewHTML(r.review)}`;
    bindResult(); return;
  }

  // Guard: if no internship, project, position of responsibility or award was read, the PDF was most likely not read
  // correctly (or the resume is empty). A rank would then be false, so none is shown.
  const P0 = sc.parsed || {};
  if (!(+P0.n_internships) && !(+P0.n_projects) && !(+P0.n_por) && !(+P0.n_awards)) {
    $('#result').innerHTML = `<div class="warn"><b>We could not read your internships, projects, positions of responsibility or awards from this PDF.</b>
      If your resume has them, the PDF was not read correctly, and any rank would be wrong, so none is shown. Download the resume again from the
      channeli portal and retry, or use the <a href="#build">resume guide</a>.</div>
      <div class="card"><h3>What we read from your resume</h3>${parsedHTML(sc.parsed)}</div>`;
    bindResult(); return;
  }
  const after = ad.all_rewording_together;
  $('#result').innerHTML = `${warns.map(w => `<div class="warn">${w}</div>`).join('')}
  <div class="hero">
    <div class="a">
      <div class="kick">Your rank · ${opts.company_no ? esc(sc.job) : $('#company').value === 'new' ? `a new ${esc(fam ? fam.name : opts.family)} company` : `all ${esc(fam ? fam.name : opts.family)} companies`}</div>
      <div class="big">${pct(sc.percentile_in_pool)}</div>
      <p style="margin:.3em 0 0">of past applicants ranked below your resume.</p>
      <div class="bar light"><i class="hi" style="width:${sc.percentile_in_pool}%"></i></div>
    </div>
    <div class="b">
      <h3>Estimated chance to clear the resume screen</h3>
      ${(() => { const sel = selectedChance(opts, r), top = 1.25 * Math.max(ad.chance_now, after ? after.chance_after : 0, sel ? sel.v : 0, 1);
        return lane('You, now', ad.chance_now, false, top)   // 'Average applicant' bar removed (Shabad, 13 Dec): future pools differ
          + (sel && sel.v != null ? lane('Offered students', sel.v, false, top) : '')
          + (after ? lane('After all rewording', after.chance_after, true, top) : '')
          + `<p class="small mut">Chance = the pool's shortlist rate × how past applicants at your rank did. Ranks move faster than chances because past applicants' scores sit close together.${!sel ? '' : sel.v != null ? ` Offered students = the ${sel.n.toLocaleString('en-IN')} past applicants ${sel.who} who got an offer (offered by the company or accepted by the student), with the same estimate averaged over them.` : ` Fewer than ${bench.min_n} past applicants ${sel.who} got an offer, so their bar isn't shown.`}</p>`; })()}
    </div>
  </div>
  ${benchHTML(sc.percentile_in_pool, opts.company_no)}
  ${planHTML(ad)}
  <div class="cols">
    <div class="card"><h3>Helping you most</h3>${drivers(sc.helps_most, true)}<h3 style="margin-top:16px">Holding you back most</h3>${drivers(sc.hurts_most, false)}
      <p class="small mut">Compared with the average applicant to this job (${sc.model === 'tech' ? 'tech' : 'business'} model).</p></div>
    <div class="card"><h3>What we read from your resume</h3>${parsedHTML(sc.parsed)}${tiersHTML(sc.internships_with_guessed_tier)}</div>
  </div>
  ${r.nearest && r.nearest.length ? nearestHTML(r.nearest) : ''}
  ${reviewHTML(r.review)}`;
  bindResult();
}
function benchHTML(you, cno) {
  const b = bench && cno ? bench.companies[String(cno)] : null;
  if (!b) return '';
  const s = b.shortlisted, o = b.offered, has = g => g && g.median != null;
  if (!has(s) && !has(o)) return '';
  const name = esc(b.company_role.split(' (')[0]);
  const ys = Math.round(you), gap = has(s) ? ys - s.median : null;
  const num = (c, l, g) => `<div><span><i style="background:${c}"></i>${l}</span><b>${has(g) ? g.median + '%' : '–'}</b></div>`;
  const band = (g, cls) => has(g) ? `<div class="bd ${cls}" style="left:${g.p25}%;width:${Math.max(1, g.p75 - g.p25)}%"></div>` : '';
  return `<div class="bm"><h3>How you compare with students ${name} picked</h3>
    <div class="nums">${num('var(--ink)', 'You', { median: ys })}${num('var(--blue)', `Shortlisted (${s.n})`, s)}${num('var(--good)', `Offered (${o.n})`, o)}</div>
    <div class="sc" aria-hidden="true"><div class="tr"></div>${band(s, 's')}${band(o, 'o')}<div class="you" style="left:${ys}%"></div>
      <span class="ax" style="left:0">0%</span><span class="ax" style="right:0">100%</span></div>
    <p>Numbers are ranks in the same pool of past applicants: the middle rank of each group, with the shaded bar showing where the middle half of that group sat.
    ${gap == null ? '' : gap >= 0 ? `You're ${gap} points above the typical shortlisted student.` : `You're ${-gap} points below the typical shortlisted student, and that's the gap to close first.`}
    ${has(o) ? '' : ` Fewer than ${bench.min_n} students got an offer here, so their rank isn't shown.`}</p>
    <p class="small">Offered students don't rank higher than shortlisted ones in most companies: past the resume screen, tests and interviews decide. These ranks come from the same data the model learned from, so they flatter the shortlisted and offered groups slightly.</p></div>`;
}
// Third bar (13 Dec 2026, Shabad): the same chance estimate averaged over past students who got an OFFER (offered by the
// company / accepted by the student) - at the picked company, or across every company of the role (same family pool and
// screen as 'You, now'). v = null when fewer than min_n got an offer (bar hidden, note says so).
function selectedChance(opts, r) {
  if (!bench) return null;
  let g, who;
  if (opts.company_no) {
    const b = bench.companies[String(opts.company_no)];
    if (!b) return null;
    g = b.offered_chance; who = `to ${b.company_role.split(' (')[0]}`;
  } else {
    const f = bench.families && bench.families[`${opts.family}|${r.selection_used}`];
    const ro = roleOf(opts.family);
    g = f && f.offered_chance; who = `to the ${f && f.companies ? f.companies + ' ' : ''}${ro ? ro.name : opts.family} companies the checker covers`;
  }
  return g ? { v: g.chance_mean ?? null, n: g.n, who } : null;
}
function lane(label, v, hi, top) {
  return `<div class="lane"><span>${label}</span><div class="bar"><i class="${hi ? 'hi' : ''}" style="width:${Math.min(100, 100 * v / top)}%"></i></div><b>${v.toFixed(0)}%</b></div>`;
}
function planHTML(ad, plain) {
  if (ad.note) return `<div class="card"><h2>Your plan</h2><p>${esc(ad.note)}</p></div>`;
  const acts = ad.actions.slice().sort((a, b) => WHEN_ORDER(a.when) - WHEN_ORDER(b.when) || b.rank_gain_pts - a.rank_gain_pts);
  const max = Math.max(1, ...acts.map(a => a.rank_gain_pts));
  return `<h2>Your plan, in the order you can do it</h2>
  ${acts.length ? '' : '<p>No change you can still make moves your rank by more than half a point. Put the time into the test and interviews.</p>'}
  <div class="acts">${acts.map(a => `<div class="act"><div>
      <span class="when">${esc(a.when)}</span><h3>${esc(a.action)}</h3><p style="margin:.4em 0">${esc(a.how)}</p>
      <a href="#build-${STEP_FOR[a.id] || 'bullets'}">Show me how →</a></div>
      ${plain ? '' : `<div class="gain">+${a.rank_gain_pts.toFixed(1)}<small>rank points</small><div class="bar"><i style="width:${100 * a.rank_gain_pts / max}%"></i></div><small>chance → ${a.chance_after.toFixed(0)}%</small></div>`}</div>`).join('')}</div>
  <div class="cols">
    <div><h3>Low value for this job</h3><ul class="tight">${ad.not_worth_it.map(x => `<li>${esc(x)}</li>`).join('') || '<li>Nothing flagged.</li>'}</ul></div>
    <div><h3>Fixed for this application</h3><ul class="tight">${ad.cannot_change.map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>
  </div>
  <p class="small mut">Each gain is a what-if: your resume re-scored with that one change, capped at what the top 10% of past applicants had. They show direction and size, not promises — and only claim work you really did.</p>`;
}
const FIXED = /department|programme|Class X|olympiad/i;   // 13 Dec 2026 deploy audit: traits a student cannot change
function drivers(list, good) {
  list = list.filter(([k]) => !/JEE/i.test(k));   // 13 Dec 2026 (Shabad): JEE ranks are no longer allowed on resumes - never shown
  if (!list.length) return '<p class="mut small">Nothing stands out.</p>';
  const m = Math.max(...list.map(x => Math.abs(x[1])));
  return list.map(([k, v]) => `<div class="lane" style="grid-template-columns:minmax(0,1fr) 90px"><span>${esc(k)}${FIXED.test(k) ? ' <small class="mut">(fixed – past companies\' pattern, not something to fix)</small>' : ''}</span><div class="bar"><i style="width:${100 * Math.abs(v) / m}%;background:var(${good ? '--good' : '--bad'})"></i></div></div>`).join('');
}
function parsedHTML(p) {
  const rows = [['Programme', p.program_full], ['CGPA', p.cgpa], ['Class XII', p.class_xii_pct != null ? p.class_xii_pct + '%' : '—'],
    ['Internships', p.n_internships], ['Projects', p.n_projects], ['PORs', p.n_por], ['Awards', p.n_awards],
    ['Best internship tier', p.best_intern_tier >= 5 ? 'no internship' : p.best_intern_tier], ['Codeforces/CodeChef rating', p.cf_max_rating ?? '—']];
  return `<table>${rows.map(([k, v]) => `<tr><td>${k}</td><td><b>${esc(v ?? '—')}</b></td></tr>`).join('')}</table>
  <p class="small mut">If something is wrong here, the portal PDF may differ from the usual template — tell the placement team.</p>`;
}
function tiersHTML(list) {
  if (!list || !list.length) return '';
  return `<h3 style="margin-top:16px">Internship tiers we guessed</h3>
  <p class="small mut">These organisations are not in our table, so we assumed tier 3. Set the right tier and re-run: 1 = top brand / unicorn, 2 = large firm, PSU, funded start-up or IIT professor, 3 = small start-up, 4 = pay-to-intern certificate programme.</p>
  ${list.map((h, i) => `<label class="q small" for="t${i}">${esc(orgOf(h))}</label><select id="t${i}" data-org="${esc(orgOf(h))}">
    ${[1, 2, 3, 4].map(t => `<option ${t === 3 ? 'selected' : ''}>${t}</option>`).join('')}</select>`).join('')}
  <div style="margin-top:12px"><button class="btn ghost" id="retier">Re-run with these tiers</button></div>`;
}
function nearestHTML(n) {
  return `<h2 style="margin-top:28px">Closest companies in the data</h2>
  <p class="mut">Past companies whose JDs ask for the most similar abilities, with your rank in their real applicant pools.</p>
  <div class="scroll"><table><tr><th>Company</th><th>Your rank</th><th>Your chance</th><th>Pool average</th></tr>
  ${n.map(x => `<tr><td>${esc(x.company)}<div class="small mut">${x.pool_size} applicants · ${x.selection === 'resume_only' ? 'resume only' : 'resume + test'}</div></td><td>${pct(x.rank)}</td><td>${pct(x.chance)}</td><td>${pct(x.pool_rate)}</td></tr>`).join('')}</table></div>`;
}
// 'Section by section' v2 (13 Dec 2026): every entry is read against THIS job and compared with entries of students the same
// screen shortlisted (data/entry_benchmarks.json). A verdict, tip or tag appears only where the signal behind it separated
// shortlisted from not-shortlisted applicants of the same profile in the training data (scripts/entry_signal_check.py).
function reviewHTML(rv) {
  if (!rv || !rv.sections) return '';
  const SECL = { internship: 'internships', project: 'projects', por: 'pors', award: 'awards', publication: 'projects' };
  const VD = { strong: 'Strong match', ok: 'Partial match', weak: 'Weak match' };
  const tag = t => t ? `<span class="tg ${t === 'strong evidence' ? 'strong' : ''}">${esc(t)}</span>` : '';
  const shows = e => e.proves.length ? 'Shows ' + e.proves.map(p => `<b>${esc(p.ability)}</b>${p.words.length ? ` <span class="mut">(${p.words.map(esc).join(', ')})</span>` : ''}`).join(' · ')
    : '<span class="mut">None of the abilities this review reads (technical, data, product, business, leadership, communication, ownership, research, problem solving, design) shows in its words.</span>';
  const entry = (S, e) => {
    const bits = [];
    if (e.tier) bits.push(`Internship ${esc(e.tier_label)}${e.tier_guessed ? ' <span class="mut">(guessed: organisation not in our table)</span>' : ''}`);
    if (e.kind === 'research_project') bits.push('counted as a research internship');
    if (e.por && e.por.activity) bits.push('an activity, not a role: it counts as skill evidence, not as a position of responsibility');
    else if (e.por) bits.push([`Level: ${esc(e.por.level)}`, esc(e.por.scope), ...e.por.scale.map(esc), e.por.months ? `${Math.round(e.por.months)} months` : ''].filter(Boolean).join(' · '));
    const fl = (e.flags || []).map(f => `<span class="flagc">${esc(f)}</span>`).join('') + (e.thin ? '<span class="flagc" style="color:var(--bad)">no real description</span>' : '');
    const g = e.gap ? `<p class="rv-gap">Missing for this job: <b>${esc(e.gap.ability)}</b>. If this work really involved it, say so${e.gap.from_jd ? " in the JD's own words" : ', for example'}: ${e.gap.words.map(w => `“${esc(w)}”`).join(', ')}. Only if true – it has to survive the interview.</p>` : '';
    return `<div class="rv-e"><div class="rv-h"><span><b>${esc(e.header || '(bullet)')}</b>${e.closest ? ' <span class="small mut">· closest to this job</span>' : ''}</span>
      ${e.verdict ? `<span class="vd ${e.verdict}">${VD[e.verdict]}</span>` : ''}</div>
      <p>${shows(e)}</p>${bits.length ? `<p class="small mut">${bits.join(' · ')}</p>` : ''}${fl ? `<p>${fl}</p>` : ''}${g}</div>`;
  };
  const cmp = S => S.section === 'por' && rv.screen === 'resume_only'
    ? `Each role's strength (level, reach, scale, time in it) against the <b>best</b> role of the ${S.bench.n_students.toLocaleString('en-IN')} students shortlisted at ${esc(S.bench.label)}.`
    : `How well each entry matches this job, against entries of the ${S.bench.n_students.toLocaleString('en-IN')} students shortlisted at ${esc(S.bench.label)}.`;
  const head = S => S.verdict_tag && S.bench ? `<p class="small mut">${cmp(S)} ${tag(S.verdict_tag)}</p>`
    : (['internship', 'project', 'por'].includes(S.section) && !rv.notes.some(n => n.tag === 'limit')
      ? `<p class="small mut">For this kind of role, how well ${S.title.toLowerCase()} match the JD did not separate shortlisted from other applicants in our data, so no match verdicts here${S.sorted ? '; listed from most to least relevant' : ''}.</p>` : '');
  return `<h2 style="margin-top:28px">Section by section</h2>
  <p class="mut" style="max-width:75ch">Read against this job${rv.job_abilities.length ? `, whose JD weighs <b>${rv.job_abilities.map(esc).join(', ')}</b> most` : ''}. Strong / partial / weak compares each entry with what shortlisted students had; the tags say how strongly past shortlists back each point.</p>
  ${rv.notes.length ? `<div class="rv-notes">${rv.notes.map(n => `<div class="rv-note">${tag(n.tag)}${esc(n.text)}</div>`).join('')}</div>` : ''}
  <div class="cols">${rv.sections.map(S => `<div class="card"><h3>${esc(S.title)}</h3>${head(S)}
    ${S.entries.map(e => entry(S, e)).join('')}
    ${S.tips.length ? `<ul class="rv-tips">${S.tips.map(t => `<li>${tag(t.tag)}${esc(t.text)}</li>`).join('')}</ul>` : ''}
    <a href="#build-${SECL[S.section]}" class="small">How to write this section →</a></div>`).join('')}</div>`;
}
function bindResult() {
  const b = $('#retier');
  if (b) b.onclick = () => { S.tiers = [...document.querySelectorAll('[data-org]')].map(s => `${s.dataset.org}=${s.value}`); analyse(); };
}

// ------------------------------------------------------------------ builder
const B = [
  { id: 'start', t: 'Pick your target', body: () => `
    <h2>Start with the job, not the template</h2>
    <p>Each kind of role is screened differently. In ${meta ? meta.n_resumes.toLocaleString('en-IN') : '21,000+'} past IIT Roorkee applications, software and quant screens ran on CGPA, contests and awards, while consulting, data and product screens rewarded work that matches the JD and strong positions of responsibility. Choose the role you will apply for; every step below adapts to it.</p>
    <div class="roles" id="broles">${ROLES.map(r => `<button class="role" type="button" data-fam="${esc(r.fam)}" aria-pressed="${S.fam === r.fam}"><b>${esc(r.name)}</b></button>`).join('')}</div>` },
  { id: 'education', t: 'Education & CGPA', body: g => `
    <h2>CGPA: the one number every screen reads</h2>
    <p>The portal fills in your education rows. You cannot reword them, but you can still move CGPA if graded semesters are left. ${g === 'tech'
      ? 'In software, quant and core screens a CGPA point moves your score about <mark>twice as much</mark> as in business screens, and it is the strongest single factor.'
      : 'In business screens CGPA is one of the two biggest factors (with POR strength where the resume alone shortlists), and JD-matching work counts too.'}</p>
    <div class="card"><h3>What can your CGPA still become?</h3>
      <div class="chips" style="align-items:center">CGPA now <input type="number" id="cg0" step="0.01" min="0" max="10" value="7.5" style="width:96px">
      semesters done <input type="number" id="cgd" min="1" max="10" value="5" style="width:80px">
      semesters left <input type="number" id="cgl" min="1" max="6" value="1" style="width:80px">
      SGPA you will aim for <input type="number" id="cgs" step="0.1" min="0" max="10" value="8.5" style="width:90px"></div>
      <p id="cgout" style="font-size:18px"></p></div>
    <p class="small mut">Class X / XII, department and programme also show up in screens, but there is nothing to do about them — skip worrying.</p>` },
  { id: 'bullets', t: 'Write a strong bullet', body: () => `
    <h2>One bullet = what you did, how, and what changed</h2>
    <p>Bullets with numbers are one of the few things you can fix tonight. The advice engine targets at least 8 in 10 bullets carrying a number: users, rows of data, %, time saved, money, team size, rank.</p>
    <div class="formula"><span>Action verb</span><em>+</em><span>what you built or did</span><em>+</em><span>tool or method</span><em>+</em><span>result with a number</span></div>
    ${ex('Worked on a dashboard for the sales team.', 'Built a Power BI dashboard tracking 12 sales KPIs for a 40-person team; cut weekly reporting from 6 hours to 1.')}
    ${ex('Was part of the organising team of the fest.', 'Led a 15-member sponsorship team for Thomso; closed 9 sponsors worth ₹6L, up 40% on last year.')}
    ${tryIt()}` },
  { id: 'internships', t: 'Internships', body: g => `
    <h2>Internships: quality beats count</h2>
    <p>For shortlisted students, the <mark>best internship tier</mark> was higher than for those not shortlisted in 62 of 72 companies; the number of internships was higher in only 33 of 72. One good internship beats three certificate programmes.</p>
    <ul class="tight"><li><b>Tier 1</b> top-brand tech, finance, quant, FMCG, unicorns · <b>Tier 2</b> large firms, Big 4, banks, PSUs, funded start-ups, and <mark>IIT professor projects</mark> · <b>Tier 3</b> small start-ups · <b>Tier 4</b> pay-to-intern certificate programmes (skip these).</li>
    <li>Write the entry as <b>Role | Organisation</b> with dates, then 2–4 bullets.</li>
    ${g === 'business' ? '<li>Business roles: describe your internship with the abilities the JD asks for — the advice screen quotes the JD’s own words for you. Only claim what you did.</li>' : '<li>Tech roles: a better-known internship company helps a little; JD keywords did not move tech screens.</li>'}</ul>
    ${ex('Intern at XYZ. Did data analysis and made reports.', 'Analysed 2.3L loan applications in SQL and Python to find drop-off points; the fix I proposed lifted approvals 4% in the pilot.')}
    ${tryIt()}` },
  { id: 'projects', t: 'Projects', body: (g, fam) => `
    <h2>Projects: ${g === 'tech' ? (fam === 'Core/Hardware' ? 'hands-on core work counts' : 'a few strong ones are enough') : 'pick the two that match the job'}</h2>
    <p>${fam === 'Core/Hardware' ? 'Core screens rewarded real engineering work — CAD, FEA, circuits, embedded systems, process simulation — with a measured result. Generic coding projects add little.'
      : g === 'tech' ? 'Across software and quant screens, more project detail showed no gain (slightly negative). Keep 2–3 solid projects and spend the time on contests, awards and CGPA.'
      : 'For consulting, data and product roles your two best projects should show the abilities the JD asks for (business, data, product sense) and a result: users, decisions, money, accuracy.'}</p>
    ${ex('Made a movie recommendation system using ML.', 'Built a hybrid recommender (matrix factorisation + content features) on 1M MovieLens ratings; raised hit-rate@10 from 0.21 to 0.29.')}
    ${tryIt()}` },
  { id: 'pors', t: 'Positions of responsibility', body: g => `
    <h2>PORs: show the scale</h2>
    <p>Where a company shortlists on the resume alone, the strength of your top two PORs counted <mark>as much as CGPA</mark>: together the two biggest factors in business screens. In resume + test screens and in tech roles, PORs barely moved the result.</p>
    <ul class="tight"><li>Level matters: member → coordinator / mentor → head / manager / joint secretary → secretary / president / captain.</li>
    <li>Scope matters: institute body over club over bhawan / department.</li>
    <li>Give the numbers: team size, people reached, money raised, events run.</li></ul>
    ${ex('Core member of the Entrepreneurship Cell.', 'Joint Secretary, E-Cell IITR: led a 25-member team running 6 events for 2,000+ students; raised ₹4L in sponsorship.')}
    ${tryIt()}` },
  { id: 'awards', t: 'Awards & contests', body: g => `
    <h2>Awards and competitive programming</h2>
    <p>${g === 'tech' ? 'Tech screens reward awards and a visible contest rating. Put your Codeforces / CodeChef rating with the handle, and name the rank and the field size.' : 'A case-competition or hackathon placing adds an award line; awards counted in both models.'}</p>
    ${ex('Participated in many hackathons.', 'Ranked 3rd of 1,200 teams in a national hackathon; Codeforces max rating 1,742 (Expert).')}
    ${tryIt()}` },
  { id: 'final', t: 'Final check', body: () => `
    <h2>Before you verify on the portal</h2>
    ${['Every internship, project and POR bullet has a number.', 'Each entry reads “Role | Organisation” with dates.', 'No certificate / pay-to-intern programme listed as an internship.',
       'Your two best projects match the roles you are applying to.', 'POR lines show team size, reach or money.', 'Contest ratings show the handle and rating.',
       'Nothing claimed that you cannot explain in an interview.'].map((c, i) => `<label class="check"><input type="checkbox" data-c="${i}"><span>${c}</span></label>`).join('')}
    <div class="nav"><span></span><a class="btn" href="#analyse" style="text-decoration:none">Now analyse my resume →</a></div>` },
];
const ex = (w, s) => `<div class="ex"><div class="w"><b>Weak</b>${esc(w)}</div><div class="s"><b>Stronger (example)</b>${esc(s)}</div></div>`;
const tryIt = () => `<div class="card try"><h3>Try one of your bullets</h3><textarea id="bt" style="min-height:90px" placeholder="Paste a bullet from your resume…"></textarea><div class="fb" id="bfb"></div></div>`;
let bstep = 'start';
function renderBuilder() {
  const done = store.get('bdone', {});
  $('#toc').innerHTML = B.map((s, i) => `<li><button type="button" data-b="${s.id}" ${s.id === bstep ? 'aria-current="step"' : ''}><span class="tick ${done[s.id] ? 'y' : ''}">${done[s.id] ? '✓' : i + 1}</span>${s.t}</button></li>`).join('');
  $('#toc').querySelectorAll('button').forEach(b => b.onclick = () => { location.hash = '#build-' + b.dataset.b; });
  const s = B.find(x => x.id === bstep), g = S.fam ? roleOf(S.fam).group : 'business';
  const i = B.indexOf(s);
  $('#bstep').innerHTML = s.body(g, S.fam) + `<div class="nav">${i > 0 ? `<a class="btn ghost" href="#build-${B[i - 1].id}" style="text-decoration:none">Back</a>` : '<span></span>'}
    ${i < B.length - 1 ? `<a class="btn" href="#build-${B[i + 1].id}" style="text-decoration:none" id="bnext">Next: ${B[i + 1].t}</a>` : ''}</div>`;
  const nx = $('#bnext'); if (nx) nx.addEventListener('click', () => { const d = store.get('bdone', {}); d[bstep] = 1; store.set('bdone', d); });
  document.querySelectorAll('#broles .role').forEach(b => b.onclick = () => { S.fam = b.dataset.fam; store.set('fam', S.fam); renderBuilder(); renderRoles(); });
  const cg = ['#cg0', '#cgd', '#cgl', '#cgs'].map(q => $(q));
  if (cg[0]) {
    const upd = () => { const [c, d, l, s] = cg.map(x => +x.value); const n = (c * d + s * l) / (d + l);
      $('#cgout').innerHTML = isFinite(n) ? `New CGPA ≈ <mark>${n.toFixed(2)}</mark> (${n >= c ? '+' : ''}${(n - c).toFixed(2)})` : ''; };
    cg.forEach(x => x.oninput = upd); upd();
  }
  const bt = $('#bt');
  if (bt) { let t; bt.oninput = () => { clearTimeout(t); t = setTimeout(() => checkBullet(bt.value), 350); }; }
  const cks = store.get('checks', {});
  document.querySelectorAll('[data-c]').forEach(c => { c.checked = !!cks[c.dataset.c]; c.onchange = () => { cks[c.dataset.c] = c.checked; store.set('checks', cks); }; });
}
function showBStep(id) { if (B.some(s => s.id === id)) { bstep = id; if (meta) renderBuilder(); window.scrollTo({ top: 0 }); } }
async function checkBullet(text) {
  const fb = $('#bfb'); if (!text.trim()) { fb.innerHTML = ''; return; }
  const basic = { number: /\d/.test(text), words: text.trim().split(/\s+/).length };
  const line = (ok, msg) => `<div class="check"><span class="${ok ? 'ok' : 'no'}">${ok ? '✓' : '✗'}</span><span>${msg}</span></div>`;
  let html = line(basic.number, basic.number ? 'Has a number.' : 'No number yet — add scale or result (users, %, ₹, time, team size, rank).')
    + line(basic.words >= 12 && basic.words <= 35, `${basic.words} words — aim for 12–35.`);
  fb.innerHTML = html + (engineReady ? '' : '<div class="small mut">More checks once the checker has loaded…</div>');
  if (!engineReady || engineError) return;
  try {
    const r = JSON.parse(await call('bullet', { text, family: S.fam || 'Consulting/Strategy/Business' }));
    html += line(r.verb, r.verb ? 'Starts with a strong action verb.' : 'Start with an action verb: Built, Led, Analysed, Cut, Launched…');
    const hit = Object.entries(r.hits).map(([a, w]) => `${esc(a)} (${w.map(esc).join(', ')})`).join('; ');
    html += line(r.top_hit.length > 0, r.top_hit.length ? `Shows ${r.top_hit.map(esc).join(', ')} — among the top abilities for ${esc(roleOf(S.fam || 'Consulting/Strategy/Business').name)} JDs.`
      : `Top abilities in ${esc(roleOf(S.fam || 'Consulting/Strategy/Business').name)} JDs: ${r.top_abilities.map(esc).join(', ')}. This bullet shows none of them in words.`);
    if (hit) html += `<div class="small mut">Words the model reads as evidence: ${hit}</div>`;
    if ($('#bt') && $('#bt').value === text) fb.innerHTML = html;
  } catch {}
}

// test hooks (used by the page check; harmless for students): load layout text without a PDF, or analyse a converted text
window.__rc = {
  loadRaw(raw) { const h = headerInfo(raw); if (!h) throw new Error('no portal header'); S.raw = raw; S.head = h; $('#next1').disabled = false; return h; },
  analyseText: async (text, opts) => JSON.parse(await call('analyse', { text, opts })),
  ready: () => engineReady, error: () => engineError,
};

route(); go(1);
