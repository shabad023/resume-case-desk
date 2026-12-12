import { pdfToLayoutText } from './layout.js';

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
  { fam: 'Product', name: 'Product (APM)', group: 'business', short: 'Product, business and data work with real numbers. Some start-ups also apply an unstated CGPA bar.' },
  { fam: 'Data/Analytics/AI', name: 'Data / analytics / AI', group: 'business', short: 'A good internship that fits the JD, JD-matching work and CGPA.' },
  { fam: 'Core/Hardware', name: 'Core engineering', group: 'tech', short: 'CGPA and XII, plus hands-on core work: CAD, FEA, circuits, embedded, process.' },
  { fam: 'Finance/Risk', name: 'Finance / risk', group: 'business', short: 'Few companies in the data (3), so treat results as rough.' },
];
const roleOf = fam => ROLES.find(r => r.fam === fam);
// APM screens with resume shortlists are listed under Product; the product analyst screens below are listed too
// (scored as themselves).
const PRODUCT_LIKE = [102, 252];

// ------------------------------------------------------------------ Python engine (Web Worker)
const worker = new Worker(new URL('./py-worker.js', import.meta.url), { type: 'module' });
let engineReady = false, engineError = null, reqId = 0;
const pending = new Map();
worker.onmessage = ({ data }) => {
  if (data.type === 'progress') {
    engineReady = data.pct >= 100;
    $('#engine').innerHTML = engineReady ? 'Checker ready · <b>runs in your browser</b>' : `${esc(data.stage)}… ${data.pct}%`;
    document.dispatchEvent(new CustomEvent('engine'));
  } else if (data.type === 'fatal') {
    engineError = data.error;
    $('#engine').textContent = 'Could not start the checker: ' + data.error;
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
            months: null, sems: null, done: null, kind: 'fulltime', tiers: [], last: null };
let meta = null, bench = null;
fetch(new URL('../data/benchmarks.json', import.meta.url)).then(r => r.json()).then(b => { bench = b; }).catch(() => {});
fetch(new URL('../data/ui_meta.json', import.meta.url)).then(r => r.json()).then(m => {
  meta = m; $('#nres').textContent = m.n_resumes.toLocaleString('en-IN'); renderRoles(); renderBuilder();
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
    const lib = await getPdfjs();
    const raw = await pdfToLayoutText(lib, new Uint8Array(await f.arrayBuffer()));
    const h = headerInfo(raw);
    if (!h) throw new Error('This does not look like a channeli placement-portal resume (no portal header or section headings found). Download the PDF from the portal, or use the builder.');
    S.raw = raw; S.head = h; S.done = h.done;
    got.innerHTML = `<div class="got"><span class="dot"></span><span><b>${esc(h.program || 'Programme not found')}</b> · ${esc(h.year)}${h.cgpa ? ` · CGPA ${esc(h.cgpa)}` : ''}</span></div>`;
    $('#next1').disabled = false;
  } catch (e) {
    S.raw = null; $('#next1').disabled = true;
    got.innerHTML = `<div class="got err"><span class="dot"></span><span>${esc(e.message)}</span></div>`;
  }
}
$('#next1').onclick = () => { S.jd = $('#jd').value; go(2); };

$('#jdfile-btn').onclick = () => $('#jdfile').click();
$('#jdfile').onchange = async () => {
  const f = $('#jdfile').files[0]; if (!f) return;
  if (/\.pdf$/i.test(f.name)) {
    const lib = await getPdfjs();
    const doc = await lib.getDocument({ data: new Uint8Array(await f.arrayBuffer()), isEvalSupported: false }).promise;
    let t = '';
    for (let p = 1; p <= doc.numPages; p++) {
      const tc = await (await doc.getPage(p)).getTextContent();
      t += tc.items.map(i => i.str + (i.hasEOL ? '\n' : ' ')).join('') + '\n';
    }
    $('#jd').value = t.replace(/[ \t]+\n/g, '\n').trim();
  } else $('#jd').value = await f.text();
};

// ------------------------------------------------------------------ step 2: role + company
function renderRoles() {
  $('#roles').innerHTML = ROLES.map(r => `<button class="role" type="button" data-fam="${esc(r.fam)}" aria-pressed="${S.fam === r.fam}">
    <b>${esc(r.name)}</b><span>${esc(r.short)}</span></button>`).join('');
  document.querySelectorAll('.role').forEach(b => b.onclick = () => { S.fam = b.dataset.fam; store.set('fam', S.fam); renderRoles(); renderCompanies(); });
  if (S.fam) renderCompanies();
}
function renderCompanies() {
  $('#company-box').hidden = false;
  const list = meta.companies.filter(c => c.role_family === S.fam || (S.fam === 'Product' && PRODUCT_LIKE.includes(c.company_no))).sort((a, b) => a.company_role.localeCompare(b.company_role));
  $('#company').innerHTML = `<option value="">Choose…</option>` + list.map(c => `<option value="${c.company_no}">${esc(c.company_role)}</option>`).join('')
    + `<option value="new">A company not in this list</option>`;
  if (!list.length) $('#company').value = 'new';
  $('#company').onchange = onCompany; onCompany();
}
const SEL = [['resume_only', 'Resume only'], ['resume+test', 'Resume, then an online test'], ['unsure', 'Not sure']];
function onCompany() {
  const v = $('#company').value;
  S.company = v && v !== 'new' ? +v : null;
  const c = meta.companies.find(x => x.company_no === S.company);
  $('#newco').hidden = v !== 'new';
  $('#company-help').innerHTML = c
    ? `${c.n.toLocaleString('en-IN')} past applicants · ${c.selection_process === 'resume_only' ? 'shortlisted on the resume alone' : 'resume screen, then a test'} · ${Math.round(100 * c.shortlist_rate)}% moved past the resume stage.`
      + (S.fam === 'Product' && PRODUCT_LIKE.includes(c.company_no) ? ' A product analyst screen: the closest product role with real shortlist data.' : '')
    : v === 'new' ? `You will be compared with all past ${S.fam === 'Product' ? 'business-role' : esc(roleOf(S.fam).name)} applicants${S.jd.trim() ? ', using your JD' : ' (paste the JD in step 1 for sharper advice)'}.` : '';
  if (v === 'new') {
    $('#sel').innerHTML = SEL.map(([k, l]) => `<button class="chip" type="button" data-k="${k}" aria-pressed="${S.selection === k}">${l}</button>`).join('');
    $('#sel').querySelectorAll('.chip').forEach(b => b.onclick = () => { S.selection = b.dataset.k; onCompany(); });
  }
  $('#next2').disabled = !(S.company || (v === 'new' && S.selection));
}
$('#next2').onclick = () => { renderTime(); go(3); };

// ------------------------------------------------------------------ step 3: time
const MONTHS = [['locked', 'Already verified'], [0, 'Applying now / under a month'], [1, '1 month'], [2, '2 months'], [3, '3–5 months'], [6, '6+ months']];
function chips(el, opts, cur, set) {
  el.innerHTML = opts.map(([k, l]) => `<button class="chip" type="button" data-k="${k}" aria-pressed="${String(cur) === String(k)}">${l}</button>`).join('');
  el.querySelectorAll('.chip').forEach(b => b.onclick = () => { set(b.dataset.k); renderTime(); });
}
function renderTime() {
  chips($('#months'), MONTHS, S.months, k => S.months = k);
  chips($('#sems'), [[0, 'None'], [1, '1'], [2, '2'], [3, '3'], [4, '4+']], S.sems, k => S.sems = +k);
  chips($('#kind'), [['fulltime', 'Full-time (final year)'], ['internship', 'Internship']], S.kind, k => S.kind = k);
  const d = $('#done'); if (d.value === '' && S.done != null) d.value = S.done;
  $('#done-help').textContent = S.head ? ` Your portal header says “${S.head.year}”. Change it if that is out of date.` : '';
  $('#run').disabled = S.months == null || S.sems == null;
}

// ------------------------------------------------------------------ run
$('#run').onclick = () => analyse();
async function analyse() {
  go(4);
  const res = $('#result');
  const wait = () => res.innerHTML = `<div class="card"><span class="spinner"></span>${engineReady ? 'Comparing your resume with past applicants…' : esc($('#engine').textContent) + ' (first visit takes a little longer)'}</div>`;
  wait(); document.addEventListener('engine', wait);
  const opts = {
    family: S.fam, company_no: S.company, selection: S.selection === 'unsure' ? 'resume+test' : S.selection,
    jd: S.jd, months_left: S.months === 'locked' ? 0 : +S.months, locked: S.months === 'locked',
    semesters_left: S.sems, semesters_done: $('#done').value === '' ? null : +$('#done').value, tiers: S.tiers,
  };
  try {
    const text = await call('convert', { raw: S.raw });
    const r = JSON.parse(await call('analyse', { text, opts }));
    S.last = r; renderResult(r, opts);
  } catch (e) {
    res.innerHTML = `<div class="warn"><b>Something went wrong.</b> ${esc(e.message)}</div><button class="btn ghost" data-go="3">Back</button>`;
    res.querySelector('[data-go]').onclick = () => go(3);
  } finally { document.removeEventListener('engine', wait); }
}

// ------------------------------------------------------------------ result
const STEP_FOR = { numbers: 'bullets', jd_internship: 'internships', jd_projects: 'projects', por_numbers: 'pors', project: 'projects',
  award: 'awards', internship: 'internships', cp: 'awards', cgpa: 'education', core_project: 'projects' };
const WHEN_ORDER = w => /now/.test(w) ? 0 : /semester/.test(w) ? 5 : parseFloat(w) || 9;
const pct = x => `${Math.round(x)}%`;
const orgOf = h => ((h.split('|')[1] || h).split(/\s{2,}/)[0] || '').trim();

function renderResult(r, opts) {
  const sc = r.score, ad = r.advice, fam = roleOf(opts.family);
  const warns = [];
  if (S.kind === 'internship') warns.push('<b>Internship drive.</b> All past screens in this data are final-year full-time hiring, where most applicants already have an internship. Your rank is likely pessimistic, and “do an internship” advice is overstated for you.');
  if (!opts.company_no) warns.push(`<b>Company not in the data.</b> You are compared with every past ${opts.family === 'Product' ? 'business-role (consulting, data, product, finance)' : esc(fam.name)} applicant${opts.jd.trim() ? ', and your JD sets which abilities count' : ''}. ${opts.selection === 'resume_only' ? '' : 'Assumed: resume screen, then a test.'}`);
  if (!opts.company_no && opts.selection === 'resume_only') warns.push('<b>Resume-only screen at a new company.</b> POR strength gets a large weight in resume-only screens, but most past applicants in this comparison pool sat resume + test screens, so a strong POR section can push your rank much higher than it really is. Read the rank as optimistic.');
  if (opts.family === 'Product' && !opts.company_no) warns.push('<b>Read this rank as a rough guide.</b> Only two APM screens in our data shortlisted on the resume alone (46 shortlisted students in all). Your resume is scored with the business model, weighted by what product JDs ask for. For a company-specific rank, pick a company from the list.');
  if (opts.company_no === 56) warns.push(`<b>Hidden CGPA bar.</b> In past data this company shortlisted nobody below CGPA 8.0, higher than the cut-off in its notice. The model does not know this bar${(+sc.parsed.cgpa) < 8 ? ' – <b>your CGPA is below it</b>, so read your rank as far too high' : ''}. This company's own JD was not available, so wording advice uses a similar APM JD.`);
  if (opts.company_no === 242) warns.push('<b>Very selective.</b> Only about 3% of applicants were shortlisted, so this rank is rough. CGPA did not matter here; product work, internships, awards and numbers in bullets did.');
  if (opts.family === 'Product' && PRODUCT_LIKE.includes(opts.company_no)) warns.push('<b>Product analyst screen.</b> This is a real past screen with real shortlist data. APM screens may weigh case studies and product sense more than any resume can show.');
  if (opts.family === 'Finance/Risk' || [48, 153].includes(opts.company_no)) warns.push('<b>Rough estimate.</b> Finance has only 3 companies in the data, and two of them may have picked test-takers by programme rather than resume.');

  if (r.geo_core) {
    $('#result').innerHTML = `${warns.map(w => `<div class="warn">${w}</div>`).join('')}
      <div class="hero"><div class="a"><h2>Peer comparison instead of a score</h2><p>The core-engineering model reads CAD, FEA and circuits. It gives geology and geophysics work no credit yet, so a rank here would mislead you.</p></div>
      <div class="b"><h3>What interviewed geoscience students looked like</h3><ul class="tight">
      <li>One geoscience role in the data interviewed 16 students: CGPA 6.54–8.37 (median 7.82).</li>
      <li>10 of the 16 mention machine-learning work.</li><li>Half of them put a number in at least 36% of their bullets.</li></ul>
      <p class="small mut">Your resume: CGPA ${esc(sc.parsed.cgpa)}, ${esc(sc.parsed.n_internships)} internships, ${esc(sc.parsed.n_projects)} projects.</p></div></div>
      ${planHTML(ad, true)}`;
    bindResult(); return;
  }

  const after = ad.all_rewording_together;
  $('#result').innerHTML = `${warns.map(w => `<div class="warn">${w}</div>`).join('')}
  <div class="hero">
    <div class="a">
      <div class="kick">Your rank · ${esc(sc.job)}</div>
      <div class="big">${pct(sc.percentile_in_pool)}</div>
      <p style="margin:.3em 0 0">of ${sc.pool_size.toLocaleString('en-IN')} past applicants ranked below your resume.</p>
      <div class="bar light"><i class="hi" style="width:${sc.percentile_in_pool}%"></i></div>
    </div>
    <div class="b">
      <h3>Estimated chance to clear the resume screen</h3>
      ${(() => { const top = 1.25 * Math.max(ad.chance_now, ad.pool_rate, after ? after.chance_after : 0, 1);
        return lane('You, now', ad.chance_now, false, top) + lane('Average applicant', ad.pool_rate, false, top)
          + (after ? lane('After all rewording', after.chance_after, true, top) : ''); })()}
      <p class="small mut">Chance = the pool's shortlist rate × how past applicants at your rank did. Ranks move faster than chances because past applicants' scores sit close together.</p>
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
    <p>Numbers are ranks in the same pool of ${b.pool.toLocaleString('en-IN')} past applicants: the middle rank of each group, with the shaded bar showing where the middle half of that group sat.
    ${gap == null ? '' : gap >= 0 ? `You're ${gap} points above the typical shortlisted student.` : `You're ${-gap} points below the typical shortlisted student, and that's the gap to close first.`}
    ${has(o) ? '' : ` Fewer than ${bench.min_n} students got an offer here, so their rank isn't shown.`}</p>
    <p class="small">Offered students don't rank higher than shortlisted ones in most companies: past the resume screen, tests and interviews decide. These ranks come from the same data the model learned from, so they flatter the shortlisted and offered groups slightly.</p></div>`;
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
function drivers(list, good) {
  if (!list.length) return '<p class="mut small">Nothing stands out.</p>';
  const m = Math.max(...list.map(x => Math.abs(x[1])));
  return list.map(([k, v]) => `<div class="lane" style="grid-template-columns:minmax(0,1fr) 90px"><span>${esc(k)}</span><div class="bar"><i style="width:${100 * Math.abs(v) / m}%;background:var(${good ? '--good' : '--bad'})"></i></div></div>`).join('');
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
function reviewHTML(rv) {
  const SECN = { internship: 'Internships', project: 'Projects', por: 'Positions of responsibility', award: 'Awards', publication: 'Publications' };
  const by = {}; rv.forEach(e => (by[e.section] = by[e.section] || []).push(e));
  return `<h2 style="margin-top:28px">Section by section</h2><div class="cols">${Object.keys(SECN).filter(s => by[s]).map(s => `<div class="card"><h3>${SECN[s]}</h3>
    ${by[s].map(e => `<div class="check"><span class="${e.has_number ? 'ok' : 'no'}" aria-label="${e.has_number ? 'has a number' : 'no number'}">${e.has_number ? '✓' : '✗'}</span><span>${esc(e.header || '(bullet)')}<br><span class="small mut">${e.n_bullets} bullet${e.n_bullets === 1 ? '' : 's'}${e.kind === 'research_project' ? ' · counted as research internship' : ''}${e.is_lead ? ' · lead role' : ''}${e.has_number ? '' : ' · no number anywhere'}</span></span></div>`).join('')}
    <a href="#build-${{ internship: 'internships', project: 'projects', por: 'pors', award: 'awards', publication: 'projects' }[s]}" class="small">How to write this section →</a></div>`).join('')}</div>`;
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
    <div class="roles" id="broles">${ROLES.map(r => `<button class="role" type="button" data-fam="${esc(r.fam)}" aria-pressed="${S.fam === r.fam}"><b>${esc(r.name)}</b><span>${esc(r.short)}</span></button>`).join('')}</div>` },
  { id: 'education', t: 'Education & CGPA', body: g => `
    <h2>CGPA: the one number every screen reads</h2>
    <p>The portal fills in your education rows. You cannot reword them, but you can still move CGPA if graded semesters are left. ${g === 'tech'
      ? 'In software, quant and core screens a CGPA point moves your score about <mark>twice as much</mark> as in business screens, and it is the strongest single factor.'
      : 'In business screens CGPA counts, but strong PORs and JD-matching work count about as much — CGPA above the cutoff is the goal.'}</p>
    <div class="card"><h3>What can your CGPA still become?</h3>
      <div class="chips" style="align-items:center">CGPA now <input type="number" id="cg0" step="0.01" min="0" max="10" value="7.5" style="width:96px">
      semesters done <input type="number" id="cgd" min="1" max="10" value="5" style="width:80px">
      semesters left <input type="number" id="cgl" min="1" max="6" value="1" style="width:80px">
      SGPA you will aim for <input type="number" id="cgs" step="0.1" min="0" max="10" value="8.5" style="width:90px"></div>
      <p id="cgout" style="font-size:18px"></p></div>
    <p class="small mut">Class X / XII, department, programme and JEE rank also show up in screens, but there is nothing to do about them — skip worrying.</p>` },
  { id: 'bullets', t: 'Write a strong bullet', body: () => `
    <h2>One bullet = what you did, how, and what changed</h2>
    <p>Bullets with numbers are one of the few things you can fix tonight. The advice engine targets at least 8 in 10 bullets carrying a number: users, rows of data, %, time saved, money, team size, rank.</p>
    <div class="formula"><span>Action verb</span><em>+</em><span>what you built or did</span><em>+</em><span>tool or method</span><em>+</em><span>result with a number</span></div>
    ${ex('Worked on a dashboard for the sales team.', 'Built a Power BI dashboard tracking 12 sales KPIs for a 40-person team; cut weekly reporting from 6 hours to 1.')}
    ${ex('Was part of the organising team of the fest.', 'Led a 15-member sponsorship team for Thomso; closed 9 sponsors worth ₹6L, up 40% on last year.')}
    ${tryIt()}` },
  { id: 'internships', t: 'Internships', body: g => `
    <h2>Internships: quality beats count</h2>
    <p>For shortlisted students, the <mark>best internship tier</mark> was higher than for those not shortlisted in 50 of 60 companies; the number of internships mattered in only 24 of 60. One good internship beats three certificate programmes.</p>
    <ul class="tight"><li><b>Tier 1</b> top-brand tech, finance, quant, FMCG, unicorns · <b>Tier 2</b> large firms, Big 4, banks, PSUs, funded start-ups, and <mark>IIT professor projects</mark> · <b>Tier 3</b> small start-ups · <b>Tier 4</b> pay-to-intern certificate programmes (skip these).</li>
    <li>Write the entry as <b>Role | Organisation</b> with dates, then 2–4 bullets.</li>
    ${g === 'business' ? '<li>Business roles: describe your internship with the abilities the JD asks for — the advice screen quotes the JD’s own words for you. Only claim what you did.</li>' : '<li>Tech roles: the company tier and what you built matter; JD keywords did not move tech screens.</li>'}</ul>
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
    <p>Where a company shortlists on the resume alone, the strength of your top two PORs was the <mark>biggest single factor</mark> in business screens. In resume + test screens and in tech roles, PORs barely moved the result.</p>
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
  loadRaw(raw) { const h = headerInfo(raw); if (!h) throw new Error('no portal header'); S.raw = raw; S.head = h; S.done = h.done; $('#next1').disabled = false; return h; },
  analyseText: async (text, opts) => JSON.parse(await call('analyse', { text, opts })),
  ready: () => engineReady, error: () => engineError,
};

route(); go(1);
