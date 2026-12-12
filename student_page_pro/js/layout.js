// Rebuilds `pdftotext -layout`-style text from a PDF with pdf.js (runs in the browser and in node).
// Only the structure the resume parser relies on is reproduced: section headings indented >= 10 spaces,
// entry headers at column 0, bullets, indented continuation lines, wide gaps as 2+ spaces, a form feed before
// each new page. The header's right-hand logo column is dropped (portal_pdf.left_col would drop it anyway).
const SECTION_NAMES = new Set(['Education', 'Projects', 'Internships', 'Experience', 'Work Experience',
  'Positions of Responsibility & Extra Curriculars', 'Awards / Scholarships / Academic Achievements', 'Skills',
  'Area of Interest', 'References', 'Research Publications']);

export async function pdfToLayoutText(pdfjsLib, data) {
  const doc = await pdfjsLib.getDocument({ data, verbosity: 0, isEvalSupported: false }).promise;
  const pages = [];
  for (let p = 1; p <= doc.numPages; p++) {
    const page = await doc.getPage(p);
    const vp = page.getViewport({ scale: 1 });
    const tc = await page.getTextContent();
    const items = [];
    for (const it of tc.items) {
      if (typeof it.str !== 'string' || it.str.trim() === '') continue;   // spaces / empty markers: geometry only
      const fs = Math.abs(it.transform[3]) || Math.abs(it.transform[0]) || it.height || 9;
      items.push({ s: it.str, x: it.transform[4], y: it.transform[5], w: it.width, fs });
    }
    pages.push({ width: vp.width, items });
  }
  await doc.destroy();
  let left = Infinity;
  for (const pg of pages) for (const it of pg.items) left = Math.min(left, it.x);
  if (!isFinite(left)) throw new Error('No text found in this PDF (is it a scanned image?)');

  let seenSection = false;
  const out = [];
  pages.forEach((pg, pi) => {
    // group into lines by baseline (top to bottom)
    const its = pg.items.slice().sort((a, b) => b.y - a.y || a.x - b.x);
    const lines = [];
    for (const it of its) {
      const tol = 0.4 * Math.min(it.fs, 10);
      let ln = lines.find(l => Math.abs(l.y - it.y) <= tol);
      if (!ln) { ln = { y: it.y, items: [] }; lines.push(ln); }
      ln.items.push(it);
    }
    lines.sort((a, b) => b.y - a.y);
    const pageLines = [];
    for (const ln of lines) {
      let li = ln.items.sort((a, b) => a.x - b.x);
      const isHeading = li.length === 1 && SECTION_NAMES.has(li[0].s.trim()) && li[0].x - left > 60;
      if (isHeading) seenSection = true;
      // before the first section heading: drop the right-hand logo / VERIFIED column
      if (!seenSection) li = li.filter(it => it.x < 0.6 * pg.width);
      if (!li.length) continue;
      const cw0 = 0.5 * li[0].fs;
      let s = ' '.repeat(Math.max(0, Math.round((li[0].x - left) / cw0)));
      s += li[0].s;
      for (let i = 1; i < li.length; i++) {
        const a = li[i - 1], b = li[i];
        const cw = 0.5 * Math.min(a.fs, b.fs);
        const gap = b.x - (a.x + a.w);
        let sep;
        if (gap >= 2.1 * cw) sep = ' '.repeat(Math.max(2, Math.round(gap / cw)));
        else if (gap > 0.12 * Math.min(a.fs, b.fs) && !/\s$/.test(s) && !/^\s/.test(b.s)) sep = ' ';
        else sep = '';
        if (sep.length >= 2) s = s.replace(/\s+$/, '');
        s += sep + b.s;
      }
      pageLines.push(s.replace(/\s+$/, ''));
    }
    if (pi > 0 && pageLines.length) pageLines[0] = '\f' + pageLines[0];
    out.push(...pageLines);
  });
  return out.join('\n') + '\n\f';
}
