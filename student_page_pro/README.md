# Shortlist – the student page

A static page: pdf.js reads the student's channeli portal PDF in the browser, and the project's own Python scorer
(`py/*.txt`, the scripts renamed for static hosting) runs in Pyodide inside a Web Worker. Nothing is uploaded.

## Files
- `index.html` – the page (light / dark, 4 steps: resume → role and company → time left → report), plus the resume guide.
- `js/app.js` – the page logic: flow, report (rank, chance, time-ordered plan, section review, comparison with students
  a company shortlisted / offered), warnings, bullet checker.
- `js/layout.js` – rebuilds `pdftotext -layout`-style lines from pdf.js text positions.
- `js/py-worker.js` – loads Pyodide and the scorer, runs `web_api.py`.
- `py/` – the scorer's Python files as `.txt`.
- `start_page.command` – macOS: double-click to serve the folder on a free port and open the browser.

## data/ is not in this repository
The page needs `data/` (model weights, pool summaries, company list, benchmarks), built from your own placement data:

```
python3 scripts/build_web_data.py <models_dir> student_page_pro
python3 scripts/build_benchmarks.py <models_dir> student_page_pro/data/benchmarks.json
```

## Checks
- `scripts/web_check.py` – the in-browser scorer path gives the same scores and advice as the desktop scorer.
- `scripts/page_e2e_check.py` – real portal PDFs through the real page UI in headless Chrome (Pyodide 314, pdf.js 4.10):
  score and advice identical to the desktop scorer.
