# Shortlist: an IIT Roorkee placement resume checker

A resume checker and step-by-step resume guide for IIT Roorkee students. Built by the college's Overall Placement Manager from anonymised placement-portal records (about 21,000 applications to 141 company profiles, at the stages applied → shortlisted for interview → accepted).

A student drops in their channeli portal resume PDF, picks a role and a company, and says how much time is left before the resume is locked. The page then shows:

- **Rank:** how the resume ranks against past applicants to that job.
- **Chance:** an estimated chance of clearing the resume screen.
- **Plan:** a timeline-aware action plan. Each suggestion is a "what-if" re-score, and only changes the student can still make in time are shown.
- **Section review:** a section-by-section check of internships, projects, PORs and awards.
- **Compare:** where students the company actually shortlisted or offered ranked in the same pool.
- **Resume guide:** an 8-step resume-writing guide with a live bullet checker.

Everything runs **in the browser**. The PDF is read and scored inside the tab and is never uploaded.

> **No LLM does the scoring.** The scoring and advice come from two logistic-regression models plus rule-based text features, so every score can be explained. One optional helper script (`scripts/lookup_tiers.py`) can ask Claude Haiku through the Anthropic API to tier internship companies that aren't in the table. The web page never calls it.

## How it works

```
portal resumes + JDs ─► parse + features (Python, regex) ─► 2 logistic-regression models
                                                              │  weights + pool summaries (JSON)
student's PDF ─► pdf.js (layout text) ─► Pyodide runs the same Python ─► rank, chance, what-if plan
```

| Layer | What | Files |
|---|---|---|
| Parsing | Portal PDF → text → sections → entries | `portal_pdf.py`, `parse_entries.py`, `resume_features.py` |
| Features | CGPA and cutoff margin, XII, internship tier (1–4), 10-ability lexicon, JD-fit per role family, POR level/scope/scale, project depth, CP rating, department target encoding | `abilities.py`, `build_org_tiers.py`, `jd_weights.py`, `jd_fit.py`, `por_project_quality.py`, `featurize.py` |
| Models | `StandardScaler` + `LogisticRegression(C=0.5)`. One **business** model (Consulting, Data/AI, Product, Finance) and one **tech** model (SDE, Quant, Core). Train/test split by company. | `final_models.py` |
| Scoring | z-score → logit → percentile in the past applicant pool → chance (pool rate × calibration lift) | `scoring.py`, `score_resume.py` |
| Advice | What-if re-scores, ordered by the time left, each capped at the pool's 90th percentile | `advise.py` |
| Web | Static page. pdf.js 4.10 reads the PDF; Pyodide 314 (Python in WebAssembly) runs the scorer in a Web Worker | `student_page_pro/`, `web_api.py`, `build_web_data.py`, `build_benchmarks.py` |

**Results:** within-company AUC is about 0.68 in company-grouped cross-validation and 0.73 on held-out companies. A separate business model with JD-fit clearly beats a single pooled model (0.59 → 0.65 on held-out business companies).

**Main finding:** JD-keyword matching helps business roles but **not** SDE, Quant or Core. Those screens run on CGPA, contests, awards and internship tier.

**Product (APM) update, Dec 2026:** two resume-only APM screens were added to the business model. Held out, the model ranks their applicants at about 0.70 AUC each. In both, product evidence, JD-fit, internships and numbers in bullets separated the shortlisted students, while tech / competitive-programming evidence did not help. One of the two also applied an unstated CGPA bar, which the page warns about.

## Repository layout

```
scripts/           Python: parsing, features, models, scorer, advice, web build and checks
student_page_pro/  the static website "Shortlist" (index.html, js/, py/ = the scripts renamed .txt for Neocities)
```

## Data is not included

This repository holds **code only**, with no company names: the scripts that clean individual companies' JD texts and the per-company analyses are kept out, so the JD-weight step needs your own JD texts. It does not include student resumes (even anonymised ones), per-student features, the trained applicant pools, or company shortlist statistics. Before the page will run, `student_page_pro/data/` has to be built from your own data with:

```
python3 scripts/build_web_data.py <models_dir> student_page_pro      # needs pandas, pyarrow
python3 scripts/build_benchmarks.py <models_dir> student_page_pro/data/benchmarks.json
python3 scripts/web_check.py <models_dir> student_page_pro/data <resume_txt_dir> 30
```

## Run locally

```
cd student_page_pro
python3 -m http.server 8000      # then open http://localhost:8000
```

On macOS you can also double-click `student_page_pro/start_page.command`.

## Stack

Python 3 (pandas, numpy, scikit-learn, pyarrow), poppler `pdftotext`, pdf.js, Pyodide, plain JavaScript/HTML/CSS (no framework), Playwright for browser tests. The site is designed for static hosting on Neocities.

## Limits

- The data covers final-year full-time screens only, so ranks for internship drives look pessimistic.
- Product (2 APM screens, 46 shortlisted students) and Finance (3 companies) have very few profiles in the data, so treat their results as rough.
- The model shows what was associated with getting shortlisted, not proven causes. Use it as a guide to what to work on, not a verdict.

Built by Shabad (B.Arch, IIT Roorkee).
