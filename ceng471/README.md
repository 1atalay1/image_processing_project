# CENG471 term project: what to submit

CENG471 Introduction to Image Processing, 2026–2027 Fall. Project: domain shift in skin-lesion classification, from
dermoscopy (ISIC 2019) to smartphone photos (PAD-UFES-20), with an Android prototype. The source code is the rest of this
repository; this folder holds what the course guidelines ask for on top of it.

| Item | What it is |
|---|---|
| [report/CENG471_Report.pdf](report/CENG471_Report.pdf) | Technical report, 24 pages |
| [presentation/CENG471_Presentation.pptx](presentation/CENG471_Presentation.pptx) | 18 slides with speaker notes, planned for about 12.5 minutes |
| [presentation/DEMO.md](presentation/DEMO.md) | Live demonstration plan, fallbacks and code tour |
| [study_guide/CENG471_Study_Guide.pdf](study_guide/CENG471_Study_Guide.pdf) | Study guide from zero to expert: what was done and why, keywords, who did what, likely questions |
| [demo/](demo/) | Two photos for the live demonstration |
| [figures/](figures/) | Figures made for the report and the slides |
| [team.json](team.json) | Group number, names, student numbers, repository and version |
| [tools/](tools/) | Scripts that build the documents from the result files |

## Open items before submitting

- [ ] Fill in `team.json` (group number, names, student numbers) and rebuild the documents (below).
- [ ] Decide who is Person 1 and who is Person 2, and check every item in `tools/contributions.py`: it must match what
      each of you really did.
- [ ] Rewrite your learning outcomes in your own words (`LEARNING` in `tools/contributions.py`), then set
      `learning_outcomes_confirmed` to `true` in `team.json`; the highlighted note in report Section 8.3 disappears.
- [ ] Look at the repositories listed as consulted in report Section 2.4, so that you can talk about them.
- [ ] Install `release/skin-lesion-classifier-arm64-v8a.apk` on a real Android phone and rehearse
      `presentation/DEMO.md`. So far the app has only been run on an emulator.
- [ ] Read the study guide. Each member must be able to explain the whole project (guidelines 2 and 11).
- [ ] Commit and push, and create the git tag named in `team.json` (`ceng471-submission`). The lesion gate files
      `gate.onnx`, `gate_info.json` and `gate_parity.json` in `mobile/assets/model/` are excluded by `.gitignore`, like
      the classifier's files before they were added, so add them with `git add -f`.
- [ ] Make sure the instructor can open the repository link printed on the first page of the report.
- [ ] Optional: run `colab_robustness.ipynb` (it needs the trained models on Google Drive), save the downloaded
      `robustness.json` as `result/robustness/robustness.json` and rebuild the report. This adds the accuracy under
      degraded photos on held-out patients; at present the report only measures how often the answer changes.

## Where each guideline is covered

"§" is a section of the report.

| # | Guideline | Covered by |
|---|---|---|
| 1 | Objectives and scope: input, output, stages, context, constraints, success criteria; image processing | §1.2 (Table 1); §3 and §6 for how the theory shows in the program's behaviour |
| 2 | Group of two, contribution statement in seven categories, both technical, duties assigned in advance | §8 (Table 30); speaker named on each slide; `presentation/DEMO.md`; study guide §6 |
| 3 | Problem, relevance, research questions linked to tests, assumptions, limits, own and external work | §1.1–1.5 (Tables 2 and 3) |
| 4 | Analytical literature review, alternatives, examined repositories with licences and reuse | §2 (Tables 4–6); `../THIRD_PARTY_NOTICES.md` |
| 5 | Algorithms: equations, pseudocode, diagrams, parameters, boundaries, complexity, theory to code, alternatives | §3 (Listing 1, Figures 1–6, Tables 7–10) |
| 6 | Datasets: source, licence, counts, labels, distribution, preparation, splits, leakage, sample images | §4 (Tables 11–14, Figures 7 and 8); `../result/report/splits_*.csv` |
| 7 | Working application; versions, hardware, architecture, formats, configuration, installation, external code | §5 (Tables 15–18); `../README.md`, `../USER_GUIDE.md`, `../requirements.txt`, `../mobile/` |
| 8 | Experiments: environment, comparisons, noise, blur, contrast, light, scale, background; stages; metrics; discussion | §6 (Tables 19–29, Figures 11–23), §7; `../result/` |
| 9 | Report of at least 15 pages with the required sections | 24 pages: title block, abstract and keywords, contents, §1–§9, references, appendices (dense layout: 9 pt text, figures that float to where they fit) |
| 10 | Presentation of at least 10 minutes, both speak, required topics, live demonstration, source code | Slides (demonstration on slide 17), speaker notes, `presentation/DEMO.md` |
| 11 | Both members can explain theory, code, data, tools and results | Study guide §1–§7; code tour in `presentation/DEMO.md` |
| 12 | Attribution, no invented results, reused code identified | References, §1.5, §2.4, §5.6; `../THIRD_PARTY_NOTICES.md` |
| 13 | Report PDF, slides, runnable source, instructions, dataset links, references, responsibilities, repository version | This folder and the repository; dataset links in §4.1; tag on the first page of the report |
| 14 | Assessment considerations | Nothing separate to submit |

The 10-minute presentation is followed by 5 minutes of questions. Meeting the page count and the duration is not enough
by itself (guideline 14), and not being able to answer fundamental questions gives a grade of zero to that student
(guideline 11).

## Rebuilding the documents

Run from the project folder. The PDFs need Python with NumPy, pandas, scikit-learn, Pillow and pypdf, and Microsoft Edge
or Chrome. The slides also need Windows with PowerPoint and Excel, and permission to run local PowerShell scripts.

```bash
pip install numpy pandas scikit-learn pillow pypdf
python ceng471/tools/report.py
python ceng471/tools/study_guide.py
python ceng471/tools/slides.py
```

`python ceng471/tools/figures.py` redraws the figures made for the documents: resampling, kernel, augmentation, and the
wider layouts of the degradation and app-stage figures used in the report (`python ceng471/tools/figures.py
degradations stages` draws only those two). It needs PyTorch and Matplotlib; the app-stage figure also needs ONNX
Runtime and the model files in `mobile/assets/model/`. It never touches the figures in `result/`.
The numbers in the documents are read from `result/`; names and student numbers from `team.json`. Close the PDF or the
presentation before rebuilding it.
