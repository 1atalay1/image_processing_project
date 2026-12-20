# CENG471 term project: submitted documents

CENG471 Introduction to Image Processing, 2026–2027 Fall, Group 15: Osman Gazi Atalay (23118080703) and Mustafa Emir
Ceran (24118080702). Project: domain shift in skin-lesion classification, from dermoscopy (ISIC 2019) to smartphone
photos (PAD-UFES-20), with an Android prototype. The source code is the rest of this repository; this folder holds the
documents the course guidelines ask for on top of it. The submitted version is the git tag `ceng471-submission`.

| Item | What it is |
|---|---|
| [report/CENG471_Report.pdf](report/CENG471_Report.pdf) | Technical report, 40 pages |
| [presentation/CENG471_Presentation.pptx](presentation/CENG471_Presentation.pptx) | 16 slides with speaker notes: 15 presented in about 10 minutes, then a references slide kept for the questions |
| [presentation/CENG471_Presentation.pdf](presentation/CENG471_Presentation.pdf) | The same slides as PDF |
| [presentation/DEMO.md](presentation/DEMO.md) | Live demonstration plan (about 2.5 minutes, after slide 15), fallbacks and code tour |
| [demo/](demo/) | Two photos for the live demonstration |
| [figures/](figures/) | Figures made for the report (resampling, kernel, augmentation, demo stages, app screenshots) |
| [team.json](team.json) | Group number, names, student numbers, repository and version |
| [tools/](tools/) | Scripts that build the report from the result files |

## Where each guideline is covered

"§" is a section of the report.

| # | Guideline | Covered by |
|---|---|---|
| 1 | Objectives and scope: input, output, stages, context, constraints, success criteria; image processing | §1.2 (Table 1); §3 and §6 for how the theory shows in the program's behaviour |
| 2 | Group of two, contribution statement in seven categories, both technical, duties assigned in advance | §8 (Table 31); slide 3; the speaker of each slide is named in its notes; `presentation/DEMO.md` |
| 3 | Problem, relevance, research questions linked to tests, assumptions, limits, own and external work | §1.1–1.5 (Tables 2 and 3) |
| 4 | Analytical literature review, alternatives, examined repositories with licences and reuse | §2 (Tables 4–6); slide 4; `../THIRD_PARTY_NOTICES.md` |
| 5 | Algorithms: equations, pseudocode, diagrams, parameters, boundaries, complexity, theory to code, alternatives | §3 (Listing 1, Figures 1–6, Tables 7–10) |
| 6 | Datasets: source, licence, counts, labels, distribution, preparation, splits, leakage, sample images | §4 (Tables 11–14, Figures 7 and 8); `../result/report/splits_*.csv` |
| 7 | Working application; versions, hardware, architecture, formats, configuration, installation, external code | §5 (Tables 15–19, Figures 9 and 10; §5.5 installation and a worked example, §5.6 external code); `../README.md`, `../USER_GUIDE.md`, `../requirements.txt`, `../mobile/` |
| 8 | Experiments: environment, comparisons, noise, blur, contrast, light, scale, background; stages; metrics; discussion | §6 (Tables 20–30, Figures 11–23), §7; `../result/` |
| 9 | Report of at least 15 pages with the required sections | 40 pages: cover page; abstract, keywords and contents; §1–§9; references; appendices |
| 10 | Presentation of at least 10 minutes, both speak, required topics, live demonstration, source code | Slides 1–15 (problem, literature, algorithms, data, implementation with code, experiments, results, limitations, learning outcomes, responsibilities); live demonstration after slide 15 (`presentation/DEMO.md`); repository link on slide 15 |
| 11 | Both members can explain theory, code, data, tools and results | The report; code tour in `presentation/DEMO.md` |
| 12 | Attribution, no invented results, reused code identified | References (28 entries), §1.5, §2.4, §5.6; slide 16; `../THIRD_PARTY_NOTICES.md` |
| 13 | Report PDF, slides, runnable source, instructions, dataset links, references, responsibilities, repository version | This folder and the repository; dataset links in §4.1 (Table 11); tag on the cover page |
| 14 | Assessment considerations | Nothing separate to submit |

The 10-minute presentation is followed by 5 minutes of questions. Meeting the page count and the duration is not enough
by itself (guideline 14), and not being able to answer fundamental questions gives a grade of zero to that student
(guideline 11).

## Rebuilding the report

Run from the project folder. It needs Python with NumPy, pandas, scikit-learn, Pillow and pypdf, and Microsoft Edge or
Chrome, which prints the PDF.

```bash
pip install numpy pandas scikit-learn pillow pypdf
python ceng471/tools/report.py
```

`python ceng471/tools/figures.py` redraws the figures made for the report: resampling, kernel, augmentation, and the
wider layouts of the degradation and app-stage figures (`python ceng471/tools/figures.py degradations stages` draws
only those two). It needs PyTorch and Matplotlib; the app-stage figure also needs ONNX Runtime and the model files in
`mobile/assets/model/`. It never touches the figures in `result/`. The numbers in the report are read from `result/`;
names and student numbers from `team.json`. Close the PDF before rebuilding it.

The slides are edited in PowerPoint; `presentation/CENG471_Presentation.pdf` is exported from the `.pptx`.
