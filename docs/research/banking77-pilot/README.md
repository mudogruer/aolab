# BANKING77 six-class pilot (research experiment 001)

| File | Contents |
| --- | --- |
| [PROTOCOL.md](PROTOCOL.md) | Frozen protocol, committed before any paid request and published unchanged |
| [RESULTS.md](RESULTS.md) | Results, limitations, expenditure and reproduction |
| [sample_banking77.py](sample_banking77.py) | Deterministic screening and sampling from the pinned source |
| [manifest.json](manifest.json) | Case identities, labels, source rows and text digests; no case text |
| [analyze.py](analyze.py) | The pre-specified analysis |
| [evidence/](evidence/) | AOLAB optimization and held-out reports, the held-out plan, research history, and `results.json`; no case text or credentials |
| [screenshots/](screenshots/) | Two real views of the live workspace, captured before cleanup. Screenshot `02` shows the headline label of the build used for the run, which was inaccurate; see the correction in [RESULTS.md](RESULTS.md#9-screenshots) |

Raw BANKING77 files and the generated datasets with case text are kept out of Git. Regenerate them with the script.

BANKING77 is © PolyAI, licensed CC BY 4.0, and cited as Casanueva et al. (2020), arXiv:2003.04807.

This is an exploratory pilot: one small model, six of 77 intents, 30 development and 60 held-out cases, one run. Read [RESULTS.md](RESULTS.md) for what it does and does not show.

**What is published here.** The protocol, sampling and analysis scripts, the case manifest (identities, labels and digests, no text), the reports the analysis reads, the research history and two screenshots. The optimization plan export and five further screenshots are withheld. They hold no additional results and contain internal reservation and connection details. No credential, case text or provider response is included.

**Licensing.** The BANKING77 dataset is licensed separately from AOLAB's software, under CC BY 4.0. No BANKING77 text is redistributed here; the case manifest records SHA-256 digests of the text, not the text. [`sample_banking77.py`](sample_banking77.py) downloads the pinned source files and rebuilds the samples. AOLAB's license covers the scripts and documents in this folder and does not cover the dataset.
