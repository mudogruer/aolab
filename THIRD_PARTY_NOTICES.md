# Third-party notices

Agent Optimizer Lab does not vendor or copy third-party source code. The dashboard is original HTML, CSS and JavaScript, uses system fonts and bundles no libraries.

The packages below are installed as dependencies and are not redistributed in this repository. Their licenses were read from installed distribution metadata (`License-Expression`, `License` or the license classifiers) on 2026-12-07. Versions are those in the hash-pinned locks under `ci/`. Each package's own license governs it.

## Build

| Package | Version | License |
| --- | --- | --- |
| setuptools (build backend, not installed at runtime) | 84.2.1 in the CI and container locks; 77 or later required | MIT |

## Runtime (always installed)

| Package | Version | License |
| --- | --- | --- |
| pydantic | 2.14.4 | MIT |
| pydantic-core | 2.50.5 | MIT |
| annotated-types | 0.8.0 | MIT |
| typing-extensions | 4.16.0 | PSF-2.0 |
| typing-inspection | 0.4.5 | MIT |

## `api` extra (also in the container image)

| Package | Version | License |
| --- | --- | --- |
| fastapi | 0.165.0 | MIT |
| starlette | 1.10.0 | BSD-3-Clause |
| uvicorn | 0.55.0 | BSD-3-Clause |
| anyio | 4.16.0 | MIT |
| h11 | 0.16.0 | MIT |
| idna | 3.20 | BSD-3-Clause |
| click | 8.5.1 | BSD-3-Clause |
| annotated-doc | 0.0.7 | MIT |
| opentelemetry-api | 1.45.2 | Apache-2.0 |

## `multi-provider` extra (also in the provider container image)

| Package | Version | License |
| --- | --- | --- |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause |
| cffi | 2.1.1 | MIT-0 |
| pycparser | 3.12 | BSD-3-Clause |

## Optional extras (installed only on request)

| Extra | Packages and licenses |
| --- | --- |
| `openai` | openai (Apache-2.0), python-dotenv (BSD-3-Clause), httpx2 and httpcore2 (BSD-3-Clause), jiter (MIT), sniffio (MIT OR Apache-2.0), truststore (MIT) |
| `anthropic` | anthropic (Apache-2.0), docstring-parser (MIT) |
| `mcp` | mcp and mcp-types (MIT), jsonschema, jsonschema-specifications, referencing and rpds-py (MIT), attrs (MIT), pyjwt (MIT), python-multipart (Apache-2.0), sse-starlette (BSD-3-Clause), pywin32 on Windows (PSF) |
| `gepa` | GEPA 0.1.4 (MIT), optional and hash-pinned in `ci/gepa-requirements.txt`. [Official source](https://github.com/gepa-ai/gepa/tree/8b0ce6cd99a234f6b74daf37558a2ac0ce18f975) |
| `dev` | pytest, pluggy and iniconfig (MIT), mypy, mypy-extensions, librt and ast-serialize (MIT), ruff (MIT), httpx and httpcore (BSD-3-Clause), pygments (BSD-2-Clause), packaging (Apache-2.0 OR BSD-2-Clause), colorama (BSD), certifi and pathspec (MPL-2.0) |

certifi and pathspec are MPL-2.0. They are installed unmodified as development dependencies and are not redistributed here.

## Container image

The Dockerfile builds on a digest-pinned `python:3.12.14-slim-bookworm` base. CPython is under the PSF License. The Debian base contains packages under their own licenses, including GPL, LGPL, BSD and MIT. This repository distributes the Dockerfile, not a built image. Anyone who distributes a built image takes on the Debian source and license obligations.

## Data

- **BANKING77** (© PolyAI, CC BY 4.0, https://github.com/PolyAI-LDN/task-specific-datasets). The research package in `docs/research/banking77-pilot/` contains case identifiers, intent labels and SHA-256 digests of the case text, but no case text. Its sampling script downloads the pinned source. Cite Casanueva et al. (2020), arXiv:2003.04807.
- Loaders for other public corpora (GSM8K, QuALITY, LongBench v2) download nothing by default. They need data that you obtain under its own terms.
- All test and fixture data is synthetic.
