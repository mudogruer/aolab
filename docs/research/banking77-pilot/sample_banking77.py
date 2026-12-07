"""Deterministic BANKING77 six-class sample for the AOLAB pilot (standard library only).

Usage:
    python sample_banking77.py RAW_DIR OUT_DIR

RAW_DIR holds train.csv, test.csv and categories.json from
https://github.com/PolyAI-LDN/task-specific-datasets at commit
57ec275d8078af65b7731c2a98be812d844a6d6b (banking_data/). The script refuses any
file whose SHA-256 differs from the pinned value. OUT_DIR receives:

- development.json and held-out.json: AOLAB dataset definitions with the
  declared public source (case text included; keep out of version control);
- manifest.json: source digests, the screening and deduplication counts, and
  each sampled case's identity, split, label, source row and text digest
  (no case text), suitable for version control.

BANKING77 (Casanueva et al., 2020) is licensed CC BY 4.0.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
REPOSITORY = "https://github.com/PolyAI-LDN/task-specific-datasets"
SOURCE_URL = REPOSITORY + "/tree/" + COMMIT + "/banking_data"
PINNED_SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": (
        "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63"
    ),
}
LABELS = (
    "change_pin",
    "pin_blocked",
    "passcode_forgotten",
    "lost_or_stolen_card",
    "compromised_card",
    "lost_or_stolen_phone",
)
SEED = 42
DEVELOPMENT_PER_LABEL = 5
HELD_OUT_PER_LABEL = 10
ATTRIBUTION = (
    "BANKING77: Casanueva, I., Temčinas, T., Gerz, D., Henderson, M. and Vulić, I. "
    "(2020). Efficient Intent Detection with Dual Sentence Encoders. arXiv:2003.04807. "
    "PolyAI, CC BY 4.0. Six-class subset sampled and screened for this pilot; "
    "no case text was modified."
)
DATA_USE = (
    "Exploratory six-class intent-classification pilot. Cases were screened locally "
    "with a deterministic policy (no e-mail addresses, URLs, digit runs of 4 or more, "
    "or @ handles) and are sent only through AOLAB's protected runtime to the approved "
    "provider model. Held-out cases never reach the candidate generator."
)

# Screening: deterministic exclusion of anything that could carry a personal or
# account identifier. BANKING77 queries are short customer-service questions; the
# rule is deliberately broad and its counts are reported.
_SCREEN = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("url", re.compile(r"https?://|www\.", re.IGNORECASE)),
    ("digits-4-plus", re.compile(r"\d{4,}")),
    ("handle", re.compile(r"@\w")),
)


def normalize(text: str) -> str:
    """Case-folded, punctuation-free, whitespace-collapsed form used for duplicates."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(raw: Path, name: str) -> bytes:
    data = (raw / name).read_bytes()
    if sha256(data) != PINNED_SHA256[name]:
        raise SystemExit(f"{name}: SHA-256 does not match the pinned source")
    return data


def rows(data: bytes) -> list[tuple[int, str, str]]:
    """(1-based data row, text, label) in file order."""
    reader = csv.DictReader(data.decode("utf-8").splitlines())
    return [
        (number, row["text"], row["category"]) for number, row in enumerate(reader, 1)
    ]


def main(raw: Path, out: Path) -> None:
    categories = json.loads(read(raw, "categories.json"))
    if not set(LABELS) <= set(categories) or len(categories) != 77:
        raise SystemExit("labels are not in the canonical 77-label list")
    train = [row for row in rows(read(raw, "train.csv")) if row[2] in LABELS]
    test = [row for row in rows(read(raw, "test.csv")) if row[2] in LABELS]
    counts: dict[str, dict[str, int]] = {}

    def screen(
        split: str, items: list[tuple[int, str, str]]
    ) -> list[tuple[int, str, str]]:
        kept, excluded = [], {name: 0 for name, _ in _SCREEN}
        for item in items:
            hit = next((name for name, rule in _SCREEN if rule.search(item[1])), None)
            if hit:
                excluded[hit] += 1
            else:
                kept.append(item)
        counts[split + "-screened-out"] = excluded
        return kept

    def unique(
        split: str, items: list[tuple[int, str, str]]
    ) -> list[tuple[int, str, str]]:
        # Keep the first occurrence of each normalized text; drop texts whose
        # normalized form carries two different labels.
        labels: dict[str, set[str]] = {}
        for _, text, label in items:
            labels.setdefault(normalize(text), set()).add(label)
        seen: set[str] = set()
        kept = []
        dropped = conflicting = 0
        for item in items:
            key = normalize(item[1])
            if len(labels[key]) > 1:
                conflicting += 1
            elif key in seen:
                dropped += 1
            else:
                seen.add(key)
                kept.append(item)
        counts[split + "-deduplicated"] = {
            "duplicates": dropped,
            "label-conflicts": conflicting,
        }
        return kept

    test = unique("test", screen("test", test))
    held_out_keys = {normalize(text) for _, text, _ in test}
    train = unique("train", screen("train", train))
    # Cross-split rule: a training text whose normalized form appears in the
    # eligible test pool is never a development case.
    before = len(train)
    train = [row for row in train if normalize(row[1]) not in held_out_keys]
    counts["train-removed-as-test-duplicates"] = {"rows": before - len(train)}

    rng = random.Random(SEED)
    sampled: dict[str, list[tuple[int, str, str]]] = {"development": [], "held-out": []}
    for split, pool, per_label in (
        ("development", train, DEVELOPMENT_PER_LABEL),
        ("held-out", test, HELD_OUT_PER_LABEL),
    ):
        for label in LABELS:
            eligible = [row for row in pool if row[2] == label]
            counts.setdefault("eligible", {})[f"{split}:{label}"] = len(eligible)
            sampled[split].extend(rng.sample(eligible, per_label))
        # Case identities carry no label: the order is shuffled before numbering.
        rng.shuffle(sampled[split])

    out.mkdir(parents=True, exist_ok=True)
    manifest_cases = []
    for split, prefix, aolab_split, source_file in (
        ("development", "dev", "development", "train.csv"),
        ("held-out", "ho", "evaluation", "test.csv"),
    ):
        cases = []
        for index, (row, text, label) in enumerate(sampled[split], 1):
            case_id = f"{prefix}-{index:02d}"
            cases.append(
                {
                    "case_id": case_id,
                    "split": aolab_split,
                    "input": text,
                    "expected": label,
                }
            )
            manifest_cases.append(
                {
                    "case_id": case_id,
                    "split": aolab_split,
                    "label": label,
                    "source_file": source_file,
                    "source_row": row,
                    "text_sha256": sha256(text.encode("utf-8")),
                }
            )
        definition = {
            "title": f"BANKING77 six-class pilot, {split}",
            "cases": cases,
            "source": {
                "origin": "public-labelled",
                "name": "BANKING77 (PolyAI)",
                "source_url": SOURCE_URL,
                "revision": COMMIT,
                "license": "CC-BY-4.0",
                "attribution": ATTRIBUTION,
                "content_sha256": PINNED_SHA256[source_file],
                "data_use": DATA_USE,
                "provider_transmission": True,
            },
        }
        text = json.dumps(definition, ensure_ascii=False, indent=2) + "\n"
        (out / f"{split}.json").write_bytes(text.encode("utf-8"))
        counts.setdefault("dataset-file-sha256", {})[f"{split}.json"] = sha256(
            text.encode("utf-8")
        )
    manifest = {
        "source": {"url": SOURCE_URL, "commit": COMMIT, "sha256": PINNED_SHA256},
        "labels": list(LABELS),
        "seed": SEED,
        "per_label": {
            "development": DEVELOPMENT_PER_LABEL,
            "held-out": HELD_OUT_PER_LABEL,
        },
        "normalization": "casefold; non-word characters to spaces; collapse whitespace",
        "screening": [name for name, _ in _SCREEN],
        "counts": counts,
        "cases": manifest_cases,
    }
    (out / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
