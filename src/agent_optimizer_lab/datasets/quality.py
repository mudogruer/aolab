"""QuALITY v1.0.1 intake for the AOLAB H006 protocol.

The loader reads the publisher's HTML-stripped train and development files.
It does not download data. Gold labels stay off the visible input. The test
split is not loaded because its labels are not public.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from agent_optimizer_lab.contracts import JsonValue

RELEASE = "v1.0.1"
PROTOCOL = "aolab-quality-v1"
BENCHMARK = "quality-v1.0.1"
SAMPLE_SEED = 20261128
GITHUB_COMMIT = "05e85750d4c5444d2a0a4ad299f6df5f4df06068"
ZIP_SHA256 = "58552970c3dc4fe199654579e9f74139becd90fca61ddc2eb0b0d82cbb437341"
TRAIN_SHA256 = "4011e9952d5395beb8ff7637b963481a400630c1bbe2f40dc0d83f5d59f926ed"
DEV_SHA256 = "99852d874994078e4b4112b71ceca4dd35aa3a24ff6d3a35c051be25295b4fef"
ZIP_URL = (
    "https://raw.githubusercontent.com/nyu-mll/quality/"
    f"{GITHUB_COMMIT}/data/v1.0.1/QuALITY.v1.0.1.zip"
)
DATASET_LICENSE_URL = "https://nyu-mll.github.io/quality/"
CC_BY_40 = "https://creativecommons.org/licenses/by/4.0/"
LABELS = {1: "A", 2: "B", 3: "C", 4: "D"}
CHUNK_CHARS = 4000
MAX_CHARS = 8000
PRIOR_CAP_CHARS = 16000

_CC_BY_40 = "Creative Commons Attribution 4.0 International License (CC BY 4.0)"
_SOURCE_EVIDENCE: dict[str, dict[str, str]] = {
    "misc-longshort": {
        "publisher": "The Long + Short, Nesta",
        "license": "CC BY 4.0",
        "evidence_url": "https://thelongandshort.org/using-our-content",
        "evidence": (
            "The publisher states that, unless a story says otherwise, "
            "its text is published under CC BY 4.0 and may be copied for "
            "any purpose, including commercial use, with attribution to "
            "the author and The Long + Short."
        ),
        "attribution": (
            "Attribute the author and The Long + Short, and include "
            "the article URL and CC BY 4.0."
        ),
        "third_party": (
            "Photographs and illustrations remain with their creators and "
            "are not included. The HTML-stripped release removes images."
        ),
    },
    "misc-freesouls": {
        "publisher": "FREESOULS, Joi Ito",
        "license": "CC BY 4.0",
        "evidence_url": "https://github.com/freesouls-cc/freesouls.cc/blob/master/LICENSE.txt",
        "evidence": (
            "The FREESOULS.cc repository license is the full Creative "
            "Commons Attribution 4.0 International Public License."
        ),
        "attribution": (
            "Attribute the essay author and FREESOULS, and include "
            "the essay URL and CC BY 4.0."
        ),
        "third_party": (
            "Portrait photographs are covered by a separate model release "
            "that does not authorize advertising use. Images are not "
            "included in the HTML-stripped text."
        ),
    },
    "misc-openaccess": {
        "publisher": "The MIT Press",
        "license": "CC BY 4.0",
        "evidence_url": "https://mitpress.mit.edu/9780262517638/open-access/",
        "evidence": (
            "The MIT Press catalog lists Peter Suber's Open Access with "
            "license info CC BY. The selected rows are chapters from that "
            "open-access edition."
        ),
        "attribution": (
            "Attribute Peter Suber and The MIT Press, and include "
            "the chapter URL and CC BY 4.0."
        ),
        "third_party": (
            "Quotations inside a chapter are not separately relicensed. "
            "The selected unit is the chapter as published under the "
            "book's CC BY release."
        ),
    },
}
_DEVELOPMENT_INSPECTIONS: dict[str, dict[str, str]] = {
    "99901": {
        "inspected_on": "2026-11-28",
        "inspection_url": "https://thelongandshort.org/machines/the-future-of-intelligence",
        "license_url": "https://thelongandshort.org/using-our-content",
        "page_exception": (
            "The article page does not state a license different from "
            "the site-wide CC BY 4.0 grant."
        ),
        "attribution": (
            "Attribute Harry Armstrong and The Long + Short, include the "
            "article URL and CC BY 4.0, and indicate that HTML tags were "
            "removed."
        ),
        "third_party_restrictions": (
            "The stripped text keeps the credit 'Vintage toy robot image "
            "by josefkubes/Shutterstock'. The image itself is not included "
            "and is not CC BY. Stephen Cave's edited remarks are part of "
            "the published story."
        ),
        "decision": "eligible",
    },
    "99902": {
        "inspected_on": "2026-11-28",
        "inspection_url": "https://thelongandshort.org/forecasts/divided-we-stand",
        "license_url": "https://thelongandshort.org/using-our-content",
        "page_exception": (
            "The article page does not state a license different from "
            "the site-wide CC BY 4.0 grant."
        ),
        "attribution": (
            "Attribute Tim Maughan and The Long + Short, include the "
            "article URL and CC BY 4.0, and indicate that HTML tags were "
            "removed."
        ),
        "third_party_restrictions": (
            "The page credits an illustration by Mike Stout. That image "
            "is not in the stripped text and is not CC BY. The Chevrolet "
            "commercial is fictional text inside the story."
        ),
        "decision": "eligible",
    },
    "99903": {
        "inspected_on": "2026-11-28",
        "inspection_url": (
            "https://thelongandshort.org/society/is-there-such-thing-as-a-criminal-face"
        ),
        "license_url": "https://thelongandshort.org/using-our-content",
        "page_exception": (
            "The article page does not state a license different from "
            "the site-wide CC BY 4.0 grant."
        ),
        "attribution": (
            "Attribute Rhodri Marsden and The Long + Short, include the "
            "article URL and CC BY 4.0, and indicate that HTML tags were "
            "removed."
        ),
        "third_party_restrictions": (
            "The page credits an illustration by Luke Best and refers to "
            "face-sample images from a third-party paper. Those images are "
            "not in the stripped text. Short quotations from other works "
            "are not separately relicensed."
        ),
        "decision": "eligible",
    },
    "99910": {
        "inspected_on": "2026-11-28",
        "inspection_url": (
            "https://thelongandshort.org/growth/"
            "new-money-do-local-currencies-actually-work"
        ),
        "license_url": "https://thelongandshort.org/using-our-content",
        "page_exception": (
            "The article page does not state a license different from "
            "the site-wide CC BY 4.0 grant. The Friends Provident "
            "Foundation credit is a funding note, not a license exception."
        ),
        "attribution": (
            "Attribute Hazel Sheffield and The Long + Short, include the "
            "article URL and CC BY 4.0, and indicate that HTML tags were "
            "removed."
        ),
        "third_party_restrictions": (
            "The stripped text keeps the credit 'Illustration by "
            "PureSolution/Shutterstock' and the Friends Provident "
            "Foundation funding note. The illustration is not included "
            "and is not CC BY. Page photos by Neil Scott are also absent."
        ),
        "decision": "eligible",
    },
    "99912": {
        "inspected_on": "2026-11-28",
        "inspection_url": "https://thelongandshort.org/life-death/obstetrics-for-beginners",
        "license_url": "https://thelongandshort.org/using-our-content",
        "page_exception": (
            "The article page does not state a license different from "
            "the site-wide CC BY 4.0 grant."
        ),
        "attribution": (
            "Attribute Geoff Watts and The Long + Short, include the "
            "article URL and CC BY 4.0, and indicate that HTML tags were "
            "removed."
        ),
        "third_party_restrictions": (
            "The page credits photographs courtesy of Adam, Rouilly. "
            "Those photographs are not in the stripped text and are not "
            "CC BY."
        ),
        "decision": "eligible",
    },
    "99917": {
        "inspected_on": "2026-11-28",
        "inspection_url": "https://thelongandshort.org/cities/the-resurgence-of-the-city-state",
        "license_url": "https://thelongandshort.org/using-our-content",
        "page_exception": (
            "The article page does not state a license different from "
            "the site-wide CC BY 4.0 grant."
        ),
        "attribution": (
            "Attribute Christopher Beanland and The Long + Short, include "
            "the article URL and CC BY 4.0, and indicate that HTML tags "
            "were removed."
        ),
        "third_party_restrictions": (
            "The page shows an 1886 Droysen/Andrée map and a Nuremberg "
            "Chronicle illustration. Those images are not in the stripped "
            "text and are not CC BY. Short quotations from named speakers "
            "are not separately relicensed."
        ),
        "decision": "eligible",
    },
    "99920": {
        "inspected_on": "2026-11-28",
        "inspection_url": (
            "https://freesouls.cc/essays/06-yochai-benkler-complexity-and-humanity.html"
        ),
        "license_url": (
            "https://github.com/freesouls-cc/freesouls.cc/blob/master/LICENSE.txt"
        ),
        "page_exception": (
            "The essay page does not state a license different from the "
            "repository CC BY 4.0 text. The stripped essay does not "
            "include the website biography box."
        ),
        "attribution": (
            "Attribute Yochai Benkler and FREESOULS, include the essay "
            "URL and CC BY 4.0, and indicate that HTML tags were removed."
        ),
        "third_party_restrictions": (
            "The page shows a Flickr portrait. The portrait is not in "
            "the stripped text. The model release does not authorize "
            "advertising use of images."
        ),
        "decision": "eligible",
    },
    "99921": {
        "inspected_on": "2026-11-28",
        "inspection_url": "https://freesouls.cc/essays/02-joi-ito-just-another-free-soul.html",
        "license_url": (
            "https://github.com/freesouls-cc/freesouls.cc/blob/master/LICENSE.txt"
        ),
        "page_exception": (
            "The essay page does not state a license different from the "
            "repository CC BY 4.0 text. The page says the interview was "
            "conducted by Christopher Adams and Chiang Huei-Hsien and "
            "credits 'Photo CC-by Mizuka'. The stripped text omits that "
            "biography box and photograph."
        ),
        "attribution": (
            "Attribute Joi Ito and FREESOULS, include the essay URL and "
            "CC BY 4.0, and indicate that HTML tags were removed."
        ),
        "third_party_restrictions": (
            "The Mizuka photograph is CC BY on the page but is not in "
            "the stripped text. The model release does not authorize "
            "advertising use of portraits."
        ),
        "decision": "eligible",
    },
    "99924": {
        "inspected_on": "2026-11-28",
        "inspection_url": "https://openaccesseks.mitpress.mit.edu/pub/6y6fc8k5/release/2",
        "license_url": "https://mitpress.mit.edu/9780262517638/open-access/",
        "page_exception": (
            "The chapter page does not display a separate license "
            "notice. Eligibility uses the MIT Press catalog entry, which "
            "lists License info CC BY for this open-access edition."
        ),
        "attribution": (
            "Attribute Peter Suber and The MIT Press, include the "
            "chapter URL and CC BY 4.0, and indicate that HTML tags were "
            "removed."
        ),
        "third_party_restrictions": (
            "Quotations inside the chapter, including the Budapest, "
            "Bethesda, and Berlin statements, are not separately "
            "relicensed. The catalog grant is for the book edition."
        ),
        "decision": "eligible",
    },
}
_EXPECTED_LICENSE = {
    source: f"{_CC_BY_40}; {url}"
    for source, url in (
        ("misc-longshort", "https://thelongandshort.org/using-our-content"),
        ("misc-freesouls", "https://freesouls.cc"),
        ("misc-openaccess", "https://openaccesseks.mitpress.mit.edu"),
    )
}


@dataclass(frozen=True)
class QualityQuestion:
    """One labeled question whose visible fields contain no gold."""

    question_id: str
    article_id: str
    split: str
    source: str
    title: str
    author: str
    url: str
    year: str
    difficult: bool
    context_chars: int
    content_sha256: str
    question_sha256: str
    visible_input: dict[str, JsonValue]
    answer: str


def map_gold_label(label: object) -> str:
    """Map a QuALITY 1–4 option index to the A–D answer contract."""
    if label not in LABELS:
        raise ValueError("QuALITY gold label must be 1, 2, 3, or 4")
    return LABELS[label]


def selection_cap(lengths: Sequence[int]) -> tuple[int, int]:
    """Choose a cap from article lengths, below the version-1 cap.

    The returned cap is 8,000 characters when that value is shorter than
    every eligible article. The version-1 cap of 16,000 sits above the
    first quartile of this corpus and cannot reduce those shorter articles.
    """
    if not lengths or min(lengths) < 1:
        raise ValueError("selection cap needs positive article lengths")
    if min(lengths) <= MAX_CHARS:
        raise ValueError("selection cap is not shorter than every article")
    return CHUNK_CHARS, MAX_CHARS


def load_eligible_questions(
    directory: Path,
) -> tuple[QualityQuestion, ...]:
    """Load rights-cleared train and development questions.

    ``directory`` contains the extracted v1.0.1 HTML-stripped files.
    """
    train = _read_split(directory / "QuALITY.v1.0.1.htmlstripped.train", TRAIN_SHA256)
    development = _read_split(directory / "QuALITY.v1.0.1.htmlstripped.dev", DEV_SHA256)
    questions = _questions(train, "train") + _questions(development, "dev")
    _reject_duplicates(questions)
    return tuple(questions)


def sample_questions(
    questions: Sequence[QualityQuestion],
) -> tuple[tuple[QualityQuestion, ...], tuple[QualityQuestion, ...]]:
    """Draw 12 development and 36 evaluation questions.

    Development comes from the official train split and evaluation from
    the official development split. The draw uses the fixed seed and
    difficulty metadata. It does not read answers or model scores.
    """
    development = _draw(questions, "train", (("difficult", 6), ("ordinary", 6)))
    evaluation = _draw(questions, "dev", (("difficult", 18), ("ordinary", 18)))
    _reject_split_overlap(development, evaluation)
    return tuple(development), tuple(evaluation)


def rights_document(questions: Sequence[QualityQuestion]) -> dict[str, JsonValue]:
    """Return the source-level rights record without article text or gold."""
    articles: dict[tuple[str, str], QualityQuestion] = {}
    for question in questions:
        articles.setdefault((question.split, question.article_id), question)
    eligible = [
        _article_record(question)
        for _, question in sorted(articles.items(), key=lambda item: item[0])
    ]
    return {
        "protocol": PROTOCOL,
        "official_leaderboard": False,
        "dataset_annotation_license": {
            "name": "CC BY 4.0",
            "evidence_url": DATASET_LICENSE_URL,
            "scope": (
                "The NYU leaderboard states that the QuALITY dataset is "
                "distributed under CC BY 4.0. That declaration licenses "
                "the annotations. It is not the license of every source text."
            ),
        },
        "excluded_classes": [
            {
                "source": "Gutenberg",
                "decision": "excluded",
                "reason": (
                    "Each Gutenberg row carries the Project Gutenberg "
                    "license, which tells readers outside the United States "
                    "to check local law. US public-domain status is not "
                    "treated as worldwide clearance for use in Germany."
                ),
                "evidence_url": "https://www.gutenberg.org/policy/license.html",
            },
            {
                "source": "Slate",
                "decision": "excluded",
                "reason": (
                    "Slate rows point at the Open American National Corpus "
                    "license. Appendix I copyrights Slate Magazine to "
                    "Microsoft Corporation, and the license is a custom "
                    "end-user agreement rather than CC BY 4.0 or CC0."
                ),
                "evidence_url": "https://www.anc.org/OANC/license.txt",
            },
        ],
        "eligible_sources": cast(list[JsonValue], eligible),
    }


def protocol_document(
    questions: Sequence[QualityQuestion],
    *,
    rights_sha256: str,
) -> dict[str, JsonValue]:
    """Describe the AOLAB subset without gold labels."""
    development, evaluation = sample_questions(questions)
    lengths = sorted({question.context_chars for question in questions})
    chunk_chars, max_chars = selection_cap(
        tuple(question.context_chars for question in _articles(questions))
    )
    above_prior = sum(
        1
        for question in _articles(questions)
        if question.context_chars < PRIOR_CAP_CHARS
    )
    return {
        "protocol": PROTOCOL,
        "official_leaderboard": False,
        "identity_contract": "h006-quality-live-plan-v1",
        "release": RELEASE,
        "github_commit": GITHUB_COMMIT,
        "download_url": ZIP_URL,
        "zip_sha256": ZIP_SHA256,
        "train_sha256": TRAIN_SHA256,
        "dev_sha256": DEV_SHA256,
        "rights_sha256": rights_sha256,
        "seed": SAMPLE_SEED,
        "sampling": (
            "Official train supplies development and official dev supplies "
            "evaluation. Within each difficulty stratum, a seeded shuffle "
            "is followed by a round-robin across article ids."
        ),
        "label_map": {"1": "A", "2": "B", "3": "C", "4": "D"},
        "pretraining_contamination": (
            "The selected articles are public web and open-access texts. "
            "They may already appear in model pretraining. This subset is "
            "not a contamination-free held-out benchmark."
        ),
        "source_coverage": (
            "Eligible coverage is the CC BY 4.0 Long + Short, FREESOULS, "
            "and MIT Press Open Access rows in the labeled splits. "
            "Gutenberg, Slate, and the unlabeled test split are excluded."
        ),
        "article_count": len(tuple(_articles(questions))),
        "question_count": len(questions),
        "context_chars": {
            "min": lengths[0],
            "max": lengths[-1],
            "articles_shorter_than_16000": above_prior,
        },
        "selection": {
            "strategy_id": "h006-lexical-context-v2",
            "chunk_chars": chunk_chars,
            "max_chars": max_chars,
            "prior_strategy_id": "h006-lexical-context-v1",
            "prior_max_chars": PRIOR_CAP_CHARS,
            "basis": (
                "The cap is 8000 characters, below the shortest eligible "
                "article and near half the median. The 16000-character cap "
                "is longer than the articles counted above and cannot "
                "reduce those full texts."
            ),
        },
        "development_ids": [question.question_id for question in development],
        "evaluation_ids": [question.question_id for question in evaluation],
    }


def attribution_header(question: QualityQuestion) -> str:
    """Return the CC BY attribution line prefixed to a transmitted context."""
    evidence = _SOURCE_EVIDENCE[question.source]
    return (
        f"{question.author}. {question.title}. {evidence['publisher']}. "
        f"{question.url}. License: {evidence['license']} {CC_BY_40}. "
        "Modification: HTML tags were removed by the QuALITY v1.0.1 "
        "htmlstripped release, and this attribution line was added."
    )


def canonical_json(document: dict[str, JsonValue]) -> bytes:
    """Serialize a manifest with stable key order and a trailing newline."""
    return (
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _read_split(path: Path, expected_sha256: str) -> list[dict[str, JsonValue]]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("QuALITY file digest does not match the pinned release")
    rows = []
    for line in content.decode("utf-8").split("\n"):
        if line.strip() == "":
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError("QuALITY row must be an object")
        rows.append(payload)
    return rows


def _questions(
    rows: Iterable[dict[str, JsonValue]], split: str
) -> list[QualityQuestion]:
    grouped: dict[str, list[dict[str, JsonValue]]] = {}
    for row in rows:
        source = row.get("source")
        if source not in _SOURCE_EVIDENCE:
            continue
        if row.get("license") != _EXPECTED_LICENSE[str(source)]:
            raise ValueError("eligible source license field changed")
        article_id = str(row["article_id"])
        grouped.setdefault(article_id, []).append(row)
    questions: list[QualityQuestion] = []
    for _article_id, copies in sorted(grouped.items()):
        digests = {_content_sha256(str(copy["article"])) for copy in copies}
        if len(digests) != 1:
            raise ValueError("article copies do not have the same text")
        article = str(copies[0]["article"])
        content_sha256 = next(iter(digests))
        for copy in copies:
            questions_value = copy["questions"]
            if not isinstance(questions_value, list):
                raise ValueError("QuALITY questions must be a list")
            for index, item in enumerate(questions_value):
                if not isinstance(item, dict):
                    raise ValueError("QuALITY question must be an object")
                questions.append(
                    _question(copy, item, index, split, article, content_sha256)
                )
    return questions


def _question(
    row: dict[str, JsonValue],
    item: dict[str, JsonValue],
    index: int,
    split: str,
    article: str,
    content_sha256: str,
) -> QualityQuestion:
    options = item["options"]
    if (
        not isinstance(options, list)
        or len(options) != 4
        or not all(isinstance(option, str) for option in options)
    ):
        raise ValueError("QuALITY question must have four string options")
    difficult = item.get("difficult")
    if difficult not in (0, 1):
        raise ValueError("QuALITY difficulty flag must be 0 or 1")
    question = str(item["question"])
    choices = {letter: options[position] for position, letter in enumerate("ABCD")}
    question_id = f"{row['article_id']}:{row['set_unique_id']}:{index}"
    return QualityQuestion(
        question_id=question_id,
        article_id=str(row["article_id"]),
        split=split,
        source=str(row["source"]),
        title=str(row["title"]),
        author=str(row["author"]),
        url=str(row["url"]),
        year="" if row.get("year") is None else str(row["year"]),
        difficult=difficult == 1,
        context_chars=len(article),
        content_sha256=content_sha256,
        question_sha256=_content_sha256(question),
        visible_input={
            "benchmark": BENCHMARK,
            "question": question,
            "choices": choices,
            "context": article,
            "article_id": str(row["article_id"]),
            "source": str(row["source"]),
            "author": str(row["author"]),
            "title": str(row["title"]),
            "url": str(row["url"]),
        },
        answer=map_gold_label(item.get("gold_label")),
    )


def _article_record(question: QualityQuestion) -> dict[str, JsonValue]:
    evidence = _SOURCE_EVIDENCE[question.source]
    record: dict[str, JsonValue] = {
        "article_id": question.article_id,
        "author": question.author,
        "content_sha256": question.content_sha256,
        "context_chars": question.context_chars,
        "decision": "eligible",
        "license": evidence["license"],
        "license_evidence": evidence["evidence"],
        "license_url": evidence["evidence_url"],
        "official_split": question.split,
        "source": question.source,
        "third_party_restrictions": evidence["third_party"],
        "title": question.title,
        "url": question.url,
        "year": question.year,
        "attribution": evidence["attribution"],
    }
    inspection = _DEVELOPMENT_INSPECTIONS.get(question.article_id)
    if inspection is not None:
        record["decision"] = inspection["decision"]
        record["license_url"] = inspection["license_url"]
        record["attribution"] = inspection["attribution"]
        record["third_party_restrictions"] = inspection["third_party_restrictions"]
        record["development_inspection"] = {
            "inspected_on": inspection["inspected_on"],
            "inspection_url": inspection["inspection_url"],
            "page_exception": inspection["page_exception"],
        }
    return record


def _articles(questions: Sequence[QualityQuestion]) -> list[QualityQuestion]:
    found: dict[str, QualityQuestion] = {}
    for question in questions:
        found.setdefault(question.article_id, question)
    return list(found.values())


def _draw(
    questions: Sequence[QualityQuestion],
    split: str,
    quotas: tuple[tuple[str, int], ...],
) -> list[QualityQuestion]:
    selected: list[QualityQuestion] = []
    for name, count in quotas:
        difficult = name == "difficult"
        pool = [
            question
            for question in questions
            if question.split == split and question.difficult is difficult
        ]
        selected.extend(_round_robin(pool, count, f"{split}:{name}"))
    return selected


def _round_robin(
    pool: Sequence[QualityQuestion], count: int, label: str
) -> list[QualityQuestion]:
    items = sorted(
        pool, key=lambda question: (question.article_id, question.question_id)
    )
    random.Random(f"{SAMPLE_SEED}:{label}").shuffle(items)
    buckets: dict[str, list[QualityQuestion]] = {}
    order: list[str] = []
    for item in items:
        if item.article_id not in buckets:
            order.append(item.article_id)
            buckets[item.article_id] = []
        buckets[item.article_id].append(item)
    selected: list[QualityQuestion] = []
    while len(selected) < count:
        progressed = False
        for article_id in order:
            bucket = buckets[article_id]
            if not bucket:
                continue
            selected.append(bucket.pop(0))
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise ValueError(f"QuALITY stratum {label} does not have {count} questions")
    return selected


def _reject_duplicates(questions: Sequence[QualityQuestion]) -> None:
    seen_questions: set[str] = set()
    for question in questions:
        if question.question_sha256 in seen_questions:
            raise ValueError("eligible pool contains a duplicate question")
        seen_questions.add(question.question_sha256)


def _reject_split_overlap(
    development: Sequence[QualityQuestion], evaluation: Sequence[QualityQuestion]
) -> None:
    if {item.article_id for item in development} & {
        item.article_id for item in evaluation
    }:
        raise ValueError("development and evaluation share an article")
    if {item.content_sha256 for item in development} & {
        item.content_sha256 for item in evaluation
    }:
        raise ValueError("development and evaluation share article content")
    if {item.question_sha256 for item in development} & {
        item.question_sha256 for item in evaluation
    }:
        raise ValueError("development and evaluation share a question")


def _content_sha256(value: str) -> str:
    normalized = " ".join(value.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
