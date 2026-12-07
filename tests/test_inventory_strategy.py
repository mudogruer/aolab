"""Offline tests for the conservative inventory grammar.

The fixtures are newly written. They are not rows from the H001 dataset.
The unquoted warehouse form is the superseded grammar and must abstain.
"""

from agent_optimizer_lab.strategies.inventory_extraction import (
    InventoryExtractionStrategy,
)

_STRATEGY = InventoryExtractionStrategy()
_ARABIC_ONE = "\u0661"


def _abstains(text: str, reason: str = "unsupported-grammar") -> None:
    attempt = _STRATEGY.attempt(input_data={"text": text})
    assert attempt.outcome == "abstained", text
    assert attempt.reason == reason, text
    assert attempt.output is None


def test_quoted_move_sentence_resolves_and_marks_unstated_fields_null() -> None:
    first = _STRATEGY.attempt(
        input_data={"text": 'Move item code ZX-15 to warehouse "North Dock".'}
    )
    second = _STRATEGY.attempt(
        input_data={"text": '  Move item code QD-7 to warehouse "Blue Crane Yard".  '}
    )

    assert first.outcome == "resolved"
    assert first.reason == "move-item-to-warehouse"
    assert first.output == {
        "item_code": "ZX-15",
        "quantity": None,
        "warehouse": "North Dock",
        "reference": None,
        "delivery_date": None,
    }
    assert isinstance(second.output, dict)
    assert second.output["item_code"] == "QD-7"
    assert second.output["warehouse"] == "Blue Crane Yard"


def test_quoted_compact_record_accepts_zero_quantity_and_a_real_date() -> None:
    leap = _STRATEGY.attempt(
        input_data={"text": 'item ZX-15 qty 0 wh "North Dock" ref KL-9 date 2024-02-29'}
    )
    later = _STRATEGY.attempt(
        input_data={
            "text": 'item MN-440 qty 12 wh "River Shed" ref PQ-8 date 2026-05-12'
        }
    )

    assert leap.outcome == "resolved"
    assert leap.output is not None
    assert leap.output["quantity"] == 0
    assert leap.output["delivery_date"] == "2024-02-29"
    assert later.outcome == "resolved"
    assert later.output is not None
    assert later.output["item_code"] == "MN-440"
    assert later.output["warehouse"] == "River Shed"


def test_unquoted_warehouse_grammar_abstains() -> None:
    samples = (
        "Move item code ZX-15 to warehouse North Dock.",
        "Move item code ZX-15 to warehouse North Dock Ship Overnight.",
        "item ZX-15 qty 0 wh North Dock ref KL-9 date 2024-02-29",
        'Move item code ZX-15 to warehouse "North Dock". Ship overnight.',
        'item ZX-15 qty 4 wh "North Dock" ref KL-9 date 2026-05-12 extra',
    )
    for text in samples:
        _abstains(text)


def test_malformed_quotation_marks_abstain() -> None:
    samples = (
        'Move item code ZX-15 to warehouse "North Dock.',
        'Move item code ZX-15 to warehouse North Dock".',
        'Move item code ZX-15 to warehouse "North "Dock"."',
        'Move item code ZX-15 to warehouse "".',
        'item ZX-15 qty 4 wh "North \\"Dock\\"" ref KL-9 date 2026-05-12',
        'item ZX-15 qty 4 wh "North Dock ref KL-9 date 2026-05-12',
    )
    for text in samples:
        _abstains(text)


def test_non_ascii_and_unsupported_numbers_abstain() -> None:
    samples = (
        f'Move item code ZX-{_ARABIC_ONE} to warehouse "North Dock".',
        f'item ZX-{_ARABIC_ONE} qty 4 wh "North Dock" ref KL-9 date 2026-05-12',
        f'item ZX-15 qty 4 wh "North Dock" ref KL-{_ARABIC_ONE} date 2026-05-12',
        f'item ZX-15 qty {_ARABIC_ONE} wh "North Dock" ref KL-9 date 2026-05-12',
        f'item ZX-15 qty 1{_ARABIC_ONE} wh "North Dock" ref KL-9 date 2026-05-12',
        f'item ZX-15 qty 4 wh "North Dock" ref KL-9 date 2026-05-1{_ARABIC_ONE}',
        'item ZX-15 qty 007 wh "North Dock" ref KL-9 date 2026-05-12',
        'item ZX-15 qty 00 wh "North Dock" ref KL-9 date 2026-05-12',
        'item ZX-15 qty 1000000 wh "North Dock" ref KL-9 date 2026-05-12',
        'item ZX-15 qty 4 wh "North Dock" ref KL-9 date 2026-02-31',
        'item ZX-15 qty 4 wh "North Dock" ref KL-9 date 2025-02-29',
        'item ZX-15 qty 4 wh "North Dock" ref KL-9 date 03/04/2026',
    )
    reasons = {
        'item ZX-15 qty 4 wh "North Dock" ref KL-9 date 2026-02-31': "invalid-date",
        'item ZX-15 qty 4 wh "North Dock" ref KL-9 date 2025-02-29': "invalid-date",
    }
    for text in samples:
        _abstains(text, reasons.get(text, "unsupported-grammar"))


def test_corrections_conflicts_and_malformed_messages_abstain() -> None:
    samples = {
        'Actually, move item code ZX-15 to warehouse "North Dock".': (
            "unsupported-grammar"
        ),
        (
            'Move item code ZX-15 to warehouse "North Dock". '
            'Move item code QD-7 to warehouse "River Shed".'
        ): "unsupported-grammar",
        'Move item code ZX-15 to warehouse "North Dock or River Shed".': (
            "unsupported-grammar"
        ),
        'Move item code ZX-15 to warehouse "North Dock", quantity about 20.': (
            "unsupported-grammar"
        ),
        "Move item code ZX-15.": "unsupported-grammar",
        'item ZX-15 qty 4 wh "North Dock" ref KL-9': "unsupported-grammar",
        "": "unsupported-grammar",
        "   ": "unsupported-grammar",
    }
    for text, reason in samples.items():
        _abstains(text, reason)

    assert _STRATEGY.attempt(input_data={"text": None}).reason == "missing-message"
    assert _STRATEGY.attempt(input_data={"text": 4}).reason == "missing-message"
    assert _STRATEGY.attempt(input_data={"text": ["ZX-15"]}).reason == "missing-message"
    assert _STRATEGY.attempt(input_data=[]).reason == "missing-message"
    assert _STRATEGY.attempt(input_data="").reason == "unsupported-grammar"


def test_case_identifier_does_not_become_an_extracted_field() -> None:
    text = 'Move item code ZX-15 to warehouse "North Dock".'
    clean = _STRATEGY.attempt(input_data={"text": text})
    marked = _STRATEGY.attempt(input_data={"text": text, "case_id": "simple-03"})

    assert clean.outcome == "resolved"
    assert clean.output is not None
    assert "simple-03" not in str(clean.output)
    assert marked.outcome == "abstained"
    assert marked.reason == "extra-input-fields"
    assert marked.output is None
