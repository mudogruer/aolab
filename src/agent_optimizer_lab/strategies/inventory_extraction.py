"""Conservative deterministic extractor for structured inventory text.

The strategy resolves an input only when the entire message matches one
supported production. Any other text is an abstention. A field that the
matched production does not mention is null because that production accounts
for the whole input and has no slot for the field. A failed search is not
treated as evidence that a field is absent.

A syntactic match is evidence for these two productions only. It is not a
claim of universal semantic correctness.

Supported grammar, after removing leading and trailing whitespace. Keywords,
spaces, and quotation marks are case sensitive and ASCII. No escaping is
supported. No other punctuation or trailing text is accepted.

1. Move sentence. Quantity, reference, and delivery date are explicitly absent.

   ``Move item code <item> to warehouse "<warehouse>".``

2. Compact labeled record. All five fields are present.

   ``item <item> qty <quantity> wh "<warehouse>" ref <reference> date <date>``

``<item>`` and ``<reference>`` are two to eight uppercase ASCII letters, a
hyphen, and one to six ASCII digits. ``<warehouse>`` is one to four words
inside one pair of straight double quotes. Each word is one uppercase ASCII
letter followed by one or more lowercase ASCII letters. Words are separated
by one ASCII space. The quotes are field boundaries, not part of the stored
value. An unquoted warehouse, an unmatched quote, an embedded quote, or a
backslash does not match.

``<quantity>`` is the ASCII character ``0`` or an ASCII decimal integer
without a leading zero, up to six digits. ``<date>`` is a real calendar date
whose characters are ASCII ``YYYY-MM-DD``. Non-ASCII digits do not match.
Python's ``int`` conversion accepts some non-ASCII digits, so a converted
number is kept only when its decimal text is exactly the matched token.

Corrections, competing actions, ranges, ambiguous dates, extra instructions,
and any sentence that is only partly recognized do not match. They abstain.
"""

import re
from datetime import date

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.strategies.contract import StrategyAttempt

_STRATEGY_ID = "inventory-extraction-v1"
_DIGITS = r"[0-9]"
_ITEM = rf"[A-Z]{{2,8}}-{_DIGITS}{{1,6}}"
_WORD = r"[A-Z][a-z]+"
_WAREHOUSE = rf"{_WORD}(?: {_WORD}){{0,3}}"
_QUOTED_WAREHOUSE = rf'"(?P<warehouse>{_WAREHOUSE})"'
_QUANTITY = rf"0|[1-9]{_DIGITS}{{0,5}}"
_DATE = rf"{_DIGITS}{{4}}-{_DIGITS}{{2}}-{_DIGITS}{{2}}"
_MOVE = re.compile(
    rf"Move item code (?P<item>{_ITEM}) to warehouse {_QUOTED_WAREHOUSE}\."
)
_COMPACT = re.compile(
    rf"item (?P<item>{_ITEM}) qty (?P<quantity>{_QUANTITY}) "
    rf"wh {_QUOTED_WAREHOUSE} ref (?P<reference>{_ITEM}) "
    rf"date (?P<date>{_DATE})"
)


class InventoryExtractionStrategy:
    """Resolve only the two productions documented on this module."""

    @property
    def strategy_id(self) -> str:
        return _STRATEGY_ID

    def attempt(self, *, input_data: JsonValue) -> StrategyAttempt:
        message = _message(input_data)
        if isinstance(message, StrategyAttempt):
            return message
        move = _MOVE.fullmatch(message)
        compact = _COMPACT.fullmatch(message)
        if move is not None and compact is not None:
            return _abstain("ambiguous-grammar")
        if move is not None:
            return _resolved(
                "move-item-to-warehouse",
                {
                    "item_code": move.group("item"),
                    "quantity": None,
                    "warehouse": move.group("warehouse"),
                    "reference": None,
                    "delivery_date": None,
                },
            )
        if compact is not None:
            quantity = _quantity(compact.group("quantity"))
            parsed_date = _calendar_date(compact.group("date"))
            if quantity is None or parsed_date is None:
                reason = "invalid-quantity" if quantity is None else "invalid-date"
                return _abstain(reason)
            return _resolved(
                "compact-labeled-record",
                {
                    "item_code": compact.group("item"),
                    "quantity": quantity,
                    "warehouse": compact.group("warehouse"),
                    "reference": compact.group("reference"),
                    "delivery_date": parsed_date,
                },
            )
        return _abstain("unsupported-grammar")


def _message(input_data: JsonValue) -> str | StrategyAttempt:
    if isinstance(input_data, str):
        return input_data.strip()
    if isinstance(input_data, dict):
        if set(input_data) != {"text"}:
            return _abstain("extra-input-fields")
        text = input_data.get("text")
        if not isinstance(text, str):
            return _abstain("missing-message")
        return text.strip()
    return _abstain("missing-message")


def _quantity(value: str) -> int | None:
    try:
        parsed = int(value)
    except ValueError:
        return None
    if str(parsed) != value:
        return None
    return parsed


def _calendar_date(value: str) -> str | None:
    if not re.fullmatch(_DATE, value):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    if parsed.isoformat() != value:
        return None
    return value


def _resolved(reason: str, output: dict[str, JsonValue]) -> StrategyAttempt:
    return StrategyAttempt(
        strategy_id=_STRATEGY_ID,
        outcome="resolved",
        reason=reason,
        output=output,
    )


def _abstain(reason: str) -> StrategyAttempt:
    return StrategyAttempt(
        strategy_id=_STRATEGY_ID,
        outcome="abstained",
        reason=reason,
        output=None,
    )
