"""Offline research contracts with no execution or promotion authority."""

from datetime import UTC, datetime
from decimal import Decimal, Inexact, InvalidOperation, Overflow
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field

from agent_optimizer_lab.contracts import _money_context

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
PublicId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]


def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


Timestamp = Annotated[AwareDatetime, AfterValidator(_utc)]


def _add_reservation(total: Decimal, reservation: Decimal) -> Decimal:
    """Add validated research costs exactly within the monetary exponent range."""
    if total.is_zero():
        return reservation
    if reservation.is_zero():
        return total
    total_exp = total.as_tuple().exponent
    reservation_exp = reservation.as_tuple().exponent
    assert isinstance(total_exp, int) and isinstance(reservation_exp, int)
    # Align both coefficients and allow one additional digit for a carry.
    precision = (
        max(total.adjusted(), reservation.adjusted())
        - min(total_exp, reservation_exp)
        + 2
    )
    context = _money_context()
    if precision > context.Emax - context.Emin + 2:
        raise ValueError("reservation exceeds supported decimal precision")
    context.prec = precision
    context.traps[Inexact] = True
    try:
        return context.add(total, reservation)
    except (Inexact, InvalidOperation, Overflow) as exc:
        raise ValueError("reservation total cannot be represented exactly") from exc


class ResearchModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, revalidate_instances="always"
    )
