"""Exact rational arithmetic for the materials domain.

All measurements are parsed as exact decimal strings (or integers) into
``fractions.Fraction`` values, converted to MPa with exact power-of-ten
factors, and decided from exact rational intervals.  Rounding to three
decimal places is exact round-half-even and happens *after* the verdict is
chosen, matching the "decide before rounding" rule of the original
``benchmark.py`` reference script.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
from typing import Any

THRESHOLD_MPA = Fraction(5)
PAIR_COUNT = 3
OUTPUT_DECIMALS = 3

UNIT_TO_MPA: dict[str, Fraction] = {
    "MPa": Fraction(1),
    "kPa": Fraction(1, 1000),
    "GPa": Fraction(1000),
}

class MaterialsValidationError(ValueError):
    """Raised when raw materials data violates the frozen public contract."""


def parse_exact_decimal(value: Any, *, field: str = "value") -> Fraction:
    """Parse a decimal value into an exact Fraction without binary rounding.

    Integers, decimal strings, finite floats and finite ``Decimal`` values are
    converted through their exact decimal representation (``Decimal(str(x))``
    for floats), so binary floating-point artifacts never enter the
    authoritative calculation. Booleans, NaN/Inf and unparseable values are
    rejected.
    """

    if isinstance(value, bool):
        raise MaterialsValidationError(f"{field} must not be a boolean")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MaterialsValidationError(f"{field} must be finite")
        dec = Decimal(str(value))
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise MaterialsValidationError(f"{field} must be finite")
        dec = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise MaterialsValidationError(f"{field} must be a non-empty decimal string")
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:
            raise MaterialsValidationError(f"{field} must be a decimal number, got {value!r}") from exc
        if not dec.is_finite():
            raise MaterialsValidationError(f"{field} must be finite")
    else:
        raise MaterialsValidationError(
            f"{field} must be a decimal string, integer, finite float or Decimal, got {type(value).__name__}"
        )
    return Fraction(dec)


def quantity_to_mpa(quantity: Any, *, field: str = "quantity") -> Fraction:
    if not isinstance(quantity, dict) or set(quantity.keys()) != {"value", "unit"}:
        raise MaterialsValidationError(f"{field} must be an object with exactly 'value' and 'unit'")
    unit = quantity["unit"]
    if unit not in UNIT_TO_MPA:
        raise MaterialsValidationError(f"{field}.unit must be one of MPa/kPa/GPa, got {unit!r}")
    return parse_exact_decimal(quantity["value"], field=f"{field}.value") * UNIT_TO_MPA[unit]


def pair_readings_to_mpa(pair: Any, *, field: str = "pair") -> tuple[Fraction, Fraction]:
    if not isinstance(pair, dict) or set(pair.keys()) != {"a", "b"}:
        raise MaterialsValidationError(f"{field} must be an object with exactly 'a' and 'b'")
    a_mpa = quantity_to_mpa(pair["a"], field=f"{field}.a")
    b_mpa = quantity_to_mpa(pair["b"], field=f"{field}.b")
    return a_mpa, b_mpa


def mean_difference_mpa(pairs: list[Any], *, field: str = "pairs") -> Fraction:
    if not isinstance(pairs, list) or len(pairs) != PAIR_COUNT:
        raise MaterialsValidationError(f"{field} must contain exactly {PAIR_COUNT} pairs")
    total = Fraction(0)
    for idx, pair in enumerate(pairs):
        a_mpa, b_mpa = pair_readings_to_mpa(pair, field=f"{field}[{idx}]")
        total += b_mpa - a_mpa
    return total / PAIR_COUNT


def verdict_from_interval(low: Fraction, high: Fraction, threshold_mpa: Fraction = THRESHOLD_MPA) -> str:
    if low > threshold_mpa:
        return "accept"
    if high <= threshold_mpa:
        return "reject"
    return "defer"


def round_half_even_fraction(value: Fraction, places: int = OUTPUT_DECIMALS) -> Fraction:
    """Exact round-half-even of a rational to ``places`` decimal places."""

    if not isinstance(value, Fraction):
        value = Fraction(value)
    if places < 0:
        raise MaterialsValidationError("places must be non-negative")
    scale = 10**places
    scaled = value * scale
    numerator = scaled.numerator
    denominator = scaled.denominator
    sign = -1 if numerator < 0 else 1
    abs_n = abs(numerator)
    quotient, remainder = divmod(abs_n, denominator)
    twice = remainder * 2
    if twice > denominator or (twice == denominator and quotient % 2 == 1):
        quotient += 1
    return Fraction(sign * quotient, scale)


def compute_batch_gold(
    pairs: list[Any],
    error_bound_quantity: Any,
    threshold_mpa: Fraction = THRESHOLD_MPA,
) -> dict[str, Any]:
    """Compute the exact gold answer for one report batch."""

    d_mpa = mean_difference_mpa(pairs)
    e_mpa = quantity_to_mpa(error_bound_quantity, field="error_bound")
    if e_mpa < 0:
        raise MaterialsValidationError("error_bound must be non-negative")
    low_exact = d_mpa - e_mpa
    high_exact = d_mpa + e_mpa
    verdict = verdict_from_interval(low_exact, high_exact, threshold_mpa)
    low_rounded = round_half_even_fraction(low_exact, OUTPUT_DECIMALS)
    high_rounded = round_half_even_fraction(high_exact, OUTPUT_DECIMALS)
    return {
        "mean_diff_mpa": d_mpa,
        "error_bound_mpa": e_mpa,
        "low_exact": low_exact,
        "high_exact": high_exact,
        "low_rounded": low_rounded,
        "high_rounded": high_rounded,
        "low": float(low_rounded),
        "high": float(high_rounded),
        "verdict": verdict,
    }


def fraction_to_decimal_str(value: Fraction) -> str:
    """Format a terminating rational as a plain exact decimal string."""

    f = Fraction(value)
    if f == 0:
        return "0"
    sign = "-" if f < 0 else ""
    numerator = abs(f.numerator)
    denominator = f.denominator
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        raise MaterialsValidationError(f"{f} is not a terminating decimal")
    places = max(twos, fives)
    scaled = numerator * (10**places) // f.denominator
    digits = str(scaled).rjust(places + 1, "0")
    if places:
        integer_part, frac_part = digits[:-places], digits[-places:].rstrip("0")
        text = integer_part + ("." + frac_part if frac_part else "")
    else:
        text = digits
    return sign + text
