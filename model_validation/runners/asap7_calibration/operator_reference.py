"""Bit-exact rational reference models for the ASAP7 arithmetic RTL probes."""

from __future__ import annotations

from fractions import Fraction

BF16_QNAN = 0x7FC0


def pow2(exponent: int) -> Fraction:
    return Fraction(1 << exponent, 1) if exponent >= 0 else Fraction(1, 1 << -exponent)


def round_rne(value: Fraction) -> int:
    quotient, remainder = divmod(value.numerator, value.denominator)
    twice = 2 * remainder
    if twice > value.denominator or (twice == value.denominator and quotient & 1):
        quotient += 1
    return quotient


def fp8_e4m3_value(bits: int) -> Fraction | None:
    """Return a finite E4M3FN value; None denotes the E4M3FN NaN encoding."""
    bits &= 0xFF
    exponent = (bits >> 3) & 0xF
    fraction = bits & 0x7
    if exponent == 0xF and fraction == 0x7:
        return None
    significand = (8 if exponent else 0) + fraction
    power = exponent - 10 if exponent else -9
    value = significand * pow2(power)
    return -value if bits & 0x80 else value


def bf16_value(bits: int) -> Fraction:
    bits &= 0xFFFF
    exponent = (bits >> 7) & 0xFF
    if exponent == 0xFF:
        raise ValueError("bf16_value accepts finite inputs only")
    significand = (128 if exponent else 0) + (bits & 0x7F)
    effective_exponent = exponent if exponent else 1
    value = significand * pow2(effective_exponent - 134)
    return -value if bits & 0x8000 else value


def bf16_from_value(value: Fraction) -> int:
    """Round an exact finite rational to BF16 using RNE."""
    if value == 0:
        return 0
    sign = 0x8000 if value < 0 else 0
    magnitude = abs(value)
    exponent = 0
    while magnitude >= pow2(exponent + 1):
        exponent += 1
    while magnitude < pow2(exponent):
        exponent -= 1

    if exponent >= -126:
        rounded = round_rne(magnitude * pow2(7 - exponent))
        if rounded == 256:
            rounded = 128
            exponent += 1
        if exponent >= 128:
            return sign | 0x7F80
        return sign | ((exponent + 127) << 7) | (rounded - 128)

    rounded = round_rne(magnitude * pow2(133))
    if rounded == 0:
        return sign
    if rounded >= 128:
        return sign | (1 << 7)
    return sign | rounded


def fp8_mul_reference(a: int, b: int) -> int:
    value_a = fp8_e4m3_value(a)
    value_b = fp8_e4m3_value(b)
    if value_a is None or value_b is None:
        return BF16_QNAN
    if value_a == 0 or value_b == 0:
        return ((a ^ b) & 0x80) << 8
    return bf16_from_value(value_a * value_b)


def dtree64_reference(a_values: list[int], b_values: list[int]) -> int:
    """Model the 64 FP8 products and fixed six-level BF16 reduction tree."""
    if len(a_values) != 64 or len(b_values) != 64:
        raise ValueError("D-tree64 requires exactly 64 pairs of FP8 inputs")
    level = [fp8_mul_reference(a, b) for a, b in zip(a_values, b_values)]
    while len(level) > 1:
        level = [bf16_add_reference(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def _is_nan(bits: int) -> bool:
    return (bits & 0x7F80) == 0x7F80 and (bits & 0x7F) != 0


def _is_inf(bits: int) -> bool:
    return (bits & 0x7FFF) == 0x7F80


def _is_zero(bits: int) -> bool:
    return (bits & 0x7FFF) == 0


def bf16_add_reference(a: int, b: int) -> int:
    if _is_nan(a) or _is_nan(b):
        return BF16_QNAN
    if _is_inf(a) and _is_inf(b) and ((a ^ b) & 0x8000):
        return BF16_QNAN
    if _is_inf(a):
        return a
    if _is_inf(b):
        return b
    if _is_zero(a) and _is_zero(b):
        return (a & b) & 0x8000
    if _is_zero(a):
        return b
    if _is_zero(b):
        return a
    return bf16_from_value(bf16_value(a) + bf16_value(b))


def bf16_div_reference(a: int, b: int) -> int:
    sign = (a ^ b) & 0x8000
    if _is_nan(a) or _is_nan(b) or (_is_inf(a) and _is_inf(b)) or (_is_zero(a) and _is_zero(b)):
        return BF16_QNAN
    if _is_inf(a):
        return sign | 0x7F80
    if _is_inf(b) or _is_zero(a):
        return sign
    if _is_zero(b):
        return sign | 0x7F80
    return bf16_from_value(bf16_value(a) / bf16_value(b))


def bf16_mul_reference(a: int, b: int) -> int:
    sign = (a ^ b) & 0x8000
    if _is_nan(a) or _is_nan(b) or (_is_inf(a) and _is_zero(b)) or (_is_inf(b) and _is_zero(a)):
        return BF16_QNAN
    if _is_inf(a) or _is_inf(b):
        return sign | 0x7F80
    if _is_zero(a) or _is_zero(b):
        return sign
    return bf16_from_value(bf16_value(a) * bf16_value(b))


def bf16_max_reference(a: int, b: int) -> int:
    if _is_nan(a) or _is_nan(b):
        return BF16_QNAN
    if _is_zero(a) and _is_zero(b):
        return 0 if (a & b) & 0x8000 == 0 else 0x8000
    value_a = bf16_value(a)
    value_b = bf16_value(b)
    return a if value_a >= value_b else b
