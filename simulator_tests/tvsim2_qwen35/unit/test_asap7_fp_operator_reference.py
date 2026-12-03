from fractions import Fraction

from model_validation.runners.asap7_calibration.operator_reference import (
    bf16_add_reference,
    bf16_div_reference,
    bf16_from_value,
    bf16_value,
    fp8_mul_reference,
)


def test_fp8_multiplication_is_exact_bf16():
    assert fp8_mul_reference(0x38, 0x38) == 0x3F80  # 1.0 * 1.0
    assert fp8_mul_reference(0x38, 0xB8) == 0xBF80  # 1.0 * -1.0
    assert fp8_mul_reference(0x01, 0x01) == 0x3680  # 2^-9 * 2^-9 = 2^-18
    assert fp8_mul_reference(0x7F, 0x38) == 0x7FC0
    assert fp8_mul_reference(0x80, 0x38) == 0x8000


def test_bf16_reference_specials_and_basic_operations():
    assert bf16_add_reference(0x3F80, 0x3F80) == 0x4000
    assert bf16_add_reference(0x3F80, 0xBF80) == 0
    assert bf16_add_reference(0x0000, 0x8000) == 0
    assert bf16_add_reference(0x8000, 0x8000) == 0x8000
    assert bf16_add_reference(0x7F80, 0xFF80) == 0x7FC0
    assert bf16_div_reference(0x3F80, 0x4000) == 0x3F00
    assert bf16_div_reference(0x3F80, 0x0000) == 0x7F80
    assert bf16_div_reference(0x0000, 0x0000) == 0x7FC0


def test_bf16_finite_round_trip():
    for bits in range(0x10000):
        if bits & 0x7F80 == 0x7F80:
            continue
        expected = 0 if bits == 0x8000 else bits  # zero sign is handled by each operator
        assert bf16_from_value(bf16_value(bits)) == expected


def test_bf16_rne_tie():
    assert bf16_from_value(Fraction(257, 256)) == 0x3F80


def test_bf16_multiply_and_max_reference():
    from model_validation.runners.asap7_calibration.operator_reference import (
        bf16_max_reference,
        bf16_mul_reference,
    )
    assert bf16_mul_reference(0x3F80, 0x4000) == 0x4000
    assert bf16_mul_reference(0x3F80, 0xBF80) == 0xBF80
    assert bf16_mul_reference(0x7F80, 0x0000) == 0x7FC0
    assert bf16_max_reference(0x3F80, 0x4000) == 0x4000
    assert bf16_max_reference(0xBF80, 0x4000) == 0x4000
    assert bf16_max_reference(0x0000, 0x8000) == 0
