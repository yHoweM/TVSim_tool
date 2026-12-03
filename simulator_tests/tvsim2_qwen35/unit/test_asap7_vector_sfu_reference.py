from fractions import Fraction

import pytest

from model_validation.runners.asap7_calibration.operator_reference import (
    bf16_from_value,
    bf16_value,
)
from model_validation.runners.asap7_calibration.sfu_model import (
    OP_EXP,
    OP_RECIP,
    OP_RSQRT,
    sfu_reference,
    sfu_true_value,
)


def test_sfu_exp_recip_rsqrt_representative_accuracy():
    cases = (
        (OP_EXP, [-4.0, -1.0, 0.0, 1.0, 16.0]),
        (OP_RECIP, [0.5, 1.0, 1.5, 2.0, 16.0]),
        (OP_RSQRT, [0.25, 1.0, 2.0, 3.0, 4.0, 16.0]),
    )
    for op, values in cases:
        for value in values:
            bits = bf16_from_value(Fraction.from_float(value))
            actual = float(bf16_value(sfu_reference(bits, op)))
            expected = sfu_true_value(bits, op)
            assert actual == pytest.approx(expected, rel=0.02)


def test_sfu_special_values():
    assert sfu_reference(0x7FC0, OP_EXP) == 0x7FC0
    assert sfu_reference(0xFF80, OP_EXP) == 0
    assert sfu_reference(0x7F80, OP_RECIP) == 0
    assert sfu_reference(0x0000, OP_RECIP) == 0x7F80
    assert sfu_reference(0xBF80, OP_RSQRT) == 0x7FC0
    assert sfu_reference(0x8000, OP_RSQRT) == 0xFF80
