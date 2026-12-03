import pytest

from model_validation.runners.asap7_calibration.operator_reference import dtree64_reference


def test_dtree64_all_ones_and_cancellation():
    assert dtree64_reference([0x38] * 64, [0x38] * 64) == 0x4280
    alternating = [0x38 if i % 2 == 0 else 0xB8 for i in range(64)]
    assert dtree64_reference(alternating, [0x38] * 64) == 0


def test_dtree64_special_values_and_input_contract():
    assert dtree64_reference([0x7F] + [0x38] * 63, [0x38] * 64) == 0x7FC0
    assert dtree64_reference([0x80] * 64, [0x38] * 64) == 0x8000
    with pytest.raises(ValueError):
        dtree64_reference([0x38] * 63, [0x38] * 63)
