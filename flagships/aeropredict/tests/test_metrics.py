import math

import pytest

from aeropredict.metrics import all_metrics, bias, mae, nasa_score, rmse


def test_basic_errors():
    assert rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))
    assert mae([0, 0], [3, -4]) == 3.5
    assert bias([10, 10], [12, 14]) == 3


def test_nasa_score_penalises_late_predictions_more():
    # Late by 10 cycles costs e - 1; early by 13 cycles costs the same.
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)
    assert nasa_score([50], [60]) > nasa_score([50], [40])
    assert nasa_score([50], [50]) == 0


@pytest.mark.parametrize("truth,pred", [([1, 2], [1]), ([], []), ([1], [float("nan")])])
def test_invalid_inputs_raise(truth, pred):
    with pytest.raises(ValueError):
        all_metrics(truth, pred)
