import numpy as np
import pandas as pd
import pytest

from src.results.frames import as_float, as_frame, as_series

DF = pd.DataFrame({"a": [1.0, 2.0], "b": [3, 4]}, index=["x", "y"])


def test_as_frame_and_as_series_pass_through_the_right_type() -> None:
    assert as_frame(DF) is DF
    row = as_series(DF.loc["x"])
    assert row.to_dict() == {"a": 1.0, "b": 3.0}


@pytest.mark.parametrize(("helper", "obj"), [(as_frame, DF["a"]), (as_series, DF), (as_series, 1.0)])
def test_wrong_pandas_type_raises(helper, obj) -> None:
    with pytest.raises(TypeError):
        helper(obj)


def test_as_float_accepts_python_and_numpy_numbers() -> None:
    assert as_float(DF.at["y", "b"]) == 4.0
    assert as_float(np.float32(0.5)) == 0.5
    assert as_float(3) == 3.0


@pytest.mark.parametrize("obj", ["1.0", None, 1 + 2j, pd.Timestamp("2026-01-01")])
def test_as_float_rejects_non_real_numbers(obj: object) -> None:
    with pytest.raises(TypeError):
        as_float(obj)
