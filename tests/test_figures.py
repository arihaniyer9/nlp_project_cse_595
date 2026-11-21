import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from tf.plots import figures

FIXTURE = Path(__file__).parent / "fixtures" / "mock_results.json"


@pytest.fixture(scope="module")
def results():
    return json.loads(FIXTURE.read_text())


@pytest.mark.parametrize("name", list(figures.FIGURES))
def test_each_figure_renders(results, name):
    fig = figures.FIGURES[name](results)
    assert fig.axes
    plt.close(fig)


def test_render_all(results, tmp_path):
    paths = figures.render_all(results, tmp_path, fmt="png")
    assert len(paths) == len(figures.FIGURES) and all(p.stat().st_size > 0 for p in paths)


def _assert_close(a, b, path="root"):
    """Structural equality with a float tolerance: the last digits of generated floats differ across numpy versions."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert b == pytest.approx(a, rel=1e-6, abs=1e-9), path
    else:
        assert a == b, path


def test_fixture_matches_generator():
    _assert_close(json.loads(FIXTURE.read_text()), json.loads(json.dumps(figures.make_mock_results(seed=0))))
