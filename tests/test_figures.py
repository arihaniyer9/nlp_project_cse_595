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


def test_fixture_matches_generator():
    assert json.loads(FIXTURE.read_text()) == json.loads(json.dumps(figures.make_mock_results(seed=0)))
