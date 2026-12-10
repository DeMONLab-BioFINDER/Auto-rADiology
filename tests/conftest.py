import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # `import src...` / `import tests...` from anywhere


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true",
                     help="Save this run's pipeline outputs as the new expected results (tests/golden/). "
                          "Only after a change that is MEANT to change results - say what changed in the commit.")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the whole pipeline on fake data (a few minutes)")


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    """The Snakemake experiment on fake data, run once per test session (tests/pipeline.py)."""
    from tests.pipeline import run_pipeline
    return run_pipeline(tmp_path_factory.mktemp("project"))


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory):
    """Just the fake data folder (no training), for the fast tests."""
    from tests.fake_data import make_fake_project
    return make_fake_project(tmp_path_factory.mktemp("fake"))
