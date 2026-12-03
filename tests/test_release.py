import re
import sys
from pathlib import Path

import pytest

import rebill

ROOT = Path(__file__).resolve().parent.parent


def test_version_lives_in_one_place():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in pyproject
    assert not re.search(r"^version\s*=", pyproject, re.M)
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+|rc\d+)?", rebill.__version__)


def test_changelog_has_a_section_for_this_version():
    release = re.sub(r"(\.dev\d+|rc\d+)$", "", rebill.__version__)
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(release)} \(", changelog, re.M)


def test_package_is_marked_typed():
    assert (ROOT / "src" / "rebill" / "py.typed").is_file()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib")
def test_sdist_ships_what_the_tests_and_docs_need():
    import tomllib

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    include = config["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    for path in include:
        assert (ROOT / path).exists(), path
    assert {"src", "tests", "docs", "CHANGELOG.md", "LICENSE"} <= set(include)
