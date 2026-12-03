import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_examples_page_is_current():
    script = ROOT / "scripts" / "make_examples.py"
    done = subprocess.run(
        [sys.executable, str(script), "--check"], capture_output=True, text=True, cwd=ROOT
    )
    assert done.returncode == 0, done.stderr


def test_examples_page_states_what_the_runs_show():
    text = (ROOT / "docs" / "examples.md").read_text(encoding="utf-8")
    gate_text, gate_md = text.split("## `rebill gate`")[1].split("--format markdown`")
    assert "FAIL" in gate_text and "$ echo $?\n1" in gate_text
    assert "PASS" in gate_md and "$ echo $?\n0" in gate_md
    # the prose quotes the interval's low end; keep it in step with the output
    assert "(+5.8%)" in gate_text and "interval +5.8% to" in gate_md
