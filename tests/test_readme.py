import re
import subprocess
import sys
from pathlib import Path

README = Path(__file__).parents[1] / "README.md"


def test_quick_start_prints_what_the_readme_shows() -> None:
    text = README.read_text()
    code = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    output = re.search(r"```text\n(.*?)```", text, re.DOTALL)
    assert code and output
    found = subprocess.run(
        [sys.executable, "-c", code[1]], capture_output=True, check=True, text=True
    )
    assert found.stdout == output[1]
