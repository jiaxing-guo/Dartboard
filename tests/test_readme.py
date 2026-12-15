import re
import subprocess
import sys
from pathlib import Path

README = Path(__file__).parents[1] / "README.md"


def test_examples_print_what_the_readme_shows() -> None:
    examples = re.findall(
        r"```python\n(.*?)```\n\n```text\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL
    )
    assert len(examples) == 2
    # Later examples use the variables of earlier ones.
    script = "".join(code for code, _ in examples)
    printed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, check=True, text=True
    )
    assert printed.stdout == "".join(output for _, output in examples)
