"""Zero-Domain-Hardcoding Test: verifies that core modules contain zero domain-specific terms."""
import re
from pathlib import Path
from config import BASE_DIR

FORBIDDEN_WORDS = ["hr", "leave", "procurement", "ship", "supplier", "salary"]
CORE_DIRS = ["forge", "prompts", "rag", "runner", "tools"]

def test_no_domain_hardcoding():
    """
    Evaluators rule: Any domain hardcoding (HR, leave, procurement, ship, supplier, salary...)
    in forge/, prompts/, rag/, runner/, tools/ is a failure.
    """
    violations = []
    regex = re.compile(r"\b(" + "|".join(FORBIDDEN_WORDS) + r")\b", re.IGNORECASE)

    for dir_name in CORE_DIRS:
        target_dir = BASE_DIR / dir_name
        if not target_dir.exists():
            continue

        for file_path in target_dir.rglob("*"):
            if not file_path.is_file() or file_path.name.endswith(".pyc") or file_path.name.startswith("."):
                continue

            try:
                content = file_path.read_text(encoding="utf-8")
            except Exception:
                continue

            for line_no, line in enumerate(content.splitlines(), start=1):
                match = regex.search(line)
                if match:
                    violations.append(
                        f"{file_path.relative_to(BASE_DIR)}:{line_no} contains forbidden word '{match.group(0)}': {line.strip()}"
                    )

    assert not violations, "Domain hardcoding detected in core pipeline:\n" + "\n".join(violations)

