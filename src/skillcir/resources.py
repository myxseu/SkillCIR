from __future__ import annotations

import sys
from pathlib import Path


def resource_root() -> Path:
    module_path = Path(__file__).resolve()
    candidates = [
        module_path.parents[2],
        module_path.parents[1] / "share" / "skillcir",
        Path(sys.prefix) / "share" / "skillcir",
    ]
    for candidate in candidates:
        if all((candidate / name).is_dir() for name in ("configs", "prompts", "skillbanks")):
            return candidate
    searched = "\n".join(f"  {path}" for path in candidates)
    raise FileNotFoundError(f"SkillCIR resources were not found. Searched:\n{searched}")
