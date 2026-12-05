import os

EXCLUDED_DIRS = {
    ".git",
    ".spyproject",
    "__pycache__",
    ".ipynb_checkpoints",
    "env",
    ".venv",
    "build",
    "dist",
    "nbody.egg-info",
}

with open("codebase.txt", "w", encoding="utf-8") as out:
    for root, dirs, files in os.walk("."):
        dirs[:] = [
            d for d in dirs
            if d not in EXCLUDED_DIRS and not d.startswith(".") and not d.endswith(".egg-info")
        ]
        dirs.sort()

        for file in sorted(files):
            if file.endswith(".py") and file != "_bundle.py":
                rel_path = os.path.relpath(os.path.join(root, file), ".").replace("\\", "/")
                out.write(f"\n{'=' * 60}\n# FILE: {rel_path}\n{'=' * 60}\n\n")
                with open(os.path.join(root, file), "r", encoding="utf-8") as src:
                    out.write(src.read() + "\n")
