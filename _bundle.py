import glob

with open("codebase.txt", "w", encoding="utf-8") as out:
    for path in sorted(glob.glob("*.py")):
        if path == "_bundle.py":
            continue
        out.write(f"\n{'='*60}\n# FILE: {path}\n{'='*60}\n\n")
        with open(path, "r", encoding="utf-8") as src:
            out.write(src.read() + "\n")
