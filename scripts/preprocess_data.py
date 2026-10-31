"""Clean existing local tables and generate Week 6 reports; no downloads."""

from positional_adaptability.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main("preprocess"))
