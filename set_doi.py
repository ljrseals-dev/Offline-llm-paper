#!/usr/bin/env python3
"""Usage: python3 set_doi.py 10.5281/zenodo.1234567   (then run: sh build.sh)"""
import pathlib, re, sys

if len(sys.argv) != 2 or not re.fullmatch(r"10\.\d{4,9}/[A-Za-z0-9._\-/]+", sys.argv[1]):
    sys.exit(__doc__)
doi, root = sys.argv[1], pathlib.Path(__file__).parent
for name in ("paper/paper.md", "README.md", "CITATION.cff"):
    p = root / name
    text = p.read_text(encoding="utf-8")
    old = re.search(r"DOI_VALUE: (\S+)", (root / ".doi").read_text()).group(1)
    p.write_text(text.replace(old, doi), encoding="utf-8")
(root / ".doi").write_text(f"DOI_VALUE: {doi}\n")
print("DOI set:", doi)
