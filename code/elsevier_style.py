"""Convert JFM-style cross-references (section signs, lower-case figure/table) to Elsevier style."""
import re, sys
from pathlib import Path
RULES = [
    (r"\\S\\S\\ref\{", r"Sections~\\ref{"), (r"\\S\\ref\{", r"Section~\\ref{"),
    (r"supplement \\S S(\d+)", r"supplementary Section~S\1"), (r"supplement section S(\d+)", r"supplementary Section~S\1"),
    (r"\\S S(\d+)", r"Section~S\1"), (r"\\S\\S(\d)", r"Sections~\1"), (r"\\S(\d+(?:\.\d+)*)", r"Section~\1"), (r"\\S~", r"Section~"),
    (r"supplement figure~S", r"supplementary Fig.~S"), (r"\bfigures~", r"Figs.~"), (r"\bfigure~", r"Fig.~"),
    (r"supplement table~S", r"supplementary Table~S"), (r"\btables~", r"Tables~"), (r"\btable~", r"Table~"),
    (r"[Aa]ppendix~\\ref\{", r"\\ref{"), (r"\bappendix~", r"Appendix~"),
]
def convert(t):
    for a, b in RULES: t = re.sub(a, b, t)
    return t
if __name__ == "__main__":
    for f in sys.argv[1:]:
        p = Path(f); s = p.read_text(); n = convert(s)
        if n != s: p.write_text(n); print("converted", f)
