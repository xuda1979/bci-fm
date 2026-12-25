#!/bin/bash
# Build Chinese paper PDF from docs/paper_zh.md
#   ./build.sh   -> docs/latex/paper_zh.pdf + docs/paper_zh.pdf
set -euo pipefail
cd "$(dirname "$0")"

# stage figures next to the tex so relative includegraphics paths resolve
mkdir -p figures
cp -f ../figures/*.png figures/ 2>/dev/null || true

pandoc ../paper_zh.md \
  -o paper_zh.tex \
  --from gfm --to latex --standalone \
  -V documentclass=ctexart \
  -V CJKmainfont="Songti SC" \
  -V CJKsansfont="PingFang SC" \
  -V geometry:margin=2.5cm \
  -V fontsize=11pt \
  -V lang=zh-CN

# lmroman lacks these glyphs; map them to math equivalents
python3 - <<'PY'
s=open('paper_zh.tex',encoding='utf-8').read()
s=s.replace('\u2248','\\ensuremath{\\approx}')
s=s.replace('\u2264','\\ensuremath{\\leq}')
s=s.replace('\u2273','\\ensuremath{\\gtrsim}')
s=s.replace('\u2265','\\ensuremath{\\geq}')
s=s.replace('\u2194','\\ensuremath{\\leftrightarrow}')
s=s.replace('\u03b8','\\ensuremath{\\theta}')
s=s.replace('\u03b1','\\ensuremath{\\alpha}')
s=s.replace('\u03b2','\\ensuremath{\\beta}')
s=s.replace('\u03b3','\\ensuremath{\\gamma}')
s=s.replace('\u03b4','\\ensuremath{\\delta}')
s=s.replace('\u03b5','\\texorpdfstring{\\ensuremath{\\epsilon}}{e}')
open('paper_zh.tex','w',encoding='utf-8').write(s)
PY

xelatex -interaction=nonstopmode -halt-on-error paper_zh.tex > build.log 2>&1
xelatex -interaction=nonstopmode -halt-on-error paper_zh.tex > build.log 2>&1

missing=$(grep -c "Missing character" build.log || true)
echo "pages: $(grep -o 'Output written on paper_zh.pdf ([0-9]* pages' build.log | tail -1)"
echo "missing glyphs: $missing"
cp paper_zh.pdf ../paper_zh.pdf
ls -la paper_zh.pdf ../paper_zh.pdf
