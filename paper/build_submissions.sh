#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${PAPER_DIR}/.." && pwd)"
DIST_DIR="${PAPER_DIR}/dist"
ARXIV_STAGE="${DIST_DIR}/arxiv_stage"

mkdir -p "${DIST_DIR}"

echo "[1/4] Regenerating programmatic LaTeX tables and vector figures..."
python3 "${PAPER_DIR}/generate_tables_and_figures.py"

cd "${PAPER_DIR}"

echo "[2/4] Compiling double-blind anonymized review PDF (quipu_anonymous_review.pdf)..."
pdflatex -interaction=nonstopmode -jobname=quipu_anonymous "\def\ANONYMOUS{1}\input{main.tex}" >/dev/null
bibtex quipu_anonymous >/dev/null
pdflatex -interaction=nonstopmode -jobname=quipu_anonymous "\def\ANONYMOUS{1}\input{main.tex}" >/dev/null
pdflatex -interaction=nonstopmode -jobname=quipu_anonymous "\def\ANONYMOUS{1}\input{main.tex}" >/dev/null
mv "${PAPER_DIR}/quipu_anonymous.pdf" "${DIST_DIR}/quipu_anonymous_review.pdf"
rm -f "${PAPER_DIR}"/quipu_anonymous.{aux,bbl,blg,log,out}

echo "[3/4] Compiling camera-ready / arXiv preprint PDF (quipu_arxiv_preprint.pdf)..."
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
cp "${PAPER_DIR}/main.pdf" "${DIST_DIR}/quipu_arxiv_preprint.pdf"

echo "[4/4] Packaging self-contained arXiv submission tarball (quipu_arxiv_bundle.tar.gz)..."
rm -rf "${ARXIV_STAGE}"
mkdir -p "${ARXIV_STAGE}"
cp "${PAPER_DIR}/main.tex" "${ARXIV_STAGE}/main.tex"
cp "${PAPER_DIR}/main.bbl" "${ARXIV_STAGE}/main.bbl"
cp "${PAPER_DIR}/generated_tables.tex" "${ARXIV_STAGE}/generated_tables.tex"
cp "${PAPER_DIR}/references.bib" "${ARXIV_STAGE}/references.bib"
tar -czf "${DIST_DIR}/quipu_arxiv_bundle.tar.gz" -C "${ARXIV_STAGE}" .
rm -rf "${ARXIV_STAGE}"

ls -lh "${DIST_DIR}/quipu_arxiv_preprint.pdf" "${DIST_DIR}/quipu_anonymous_review.pdf" "${DIST_DIR}/quipu_arxiv_bundle.tar.gz"
