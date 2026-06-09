#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

.venv/bin/python -m compileall lab streamlit_labeler.py
.venv/bin/python -m streamlit run streamlit_labeler.py
