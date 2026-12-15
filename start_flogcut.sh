#!/bin/sh
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -r requirements.txt; }
[ -f models/birefnet.onnx ] || .venv/bin/python download_model.py
.venv/bin/python serve.py
