"""Paths relative to this Overleaf project, regardless of the working directory."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
FIGURES = HERE.parent / 'figures'
FIGURES.mkdir(exist_ok=True)

def load(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))
