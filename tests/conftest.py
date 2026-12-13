import sys
from pathlib import Path

# Make scripts/, src/ and app.py importable without installing the project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
