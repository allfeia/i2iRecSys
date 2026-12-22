from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
CLEAN = ROOT / 'data/processed'
SPLITS = ROOT / 'data/splits'
CANDIDATES = ROOT / 'data/candidates'
FEATURES = ROOT / 'data/features'
FEATURE_REPORTS = ROOT / 'results/features'
EVALUATION = ROOT / 'results/evaluation'
RRF = ROOT / 'results/rrf'
