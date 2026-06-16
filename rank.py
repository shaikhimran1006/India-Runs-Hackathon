"""
TalentSync AI - rank.py
Entry point: `python rank.py` generates outputs/submission.csv
"""
import sys
import io

# Force UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from main import run_pipeline

if __name__ == "__main__":
    run_pipeline()
