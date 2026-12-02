"""Entry point for final paired-current-C figures, with partial-data guard."""
from pathlib import Path
import runpy
if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[2]/'analysis/packing-current-c-rows/plot.py'),run_name='__main__')
