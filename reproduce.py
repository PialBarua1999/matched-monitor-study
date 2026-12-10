"""Rebuild all numerical summaries from archived data and activations."""
import subprocess
import sys
from pathlib import Path
base=Path(__file__).resolve().parent
for script in ('analyze.py','text_baseline.py','generation_analysis.py','figure.py','verify.py'):
    subprocess.run([sys.executable,str(base/script)],check=True,cwd=base)
