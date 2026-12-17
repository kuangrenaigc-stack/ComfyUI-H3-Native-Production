"""Build the production Pika time grid with the installed native cache builder."""
from pathlib import Path
import runpy
import sys
from pika.pika_hook import install

install()
ROOT = Path('/opt/h3/runtime')
sys.path.insert(0, str(ROOT / 'source/tools/cache_minimax_h3_adaln'))
runpy.run_path(str(ROOT / 'source/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py'),
               run_name='__main__')
