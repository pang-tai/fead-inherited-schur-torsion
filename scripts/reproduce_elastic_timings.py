import os
from pathlib import Path
import elastic_timing
root=Path(__file__).resolve().parent.parent
elastic_timing.fe.OUT=Path(os.environ.get('FEAD_OUTPUT',root/'new_results'))
elastic_timing.fe.OUT.mkdir(parents=True,exist_ok=True)
elastic_timing.main()
