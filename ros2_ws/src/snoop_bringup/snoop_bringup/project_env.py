"""Locate the project modules needed by ROS launch child processes."""
import os
from pathlib import Path


def project_environment():
    configured=os.environ.get('SNOOPDOG_ROOT')
    candidates=[Path(configured).expanduser().resolve()] if configured else list(Path(__file__).resolve().parents)
    for root in candidates:
        if (root/'simulation/snoop_env.py').is_file() and (root/'simulation/observations.py').is_file():
            old=os.environ.get('PYTHONPATH','')
            return {'PYTHONPATH':str(root)+(os.pathsep+old if old else '')}
    raise RuntimeError('SnoopDog project files not found; set SNOOPDOG_ROOT to the project directory')
