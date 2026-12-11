"""Preserve simulation inputs alongside a run, without modifying calibration."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import yaml

from simulation.build_model import ROOT

DEFAULTS={'model_path':ROOT/'assets/robots/snoop/snoop.xml',
          'servo_path':ROOT/'calibration/servos.yaml',
          'imu_path':ROOT/'calibration/imu.yaml'}
NAMES={'model_path':'snoop.xml','servo_path':'servos.yaml','imu_path':'imu.yaml'}
CODE=('simulation/snoop_env.py','simulation/build_model.py','simulation/sensor_noise.py','simulation/servo_model.py',
      'simulation/planar_workspace.py',
      'simulation/geometry.py','simulation/telemetry.py','simulation/orientation.py','simulation/observations.py',
      'simulation/walk_reward.py',
      'simulation/trot_residual.py','simulation/stock_gait.py',
      'training/train_ppo.py','training/evaluate_omni.py','training/evaluate_ppo.py','training/benchmark_omni.py',
      'training/compare_checkpoints.py',
      'training/render_omni_review.py',
      'training/prepare_omni_v3.py',
      'policies/export_sb3.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def software_versions():
    versions={'python':sys.version.split()[0]}
    for package in ('mujoco','torch','stable-baselines3','gymnasium','numpy'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    return versions


def checkpoint_config(checkpoint):
    """Read configuration beside final/teacher or checkpoints/<name>.zip."""
    parent=Path(checkpoint).parent
    if parent.name=='checkpoints':parent=parent.parent
    path=parent/'config.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def checkpoint_inputs(checkpoint):
    """Find inputs for final.zip or checkpoints/<name>.zip; verify hashes."""
    checkpoint=Path(checkpoint)
    for parent in (checkpoint.parent,checkpoint.parent.parent):
        directory=parent/'inputs'
        if not directory.exists():continue
        manifest=json.loads((directory/'manifest.json').read_text())
        paths={key:directory/name for key,name in NAMES.items()}
        for key,path in paths.items():
            if digest(path)!=manifest['files'][key]:
                raise ValueError(f'run input hash mismatch: {path}')
        changed=[name for name,expected in manifest['code'].items()
                 if not (ROOT/name).is_file() or digest(ROOT/name)!=expected]
        return paths,changed
    return None,[]


def snapshot_inputs(output, checkpoint=None, use_current_model=False):
    """Copy trusted inputs from checkpoint's run or from current workspace."""
    previous,changed=checkpoint_inputs(checkpoint) if checkpoint else (None,[])
    source=dict(previous or DEFAULTS)
    if previous and use_current_model:
        old=yaml.safe_load(previous['servo_path'].read_text())
        current=yaml.safe_load(DEFAULTS['servo_path'].read_text())
        if any(old[key]!=current[key] for key in ('zero_ticks','directions','joint_ids')):
            raise ValueError('current model calibration differs from checkpoint calibration')
        source['model_path']=DEFAULTS['model_path']
    directory=Path(output)/'inputs';directory.mkdir()
    paths={key:directory/name for key,name in NAMES.items()}
    for key,path in paths.items():shutil.copyfile(source[key],path)
    manifest={'files':{key:digest(path) for key,path in paths.items()},
              'code':{name:digest(ROOT/name) for name in CODE},
              'software':software_versions(),
              'source_checkpoint':str(Path(checkpoint).resolve()) if checkpoint else None,
              'use_current_model':bool(use_current_model),
              'changed_since_source':changed}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return paths
