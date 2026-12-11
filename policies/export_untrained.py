"""Export and verify an untrained actor in a new directory, for simulation only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .actor import ACTION_DIM, OBSERVATION_DIM, Actor


def export(output: Path, seed: int = 0):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    actor = Actor().eval()
    model_path = output / 'actor_untrained.onnx'
    dummy = torch.zeros((1, OBSERVATION_DIM), dtype=torch.float32)
    torch.onnx.export(actor, dummy, str(model_path), input_names=['observation'],
                      output_names=['action'], dynamic_axes={'observation': {0: 'batch'},
                                                              'action': {0: 'batch'}},
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(model_path)))
    rng = np.random.default_rng(seed)
    fixture = rng.normal(size=(64, OBSERVATION_DIM)).astype(np.float32)
    with torch.inference_mode():
        expected = actor(torch.from_numpy(fixture)).numpy()
    session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    actual = session.run(['action'], {'observation': fixture})[0]
    if actual.shape != (64, ACTION_DIM) or not np.isfinite(actual).all():
        raise RuntimeError('invalid ONNX outputs')
    error = float(np.max(np.abs(expected - actual)))
    if error > 1e-5 or np.max(np.abs(actual)) > 1:
        raise RuntimeError(f'ONNX parity or action bound failed: {error}')
    metadata = {
        'schema_version': 1, 'trained': False, 'hardware_deployment_allowed': False,
        'seed': seed, 'sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'input': {'name': 'observation', 'dtype': 'float32', 'shape': ['batch', 45],
                  'fields': ['gyro_body_rad_s:3', 'projected_gravity_body:3',
                             'q_minus_reference_rad:12', 'dq_rad_s:12',
                             'previous_applied_action:12', 'command_vx_vy_wz:3']},
        'output': {'name': 'action', 'dtype': 'float32', 'shape': ['batch', 12], 'range': [-1, 1]},
        'normalization': 'none; provisional contract', 'q_reference': None,
        'action_scale': None, 'control_period_s': None,
        'max_abs_onnx_error': error,
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new directory; never overwrites')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    result = export(args.output, args.seed)
    print(f"ONNX untrained actor: max error {result['max_abs_onnx_error']:.3g}; simulation only")


if __name__ == '__main__':
    main()
