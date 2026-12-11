"""Export RMA student ONNX from trusted local teacher and history encoder."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch

from training.rma_components import HistoryEncoder, PrivilegedEnv, StudentActor
from training.run_inputs import checkpoint_config, digest


def export_student(student, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    path=output/'rma_actor.onnx';student.eval()
    torch.onnx.export(student,(torch.zeros(1,45),torch.zeros(1,10,57)),str(path),
                      input_names=['observation','history'],output_names=['action'],
                      dynamic_axes={'observation':{0:'batch'},'history':{0:'batch'},'action':{0:'batch'}},
                      opset_version=17,dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    rng=np.random.default_rng(42);obs=rng.normal(size=(8,45)).astype(np.float32)
    hist=rng.normal(size=(8,10,57)).astype(np.float32)
    with torch.inference_mode():expected=student(torch.from_numpy(obs),torch.from_numpy(hist)).numpy()
    actual=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).run(None,{'observation':obs,'history':hist})[0]
    error=float(np.max(np.abs(expected-actual)))
    if error>1e-5 or not np.isfinite(actual).all():raise ValueError(f'ONNX parity failed: {error}')
    meta={'schema_version':1,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
          'observation_dim':45,'history_shape':[10,57],'action_dim':12,'dtype':'float32',
          'history_convention':'observation plus previous applied action, oldest first; zero on reset',
          'model_status':'provisional; hardware deployment forbidden','max_abs_onnx_error':error}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


def main():
    from stable_baselines3 import PPO
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher',type=Path,required=True,help='trusted local SB3 checkpoint')
    p.add_argument('--encoder',type=Path,required=True,help='trusted local history encoder state')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not a.teacher.is_file() or not a.encoder.is_file():p.error('teacher or encoder file not found')
    expected=checkpoint_config(a.encoder).get('teacher_sha256')
    if expected and digest(a.teacher)!=expected:p.error('teacher does not match the adaptation run')
    env=PrivilegedEnv()
    try:
        teacher=PPO.load(a.teacher,env=env,device='cpu')
        encoder=HistoryEncoder();encoder.load_state_dict(torch.load(a.encoder,map_location='cpu',weights_only=True))
        print(json.dumps(export_student(StudentActor(teacher.policy,encoder),a.output),indent=2))
    finally:env.close()


if __name__=='__main__':main()
