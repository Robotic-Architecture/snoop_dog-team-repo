import argparse
from pathlib import Path

import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path(
    str(args.model.resolve())
)

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print("=== MODEL ===")
print("Path:", args.model)
print("Total mass:", model.body_mass.sum(), "kg")
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("NQ:", model.nq)
print("NV:", model.nv)
print("Actuators:", model.nu)
print("Equality constraints:", model.neq)
print("Timestep:", model.opt.timestep)

print("\n=== BODIES ===")
for i in range(1, model.nbody):
    print(
        model.body(i).name,
        "mass =", model.body_mass[i],
        "inertia =", model.body_inertia[i],
    )

print("\n=== JOINTS ===")
for i in range(model.njnt):
    print(
        model.joint(i).name,
        "range =", model.jnt_range[i],
        "limited =", bool(model.jnt_limited[i]),
    )

print("\n=== ACTUATORS ===")
for i in range(model.nu):
    print(
        model.actuator(i).name,
        "control range =", model.actuator_ctrlrange[i],
        "force range =", model.actuator_forcerange[i],
    )

print("\n=== SIMULATION STATE ===")
print("Finite qpos:", np.isfinite(data.qpos).all())
print("Finite qvel:", np.isfinite(data.qvel).all())
print("Finite qacc:", np.isfinite(data.qacc).all())
