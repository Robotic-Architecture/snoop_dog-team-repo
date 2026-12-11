"""Simulation-only ROS 2 state publisher. No serial port or action input."""
import numpy as np
import signal
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, Imu
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

from simulation.snoop_env import SnoopEnv
from simulation.build_model import NOMINAL, ROOT
from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS


class StateBridge(Node):
    def __init__(self):
        super().__init__('state_bridge')
        self.env=SnoopEnv(task='stand',randomize=False)
        self.env.reset(seed=0)
        # The model generator uses these same robot-specific offsets.
        cal=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())
        self.qref=np.asarray(SIGNS)*(np.asarray(NOMINAL)-np.asarray(cal['zero_ticks']))*RADIANS_PER_TICK
        self.passive_names=[f'passive_{leg}_{part}' for leg in range(4) for part in ('rod','shank')]
        passive_ids=[self.env.model.joint(name).id for name in self.passive_names]
        self.passive_q=[self.env.model.jnt_qposadr[i] for i in passive_ids]
        self.passive_v=[self.env.model.jnt_dofadr[i] for i in passive_ids]
        self.joints=self.create_publisher(JointState,'joint_states',qos_profile_sensor_data)
        self.imu=self.create_publisher(Imu,'imu/data_raw',qos_profile_sensor_data)
        self.diag=self.create_publisher(DiagnosticArray,'diagnostics',10)
        self.timer=self.create_timer(.05,self.tick)
        self.get_logger().warning('Simulation only: provisional model; no hardware driver or arm path')

    def tick(self):
        _,_,terminated,truncated,_=self.env.step(np.zeros(12,dtype=np.float32))
        if terminated or truncated:self.env.reset()
        stamp=self.get_clock().now().to_msg()
        joint=JointState();joint.header.stamp=stamp
        joint.name=[f'motor_{i}' for i in range(12)]+self.passive_names
        joint.position=(self.qref+self.env.data.qpos[self.env.qaddr]).tolist()+self.env.data.qpos[self.passive_q].tolist()
        joint.velocity=self.env.data.qvel[self.env.vaddr].tolist()+self.env.data.qvel[self.passive_v].tolist()
        self.joints.publish(joint)
        imu=Imu();imu.header.stamp=stamp
        namespace=self.get_namespace().strip('/')
        imu.header.frame_id=f'{namespace}/base_link' if namespace else 'base_link'
        imu.orientation_covariance[0]=-1.
        gyro=self.env.data.sensor('gyro').data;acc=self.env.data.sensor('accelerometer').data
        imu.angular_velocity.x,imu.angular_velocity.y,imu.angular_velocity.z=map(float,gyro)
        imu.linear_acceleration.x,imu.linear_acceleration.y,imu.linear_acceleration.z=map(float,acc)
        self.imu.publish(imu)
        array=DiagnosticArray();array.header.stamp=stamp
        status=DiagnosticStatus();status.level=DiagnosticStatus.WARN
        status.name='snoop/simulation';status.message='Provisional simulation; no hardware access'
        status.values=[KeyValue(key='backend',value='mujoco'),KeyValue(key='model_validated',value='false')]
        array.status=[status];self.diag.publish(array)

    def destroy_node(self):
        self.env.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args);node=StateBridge()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        # A launcher may deliver a second SIGINT while cleanup is running.
        old_handler=signal.signal(signal.SIGINT,signal.SIG_IGN)
        try:node.destroy_node();rclpy.try_shutdown()
        finally:signal.signal(signal.SIGINT,old_handler)


if __name__=='__main__':main()
