"""Simulation-only stock gait controller; sends 12 Gazebo joint positions."""
import time
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState
from actuator_msgs.msg import Actuators
from std_msgs.msg import Float64
from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL, ROOT, SERVO_NO_LOAD_RAD_S
from simulation.stock_gait import targets
import yaml


class QuadrupedController(Node):
    def __init__(self):
        super().__init__('quadruped_controller')
        # Provisional timing: the actual firmware cycle includes bus and
        # computation delays and has not yet been measured on the robot.
        self.declare_parameter('gait_period', .4)
        self.declare_parameter('stride_reference_speed', .1)
        self.declare_parameter('transition_seconds', .1)
        self.declare_parameter('target_speed_rad_s', SERVO_NO_LOAD_RAD_S)
        self.zero=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())['zero_ticks']
        self.qref=np.asarray(SIGNS)*(np.asarray(NOMINAL)-self.zero)*RADIANS_PER_TICK
        self.motor_publishers=[self.create_publisher(Float64,f'/snoop/motor_{i}/cmd_pos',10) for i in range(12)]
        self.motor_targets=self.create_publisher(Actuators,'/snoop/motor_targets',10)
        self.states=self.create_publisher(JointState,'/snoop/joint_states',10)
        self.create_subscription(Twist,'/snoop/cmd_vel',self.command,10)
        self.create_subscription(JointState,'/snoop/gazebo_joint_states',self.state,10)
        self.forward=self.turn=0;self.amplitude=0.;self.last_command=0.;self.phase_start=0.
        self.last_targets=np.zeros(12);self.last_sim_time=None
        self.create_timer(.005,self.tick)
        self.get_logger().warning('Simulation only: provisional quadruped dynamics, not the physical robot')

    def command(self,msg):
        forward=int(msg.linear.x>.02)-int(msg.linear.x<-.02)
        turn=int(msg.angular.z>.05)-int(msg.angular.z<-.05)
        # BodyCtrl uses opposite sign for its turn convention.
        turn=-turn
        if (forward,turn)!=(self.forward,self.turn):self.phase_start=self.get_clock().now().nanoseconds*1e-9
        self.forward,self.turn=forward,turn
        reference=float(self.get_parameter('stride_reference_speed').value)
        self.amplitude=min(1.,max(abs(msg.linear.x)/max(.01,reference),abs(msg.angular.z))) if (forward or turn) else 0.
        self.last_command=time.monotonic()

    def state(self,msg):
        out=JointState();out.header=msg.header
        for i,name in enumerate(msg.name):
            name=name.split('::')[-1]
            if not (name.startswith('motor_') or name.startswith('passive_')):continue
            out.name.append(name)
            offset=self.qref[int(name.split('_')[1])] if name.startswith('motor_') else 0.
            out.position.append(msg.position[i]+offset)
        if out.name:self.states.publish(out)

    def tick(self):
        sim_time=self.get_clock().now().nanoseconds*1e-9
        if time.monotonic()-self.last_command>.5:self.forward=self.turn=0
        if self.forward or self.turn:
            elapsed=max(0.,sim_time-self.phase_start)
            period=float(self.get_parameter('gait_period').value)
            phase=(elapsed/max(.1,period))%1.
            ticks=np.asarray(targets(phase,self.forward,self.turn,self.zero))
            values=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK
            transition=float(self.get_parameter('transition_seconds').value)
            values*=self.amplitude*min(1.,elapsed/max(.001,transition))
        else: values=np.zeros(12)
        dt=.005 if self.last_sim_time is None else min(.1,max(0.,sim_time-self.last_sim_time))
        speed=max(.01,float(self.get_parameter('target_speed_rad_s').value))
        values=np.clip(values,self.last_targets-speed*dt,self.last_targets+speed*dt)
        self.last_targets=values;self.last_sim_time=sim_time
        batch=Actuators();batch.header.stamp=self.get_clock().now().to_msg()
        batch.position=[float(value) for value in values];self.motor_targets.publish(batch)
        # Individual ROS topics are diagnostic only; Gazebo receives the batch.
        for publisher,value in zip(self.motor_publishers,values):
            msg=Float64();msg.data=float(value);publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args);node=QuadrupedController()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.destroy_node();rclpy.try_shutdown()
