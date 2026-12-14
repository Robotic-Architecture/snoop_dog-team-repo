"""Launch the arena headlessly, detect ArUco, and move only the simulated proxy."""
import os
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from rosgraph_msgs.msg import Clock


def marker_width(image):
    raw=np.frombuffer(image.data,dtype=np.uint8).reshape(image.height,image.step)
    rgb=raw[:,:image.width*3].reshape(image.height,image.width,3)
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners,ids,_=detector.detectMarkers(rgb)
    if ids is None: return None
    points=corners[0].reshape(4,2)
    return float(np.linalg.norm(points[1]-points[0]))


def visible_ids(image):
    raw=np.frombuffer(image.data,dtype=np.uint8).reshape(image.height,image.step)
    rgb=raw[:,:image.width*3].reshape(image.height,image.width,3)
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    _,ids,_=detector.detectMarkers(rgb)
    return set() if ids is None else set(ids.flatten().tolist())


def main():
    os.environ['GZ_PARTITION']=f'snoop_arena_test_{os.getpid()}'
    os.environ['ROS_DOMAIN_ID']='137'
    os.environ['ROS_LOCALHOST_ONLY']='1'
    with tempfile.TemporaryFile(mode='w+') as log:
        launch=subprocess.Popen([sys.executable,'/opt/ros/jazzy/bin/ros2','launch','snoop_bringup','arena.launch.py','headless:=true'],
                                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
        rclpy.init();node=Node('arena_smoke_test');data={}
        node.create_subscription(Image,'/snoop/camera/image',lambda msg:data.update(image=msg),10)
        node.create_subscription(Odometry,'/model/snoop/odometry',lambda msg:data.update(odom=msg),10)
        node.create_subscription(JointState,'/snoop/joint_states',lambda msg:data.update(joints=msg),10)
        node.create_subscription(Clock,'/clock',lambda msg:data.update(sim_time=msg.clock.sec+msg.clock.nanosec*1e-9),10)
        publisher=node.create_publisher(Twist,'/snoop/cmd_vel',10)
        try:
            deadline=time.monotonic()+35
            while time.monotonic()<deadline and (not {'image','odom','joints','sim_time'}<=data.keys() or marker_width(data['image']) is None):
                if launch.poll() is not None: raise RuntimeError('Gazebo launch exited')
                rclpy.spin_once(node,timeout_sec=.1)
            assert {'image','odom','joints','sim_time'}<=data.keys(),f'missing topics: {data.keys()}'
            image=data['image'];assert (image.width,image.height,image.encoding)==(640,480,'rgb8')
            before_width=marker_width(image);assert before_width is not None,'no marker detected'
            assert len(data['joints'].name)==20
            initial=data['odom'].pose.pose
            before=(initial.position.x, initial.position.y)
            q=initial.orientation
            yaw=np.arctan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            assert data['odom'].pose.pose.position.z>.08,'robot did not stand at rest'
            move=Twist();move.linear.x=.1;start=time.monotonic();sim_start=data['sim_time'];angles=[];heights=[]
            while time.monotonic()-start<35 and data['sim_time']-sim_start<2.0:
                publisher.publish(move);rclpy.spin_once(node,timeout_sec=.05)
                joints=data['joints'];angles.append(joints.position[joints.name.index('motor_1')])
                heights.append(data['odom'].pose.pose.position.z)
            for _ in range(3):publisher.publish(Twist());rclpy.spin_once(node,timeout_sec=.1)
            after=data['odom'].pose.pose.position
            assert len(angles)>10 and max(angles)-min(angles)>.05,'motor did not move'
            assert data['sim_time']-sim_start>=2.,'insufficient simulated walking time'
            assert min(heights)>.08,f'robot fell or crouched: min z={min(heights):.3f} m'
            advance=(after.x-before[0])*np.cos(yaw)+(after.y-before[1])*np.sin(yaw)
            assert advance>.05,f'forward gait did not advance: {advance:.3f} m'
            output=subprocess.check_output(['gz','topic','-e','-n','1','--json-output','-t','/world/snoop_arena/pose/info'],
                                           env=os.environ.copy(),timeout=8,text=True)
            import json
            poses={entry.get('name'):entry.get('position',{}) for entry in json.loads(output)['pose']}
            vec=lambda key:np.array([poses[key].get(axis,0.) for axis in ('x','y','z')])
            gaps=[np.linalg.norm(vec(f'leg{i}_closure_dummy')-vec(f'leg{i}_closure_tip')) for i in range(4)]
            assert max(gaps)<.005,f'closure gap too large: {gaps}'
            print(f'PASS: ArUco detected, 12 motors, motor 1 range={max(angles)-min(angles):.3f} rad, max loop gap={max(gaps)*1000:.2f} mm, advance={advance:+.3f} m, z={after.z:.3f} m')
        except BaseException:
            log.seek(0); print(log.read()[-8000:]); raise
        finally:
            publisher.publish(Twist());node.destroy_node();rclpy.shutdown()
            try:os.killpg(launch.pid,signal.SIGINT)
            except ProcessLookupError:pass
            try:
                try:launch.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try:os.killpg(launch.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:launch.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(launch.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        launch.wait(timeout=5)
            finally:
                # Gazebo's child may survive after the launch wrapper exits.
                # This process group was created exclusively for this test.
                try:os.killpg(launch.pid,signal.SIGKILL)
                except ProcessLookupError:pass


if __name__=='__main__':main()
