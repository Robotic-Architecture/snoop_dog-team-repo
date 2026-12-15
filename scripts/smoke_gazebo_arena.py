"""Launch the arena headlessly, detect ArUco, and move only the simulated proxy."""
import os
import argparse
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from rosgraph_msgs.msg import Clock
from tf2_msgs.msg import TFMessage
from std_msgs.msg import Bool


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
    parser=argparse.ArgumentParser(); parser.add_argument('--bringup',action='store_true'); args=parser.parse_args()
    prefix='/snoopdog' if args.bringup else '/snoop'
    image_topic=prefix+'/camera/front/image_raw'
    command_topic=prefix+('/cmd_vel/manual' if args.bringup else '/cmd_vel')
    launch_args=['snoopdog_bringup','snoopdog.launch.py','backend:=gazebo','gazebo_gui:=false','rviz:=false','teleop:=false'] if args.bringup else ['snoop_bringup','arena.launch.py','headless:=true']
    os.environ['GZ_PARTITION']=f'snoop_arena_test_{os.getpid()}'
    os.environ['ROS_DOMAIN_ID']='137'
    os.environ['ROS_LOCALHOST_ONLY']='1'
    with tempfile.TemporaryFile(mode='w+') as log:
        launch=subprocess.Popen([sys.executable,'/opt/ros/jazzy/bin/ros2','launch',*launch_args],
                                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
        rclpy.init();node=Node('arena_smoke_test');data={}
        from tf2_ros import Buffer, TransformListener
        buffer=Buffer(); listener=TransformListener(buffer,node)
        node.create_subscription(Image,image_topic,lambda msg:data.update(image=msg),qos_profile_sensor_data)
        node.create_subscription(Odometry,'/model/snoop/odometry',lambda msg:data.update(odom=msg),10)
        node.create_subscription(JointState,prefix+'/joint_states',lambda msg:data.update(joints=msg),10)
        node.create_subscription(Clock,'/clock',lambda msg:data.update(sim_time=msg.clock.sec+msg.clock.nanosec*1e-9),10)
        node.create_subscription(PoseWithCovarianceStamped,prefix+'/localization/aruco_pose',lambda msg:data.update(localization=msg),10)
        from rclpy.qos import QoSProfile, DurabilityPolicy
        node.create_subscription(OccupancyGrid,'/map',lambda msg:data.update(map=msg),QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        def transforms(msg):
            for transform in msg.transforms:
                if transform.header.frame_id=='map' and transform.child_frame_id=='snoop/odom':data.update(map_tf=transform)
        node.create_subscription(TFMessage,'/tf',transforms,10)
        publisher=node.create_publisher(Twist,command_topic,10)
        camera=node.create_publisher(Bool,prefix+'/camera/front/enabled',10)
        try:
            deadline=time.monotonic()+35
            while time.monotonic()<deadline and (not {'image','odom','joints','sim_time','localization','map'}<=data.keys() or marker_width(data['image']) is None):
                if launch.poll() is not None: raise RuntimeError('Gazebo launch exited')
                rclpy.spin_once(node,timeout_sec=.1)
            assert {'image','odom','joints','sim_time','localization','map'}<=data.keys(),f'missing topics: {data.keys()}'
            estimate=data['localization'].pose.pose.position; truth=data['odom'].pose.pose.position
            initial_error=np.linalg.norm([estimate.x-truth.x-1.,estimate.y-truth.y-.735])
            assert initial_error<.06,f'ArUco initial position error {initial_error:.3f} m'
            assert data['map'].header.frame_id=='map'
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
            estimate=data['localization'].pose.pose.position
            final_error=np.linalg.norm([estimate.x-after.x-1.,estimate.y-after.y-.735])
            assert final_error<.06,f'ArUco moving position error {final_error:.3f} m'
            assert 'map_tf' in data,'missing map to odom transform'
            from rclpy.time import Time
            assert buffer.can_transform('map','snoop/base_link',Time()),'disconnected map and robot TF'
            estimated_q=data['localization'].pose.pose.orientation
            truth_q=data['odom'].pose.pose.orientation
            yaw_of=lambda q:np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            heading_error=abs(np.arctan2(np.sin(yaw_of(estimated_q)-yaw_of(truth_q)),np.cos(yaw_of(estimated_q)-yaw_of(truth_q))))
            assert heading_error<np.deg2rad(10),f'heading error {np.rad2deg(heading_error):.1f} deg'
            print(f'ArUco moving error: {final_error*100:.1f} cm, heading {np.rad2deg(heading_error):.1f} deg; map TF OK')
            assert len(angles)>10 and max(angles)-min(angles)>.05,'motor did not move'
            assert data['sim_time']-sim_start>=2.,'insufficient simulated walking time'
            assert min(heights)>.08,f'robot fell or crouched: min z={min(heights):.3f} m'
            advance=(after.x-before[0])*np.cos(yaw)+(after.y-before[1])*np.sin(yaw)
            assert advance>.05,f'forward gait did not advance: {advance:.3f} m'
            # Teleportation is Gazebo ground truth, never an estimator input.
            # With camera off and no command, the estimate must not follow it.
            for _ in range(10):
                camera.publish(Bool(data=False)); rclpy.spin_once(node,timeout_sec=.1)
            deadline=time.monotonic()+8
            while time.monotonic()<deadline and any(data['image'].data):rclpy.spin_once(node,timeout_sec=.1)
            assert not any(data['image'].data), 'camera did not turn black'
            for _ in range(10):rclpy.spin_once(node,timeout_sec=.1)
            pose_before=buffer.lookup_transform('map','snoop/base_link',Time()).transform.translation
            original_x,original_y=pose_before.x,pose_before.y
            target_x=float(after.x+.15);target_y=float(after.y)
            request=f'name: "snoop", position: {{x: {target_x}, y: {target_y}, z: 0.102}}, orientation: {{w: 1.0}}'
            response=subprocess.check_output(['gz','service','-s','/world/snoop_arena/set_pose','--reqtype','gz.msgs.Pose','--reptype','gz.msgs.Boolean','--timeout','3000','--req',request],env=os.environ.copy(),timeout=6,text=True)
            assert 'data: true' in response,response
            deadline=time.monotonic()+8
            while time.monotonic()<deadline and abs(data['odom'].pose.pose.position.x-target_x)>.04:rclpy.spin_once(node,timeout_sec=.1)
            assert abs(data['odom'].pose.pose.position.x-target_x)<.04,'Gazebo teleport failed'
            for _ in range(15):rclpy.spin_once(node,timeout_sec=.1)
            pose_off=buffer.lookup_transform('map','snoop/base_link',Time()).transform.translation
            drift=np.hypot(pose_off.x-original_x,pose_off.y-original_y)
            assert drift<.05,f'camera-off estimate followed teleport: {drift:.3f} m'
            stamp_before=data['localization'].header.stamp
            for _ in range(10):
                camera.publish(Bool(data=True));rclpy.spin_once(node,timeout_sec=.1)
            deadline=time.monotonic()+12
            while time.monotonic()<deadline and data['localization'].header.stamp==stamp_before:rclpy.spin_once(node,timeout_sec=.1)
            assert data['localization'].header.stamp!=stamp_before,'no relocalization after camera resumed'
            recovered=data['localization'].pose.pose.position
            recovery_error=np.hypot(recovered.x-target_x-1.,recovered.y-target_y-.735)
            assert recovery_error<.08,f'relocalization error {recovery_error:.3f} m'
            print(f'Camera off teleport: estimator drift {drift*100:.1f} cm; ArUco recovery error {recovery_error*100:.1f} cm')
            output=subprocess.check_output(['gz','topic','-e','-n','1','--json-output','-t','/world/snoop_arena/pose/info'],
                                           env=os.environ.copy(),timeout=8,text=True)
            import json
            poses={entry.get('name'):entry.get('position',{}) for entry in json.loads(output)['pose']}
            vec=lambda key:np.array([poses[key].get(axis,0.) for axis in ('x','y','z')])
            gaps=[np.linalg.norm(vec(f'leg{i}_closure_dummy')-vec(f'leg{i}_closure_tip')) for i in range(4)]
            assert max(gaps)<.005,f'closure gap too large: {gaps}'
            print(f'ArUco initial position error: {initial_error*100:.1f} cm')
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
