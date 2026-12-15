"""Estimate simulated robot pose from arena ArUco tags in the diagram map frame."""
from collections import deque
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo, Imu
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from ament_index_python.packages import get_package_share_directory


def as_matrix(pose):
    p, q = pose.position, pose.orientation
    result = np.eye(4)
    result[:3,:3] = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
    result[:3,3] = [p.x,p.y,p.z]
    return result


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class TagLocalization(Node):
    def __init__(self):
        super().__init__('tag_localization')
        self.declare_parameter('tag_size_m', .08)
        self.declare_parameter('camera_translation', [.105, 0., .015])
        half = float(self.get_parameter('tag_size_m').value) / 2
        self.base_from_camera = np.eye(4)
        self.base_from_camera[:3,:3] = [[0,0,1],[-1,0,0],[0,-1,0]]
        self.base_from_camera[:3,3] = self.get_parameter('camera_translation').value
        self.K = None; self.D = None; self.odometry = deque(maxlen=200)
        self.map_from_odom = None
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        world = Path(get_package_share_directory('snoop_bringup'))/'worlds/arena_quadruped.sdf'
        structure = ET.parse(world).find(".//model[@name='arena']/link[@name='structure']")
        self.corners = {}
        for visual in structure.findall('visual'):
            name = visual.attrib['name']
            if not (name.startswith('aruco_') and name.endswith('_white')): continue
            center = np.array(list(map(float, visual.findtext('pose').split()[:3])))
            x,y,_ = center
            right = np.array([0,-1,0]) if x>.99 else np.array([0,1,0]) if x<-.99 else np.array([-1,0,0]) if y<0 else np.array([1,0,0])
            center += [1., .735, 0.]
            self.corners[int(name.split('_')[1])] = np.array([center + a*half*right + [0,0,b*half] for a,b in [(-1,1),(1,1),(1,-1),(-1,-1)]])
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, 'localization/aruco_pose', 10)
        self.status_pub = self.create_publisher(String, 'localization/status', 10)
        self.debug_pub = self.create_publisher(Image, 'localization/debug_image', qos_profile_sensor_data)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf = TransformBroadcaster(self)
        self.create_subscription(CameraInfo, 'camera/front/camera_info', self.camera_info, qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/front/image_raw', self.image, qos_profile_sensor_data)
        self.create_subscription(Imu, 'imu/data_raw', self.imu, qos_profile_sensor_data)
        self.create_subscription(Twist, 'cmd_vel', self.command, 10)
        self.speed=0.; self.yaw=0.; self.x=0.; self.y=0.; self.last_imu=None; self.last_cmd=None
        grid = OccupancyGrid(); grid.header.frame_id='map'; grid.info.resolution=.01
        grid.info.width=204; grid.info.height=151; grid.info.origin.position.x=-.02; grid.info.origin.position.y=-.02; grid.info.origin.orientation.w=1.
        cells=np.zeros((151,204),dtype=np.int8); cells[:2,:]=100; cells[-2:,:]=100; cells[:,:2]=100; cells[:,-2:]=100
        grid.data=cells.flatten().tolist(); self.map_pub.publish(grid)

    def camera_info(self,msg):
        self.K=np.array(msg.k).reshape(3,3); self.D=np.array(msg.d)

    def publish_tf(self, parent, child, matrix, stamp):
        t=TransformStamped(); t.header.stamp=stamp; t.header.frame_id=parent; t.child_frame_id=child
        t.transform.translation.x,t.transform.translation.y,t.transform.translation.z=matrix[:3,3].tolist()
        q=Rotation.from_matrix(matrix[:3,:3]).as_quat()
        t.transform.rotation.x,t.transform.rotation.y,t.transform.rotation.z,t.transform.rotation.w=q.tolist()
        self.tf.sendTransform(t)

    def command(self,msg):
        # Provisional gait odometry: commanded motion, affected by slip and uncalibrated.
        self.speed=float(msg.linear.x)
        self.last_cmd=self.get_clock().now().nanoseconds

    def imu(self,msg):
        now=seconds(msg.header.stamp)
        dt=0. if self.last_imu is None else max(0.,min(.05,now-self.last_imu))
        self.last_imu=now
        self.yaw+=float(msg.angular_velocity.z)*dt
        if self.last_cmd is not None and self.get_clock().now().nanoseconds-self.last_cmd < 500_000_000:
            self.x+=self.speed*np.cos(self.yaw)*dt
            self.y+=self.speed*np.sin(self.yaw)*dt
        odom=Odometry();odom.header=msg.header
        odom.pose.pose.position.x=float(self.x);odom.pose.pose.position.y=float(self.y);odom.pose.pose.position.z=.1
        q=Rotation.from_euler('z',self.yaw).as_quat()
        odom.pose.pose.orientation.x,odom.pose.pose.orientation.y,odom.pose.pose.orientation.z,odom.pose.pose.orientation.w=q.tolist()
        self.odometry.append(odom)
        self.publish_tf('snoop/odom','snoop/base_link',as_matrix(odom.pose.pose),msg.header.stamp)
        if self.map_from_odom is not None:
            self.publish_tf('map','snoop/odom',self.map_from_odom,msg.header.stamp)

    def image(self,msg):
        if self.K is None or msg.encoding not in ('rgb8','bgr8'): return
        raw=np.frombuffer(msg.data,np.uint8).reshape(msg.height,msg.step)
        frame=raw[:,:msg.width*3].reshape(msg.height,msg.width,3).copy()
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY if msg.encoding=='rgb8' else cv2.COLOR_BGR2GRAY)
        corners,ids,_=self.detector.detectMarkers(gray)
        obj=[]; pix=[]; used=[]
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame,corners,ids)
            for corner,identifier in zip(corners,ids.flatten()):
                identifier=int(identifier)
                if identifier in self.corners:
                    obj.extend(self.corners[identifier]);pix.extend(corner.reshape(4,2));used.append(identifier)
        debug=Image();debug.header=msg.header;debug.height=msg.height;debug.width=msg.width;debug.encoding=msg.encoding;debug.step=msg.width*3;debug.data=frame.tobytes();self.debug_pub.publish(debug)
        if not used:
            self.status_pub.publish(String(data='Aucun ArUco connu visible'));return
        obj=np.array(obj,np.float64);pix=np.array(pix,np.float64)
        ok,rvec,tvec=cv2.solvePnP(obj,pix,self.K,self.D,flags=cv2.SOLVEPNP_SQPNP)
        if not ok:return
        rvec,tvec=cv2.solvePnPRefineLM(obj,pix,self.K,self.D,rvec,tvec)
        projected,_=cv2.projectPoints(obj,rvec,tvec,self.K,self.D)
        error=float(np.sqrt(np.mean(np.sum((projected.reshape(-1,2)-pix)**2,axis=1))))
        camera_from_map=np.eye(4);camera_from_map[:3,:3]=cv2.Rodrigues(rvec)[0];camera_from_map[:3,3]=tvec.flatten()
        map_from_base=np.linalg.inv(camera_from_map)@np.linalg.inv(self.base_from_camera)
        if error>3. or not (-.1<map_from_base[0,3]<2.1 and -.1<map_from_base[1,3]<1.57 and 0.<map_from_base[2,3]<.4):return
        pose=PoseWithCovarianceStamped();pose.header.stamp=msg.header.stamp;pose.header.frame_id='map'
        pose.pose.pose.position.x,pose.pose.pose.position.y,pose.pose.pose.position.z=map_from_base[:3,3].tolist()
        q=Rotation.from_matrix(map_from_base[:3,:3]).as_quat()
        pose.pose.pose.orientation.x,pose.pose.pose.orientation.y,pose.pose.pose.orientation.z,pose.pose.pose.orientation.w=q.tolist()
        pose.pose.covariance=[.0025 if i in (0,7,14,21,28,35) else 0. for i in range(36)]
        self.pose_pub.publish(pose)
        if self.odometry:
            odom=min(self.odometry,key=lambda o:abs(seconds(o.header.stamp)-seconds(msg.header.stamp)))
            if abs(seconds(odom.header.stamp)-seconds(msg.header.stamp))<.1:
                self.map_from_odom=map_from_base@np.linalg.inv(as_matrix(odom.pose.pose))
        self.status_pub.publish(String(data=f'ArUco {used} ; reprojection {error:.2f} px'))


def main(args=None):
    rclpy.init(args=args);node=TagLocalization()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.destroy_node();rclpy.try_shutdown()
