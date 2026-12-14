"""Display the generated Gazebo arena in RViz in the simulation odom frame."""
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray


class ArenaMarkers(Node):
    def __init__(self):
        super().__init__('arena_markers')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(MarkerArray, '/snoop/arena', qos)
        world = Path(get_package_share_directory('snoop_bringup')) / 'worlds/arena_quadruped.sdf'
        structure = ET.parse(world).find(".//model[@name='arena']/link[@name='structure']")
        self.markers = MarkerArray()
        for visual in structure.findall('visual'):
            name = visual.attrib['name']
            if name not in ('floor', 'north', 'south', 'east', 'west') and not name.startswith('course_') and not (name.startswith('aruco_') and name.endswith('_white')):
                continue
            pos = [float(v) for v in visual.findtext('pose').split()]
            pos[0] += 1.0; pos[1] += .735
            size = [float(v) for v in visual.findtext('geometry/box/size').split()]
            color = [float(v) for v in visual.findtext('material/diffuse').split()]
            marker = Marker(); marker.header.frame_id = 'map'
            marker.ns = 'arena'; marker.id = len(self.markers.markers); marker.type = Marker.CUBE; marker.action = Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = pos[:3]
            marker.pose.orientation.w = 1.0
            marker.scale.x, marker.scale.y, marker.scale.z = size
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
            self.markers.markers.append(marker)
            if name.startswith('aruco_'):
                text = Marker(); text.header.frame_id = 'map'; text.ns = 'aruco_ids'; text.id = int(name.split('_')[1])
                text.type = Marker.TEXT_VIEW_FACING; text.action = Marker.ADD
                text.pose.position.x, text.pose.position.y, text.pose.position.z = pos[0], pos[1], pos[2] + .075
                text.pose.orientation.w = 1.0; text.scale.z = .04
                text.color.r = text.color.g = text.color.b = text.color.a = 1.0
                text.text = str(text.id); self.markers.markers.append(text)
        self.publisher.publish(self.markers)


def main(args=None):
    rclpy.init(args=args); node = ArenaMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node(); rclpy.try_shutdown()
