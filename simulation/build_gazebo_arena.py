"""Generate a temporary Gazebo arena with ArUco and a mobile Snoop proxy.

The visible limbs come from the nominal MuJoCo pose. Locomotion is currently a
two-wheel proxy, not a closed-chain quadruped dynamics or RL simulator.
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from simulation.build_model import ROOT

WORLD=ROOT/'ros2_ws/src/snoop_bringup/worlds/arena.sdf'
SPAWN_XY=(-.78, -.49)
SPAWN_YAW=0.0


def child(parent, tag, value=None, **attributes):
    node=ET.SubElement(parent,tag,**attributes)
    if value is not None: node.text=str(value)
    return node


def pose(values): return ' '.join(f'{v:.9g}' for v in values)


def box(parent, name, xyz, rpy, size, rgba, collision=False):
    node=child(parent,'collision' if collision else 'visual',name=name)
    child(node,'pose',pose((*xyz,*rpy)))
    shape=child(child(node,'geometry'),'box');child(shape,'size',pose(size))
    if not collision:
        material=child(node,'material');child(material,'ambient',rgba);child(material,'diffuse',rgba)
    return node


def build():
    sdf=ET.Element('sdf',version='1.9');world=child(sdf,'world',name='snoop_arena')
    gui=child(world,'gui',fullscreen='0')
    view=child(gui,'plugin',filename='MinimalScene',name='3D View')
    gui_view=child(view,'gz-gui');child(gui_view,'title','Arena')
    child(gui_view,'property','false',type='bool',key='showTitleBar')
    child(gui_view,'property','docked',type='string',key='state')
    child(view,'engine','ogre2');child(view,'scene','scene')
    child(view,'ambient_light','.5 .5 .5');child(view,'background_color','.8 .85 .9')
    child(view,'camera_pose','0 -.85 1.3 0 .955 1.57079632679')
    camera_clip=child(view,'camera_clip');child(camera_clip,'near','.01');child(camera_clip,'far','100')
    for filename,name in [('GzSceneManager','Scene Manager'),('InteractiveViewControl','View control')]:
        tool=child(gui,'plugin',filename=filename,name=name);settings=child(tool,'gz-gui')
        child(settings,'property','floating',type='string',key='state')
        child(settings,'property','false',type='bool',key='showTitleBar')
        child(settings,'property','5',type='double',key='width')
        child(settings,'property','5',type='double',key='height')
    # EntityTree must remain visible: a 5x5 floating panel cannot be used to
    # select the robot. TransformControl provides the translate/rotate gizmo.
    for filename,name,width,height in [('EntityTree','Entités',280,460),
                                       ('TransformControl','Déplacer le robot',280,180)]:
        tool=child(gui,'plugin',filename=filename,name=name);settings=child(tool,'gz-gui')
        child(settings,'property','docked',type='string',key='state')
        child(settings,'property',name,type='string',key='title')
        child(settings,'property',str(width),type='double',key='width')
        child(settings,'property',str(height),type='double',key='height')
    control=child(gui,'plugin',filename='WorldControl',name='World control')
    settings=child(control,'gz-gui');child(settings,'property','floating',type='string',key='state')
    image_panel=child(gui,'plugin',filename='ImageDisplay',name='Caméra frontale')
    child(image_panel,'topic','/snoop/camera/image')
    for filename,name in [('gz-sim-physics-system','Physics'),('gz-sim-user-commands-system','UserCommands'),
                          ('gz-sim-scene-broadcaster-system','SceneBroadcaster'),('gz-sim-imu-system','Imu')]:
        child(world,'plugin',filename=filename,name=f'gz::sim::systems::{name}')
    sensor_plugin=child(world,'plugin',filename='gz-sim-sensors-system',name='gz::sim::systems::Sensors')
    child(sensor_plugin,'render_engine','ogre2')
    scene=child(world,'scene');child(scene,'ambient','.65 .65 .65 1');child(scene,'background','.75 .8 .85 1')
    light=child(world,'light',name='sun',type='directional');child(light,'pose','0 0 2 0 0 0')
    child(light,'diffuse','.9 .9 .9 1');child(light,'direction','-.3 .2 -1')
    arena=child(world,'model',name='arena');child(arena,'static','true');link=child(arena,'link',name='structure')
    # Interior dimensions from the reference diagram; walls are 2 cm thick.
    box(link,'floor',(0,0,-.01),(0,0,0),(2.04,1.51,.02),'.65 .65 .65 1')
    box(link,'floor_collision',(0,0,-.01),(0,0,0),(2.04,1.51,.02),'',True)
    walls=[('east',(1.01,0,.15),(.02,1.51,.30)),('west',(-1.01,0,.15),(.02,1.51,.30)),
           ('north',(0,.745,.15),(2.00,.02,.30)),('south',(0,-.745,.15),(2.00,.02,.30))]
    for name,position,size in walls:
        box(link,name,position,(0,0,0),size,'.82 .85 .88 1')
        box(link,name+'_collision',position,(0,0,0),size,'',True)
    # White surround plus the real 4x4 dictionary's 6x6 black-cell pattern.
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # Diagram coordinates are measured from the southwest inside corner.
    # Diagram is 2.00 x 1.47 m; Gazebo uses a centered origin.
    marker_walls = [
        *((i, (x - 1.00, -.734, .15), (-1, 0, 0))
          for i, x in enumerate((.40, .80, 1.20, 1.60), start=1)),
        (5, (.999, -.735 + .49, .15), (0, -1, 0)),
        (6, (.999, -.735 + .98, .15), (0, -1, 0)),
        *((i, (x - 1.00, .734, .15), (1, 0, 0))
          for i, x in zip((7, 8, 9, 10), (1.60, 1.20, .80, .40))),
        (11, (-.999, -.735 + .98, .15), (0, 1, 0)),
        (12, (-.999, -.735 + .49, .15), (0, 1, 0)),
    ]
    # The 1.28 x 0.70 m course shown in the reference diagram.
    for name, position, size in (
        ('south', (0, -.35, .001), (1.28, .01, .001)),
        ('north', (0, .35, .001), (1.28, .01, .001)),
        ('west', (-.64, 0, .001), (.01, .70, .001)),
        ('east', (.64, 0, .001), (.01, .70, .001)),
    ):
        box(link, 'course_'+name, position, (0, 0, 0), size, '.85 .05 .05 1')
    for index,center,right in marker_walls:
        center=np.asarray(center);right=np.asarray(right);normal=np.array([right[1],-right[0],0.])
        # All cells are boxes rather than external textures, so Gazebo camera
        # rendering needs no material script or network resource.
        board_size=(.001,.096,.096) if normal[0] else (.096,.001,.096)
        box(link,f'aruco_{index}_white',center,(0,0,0),board_size,'1 1 1 1')
        image=cv2.aruco.generateImageMarker(dictionary,index,60)
        for row in range(6):
            for col in range(6):
                if image[row*10+5,col*10+5] != 0: continue
                cell=.08/6
                location=center + right*((col-2.5)*cell) + np.array([0,0,(2.5-row)*cell]) + normal*.001
                size=(.001,cell,cell) if normal[0] else (cell,.001,cell)
                box(link,f'aruco_{index}_{row}_{col}',location,(0,0,0),size,'0 0 0 1')

    robot=child(world,'model',name='snoop');child(robot,'pose',pose((*SPAWN_XY,.104,0,0,SPAWN_YAW)))
    base=child(robot,'link',name='base_link')
    inertial=child(base,'inertial');child(inertial,'mass','.554')
    inertia=child(inertial,'inertia')
    for key,val in [('ixx','.001'),('iyy','.002'),('izz','.002'),('ixy','0'),('ixz','0'),('iyz','0')]: child(inertia,key,val)
    box(base,'body_collision',(0,0,0),(0,0,0),(.13,.07,.036),'',True)
    # Existing local reference mesh represents the classic WAVEGO, not a
    # verified Pro model. Keep it external rather than copying unlicensed data.
    reference=ROOT/'assets/meshes/wavego_classic.STL'
    if not reference.exists(): raise FileNotFoundError(f'local WAVEGO reference mesh missing: {reference}')
    geom=child(base,'visual',name='wavego_classic_reference')
    child(geom,'pose','-.10715588 -.06883114 -.15301199 0 0 0')
    mesh=child(child(geom,'geometry'),'mesh');child(mesh,'uri','file://assets/meshes/'+reference.name);child(mesh,'scale','.001 .001 .001')
    material=child(geom,'material');child(material,'ambient','.32 .36 .4 1');child(material,'diffuse','.55 .59 .64 1')
    for name,x in [('front_caster',.055),('rear_caster',-.055)]:
        c=child(base,'collision',name=name);child(c,'pose',f'{x} 0 -.094 0 0 0')
        child(child(child(c,'geometry'),'sphere'),'radius','.01')
        surface=child(c,'surface');friction=child(surface,'friction');ode=child(friction,'ode');child(ode,'mu','.02');child(ode,'mu2','.02')
    for side,y in [('left',.058),('right',-.058)]:
        wheel=child(robot,'link',name=f'{side}_wheel');child(wheel,'pose',f'0 {y} -.084 -1.57079632679 0 0')
        iner=child(wheel,'inertial');child(iner,'mass','.01');tensor=child(iner,'inertia')
        for key,val in [('ixx','.000002'),('iyy','.000002'),('izz','.000002'),('ixy','0'),('ixz','0'),('iyz','0')]:child(tensor,key,val)
        coll=child(wheel,'collision',name='collision');cyl=child(child(coll,'geometry'),'cylinder');child(cyl,'radius','.02');child(cyl,'length','.008')
        joint=child(robot,'joint',name=f'{side}_wheel_joint',type='revolute');child(joint,'parent','base_link');child(joint,'child',f'{side}_wheel')
        axis=child(joint,'axis');child(axis,'xyz','0 0 1');limit=child(axis,'limit');child(limit,'lower','-1e16');child(limit,'upper','1e16')
    camera=child(base,'sensor',name='front_camera',type='camera');child(camera,'pose','.12 0 .015 0 0 0')
    child(camera,'topic','/snoop/camera/image');child(camera,'always_on','true');child(camera,'update_rate','20')
    cam=child(camera,'camera');child(cam,'horizontal_fov','1.3962634')
    image=child(cam,'image');child(image,'width','640');child(image,'height','480');child(image,'format','R8G8B8')
    clip=child(cam,'clip');child(clip,'near','.02');child(clip,'far','5')
    plugin=child(robot,'plugin',filename='gz-sim-diff-drive-system',name='gz::sim::systems::DiffDrive')
    child(plugin,'left_joint','left_wheel_joint');child(plugin,'right_joint','right_wheel_joint')
    child(plugin,'wheel_separation','.116');child(plugin,'wheel_radius','.02');child(plugin,'topic','/snoop/cmd_vel')
    WORLD.parent.mkdir(parents=True,exist_ok=True);ET.indent(sdf,space='  ')
    ET.ElementTree(sdf).write(WORLD,encoding='unicode',xml_declaration=True)
    return WORLD


if __name__=='__main__': print(build())
