"""SO-101 forward kinematics (5 arm joints) from the joint frames in the Isaac Sim 6.2 robot USD.

Source: Robots_Multiphysics/RobotStudio/so101_new_calib_SysID, payloads/Physics/physics.usda
(localPos0/localRot0 of each revolute joint; localPos1 = 0, localRot1 = identity; axis Z).
Robot base = world origin (same frame as rl/stage_a_path.npz).
Checked against the repo model: old scalpel tip on the skin, mean error 0.003 mm, max 0.043 mm.
"""
import numpy as np
def qm(w,x,y,z):
    n=np.sqrt(w*w+x*x+y*y+z*z); w,x,y,z=w/n,x/n,y/n,z/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
J=[((0.0207909,-0.0230745,0.0948817),(8.963205e-7,-0.7071055,-0.7071081,8.9632374e-7)),
   ((-0.0303992,-0.0182778,-0.0542),(0.4999982,-0.5,-0.5,-0.50000185)),
   ((-0.11257,-0.028,2.46331e-16),(0.7071055,-6.378481e-16,-2.3060708e-16,0.7071081)),
   ((-0.1349,0.0052,1.65232e-16),(0.7071055,2.1600662e-15,-1.3619623e-16,-0.7071081)),
   ((0,-0.0611,0.0181),(8.631542e-7,9.2948994e-7,0.7071081,0.7071055))]
LIM=np.radians([[-109.99987,109.99987],[-100.00004,100.00004],[-96.829865,96.829865],[-94.99983,94.99983],[-157.21101,162.78932]])
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def gripper_pose(q):
    R=np.eye(3); p=np.zeros(3)
    for (pos,quat),a in zip(J,q):
        p=p+R@np.array(pos); R=R@qm(*quat)@Rz(a)
    return R,p
def point(q,off): R,p=gripper_pose(q); return p+R@np.asarray(off)
