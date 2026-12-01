"""Geometry used by the SO-101 scalpel-depth checks."""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree

from so101_kinematics import ROBOT_PATH


def tool_triangles_in_tip(stage, model):
    cache = UsdGeom.XformCache()
    gripper = stage.GetPrimAtPath(ROBOT_PATH.AppendChild("gripper"))
    mount = stage.GetPrimAtPath(ROBOT_PATH.AppendPath("gripper/ScalpelMount"))
    if not mount:
        raise ValueError("Open the surgical scene with the scalpel payload loaded.")
    parts = []
    gripper_to_tip = np.linalg.inv(model.tip_to_gripper)
    for prim in Usd.PrimRange(mount):
        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        mesh = UsdGeom.Mesh(prim)
        relative, reset = cache.ComputeRelativeTransform(prim, gripper)
        if reset:
            raise ValueError(f"Unexpected transform reset at {prim.GetPath()}")
        transform = gripper_to_tip @ np.asarray(relative).T
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        points = points @ transform[:3, :3].T + transform[:3, 3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if not np.all(counts == 3):
            raise ValueError(f"Expected triangle faces on {prim.GetPath()}")
        parts.append(points[indices.reshape(-1, 3)])
    if not parts:
        raise ValueError("No active scalpel mesh found.")
    return np.concatenate(parts)


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def bary(x,tri):
    a,b,c=tri[:,0],tri[:,1],tri[:,2]
    u,v=b-a,c-a
    det=cross(u,v)
    rel=x-a[:,None,:]
    with np.errstate(divide='ignore',invalid='ignore'):
        p=cross(rel,v[:,None,:])/det[:,None]
        q=cross(u[:,None,:],rel)/det[:,None]
    return p,q

class ScalpelDepthMonitor:
    """Conservative whole-mesh check against the hand's upper surface.

    If translating the whole tool by the allowed depth along hand-local +Z
    gives clearance, any penetration at this pose is at most that depth.
    A rejected pose may still pass an exact three-dimensional depth test.
    """

    def __init__(self, hand_triangles, tool_triangles):
        u = hand_triangles[:, 1] - hand_triangles[:, 0]
        v = hand_triangles[:, 2] - hand_triangles[:, 0]
        self.hand_triangles = hand_triangles[cross(u, v) > 0]
        self.hand_min = self.hand_triangles.min(axis=1)
        self.hand_max = self.hand_triangles.max(axis=1)
        self.hand_top = self.hand_max[:, 2].max()
        centers = (self.hand_min[:, :2] + self.hand_max[:, :2]) / 2
        self.tree = cKDTree(centers)
        self.radius = np.linalg.norm((self.hand_max[:, :2] - self.hand_min[:, :2]) / 2, axis=1).max()
        self.tool_triangles = tool_triangles

    def allows(self, tip_to_hand, cap):
        return not self._possible_overlap(tip_to_hand, cap)

    def _possible_overlap(self, tip_to_hand, cap):
        tool = (self.tool_triangles @ tip_to_hand[:3, :3].T + tip_to_hand[:3, 3]
                + [0, 0, cap])
        min_t,max_t=tool.min(axis=1),tool.max(axis=1)
        keep=min_t[:,2]<=self.hand_top+1e-12
        tool,min_t,max_t=tool[keep],min_t[keep],max_t[keep]
        center=(min_t[:,:2]+max_t[:,:2])/2
        radius=np.linalg.norm((max_t[:,:2]-min_t[:,:2])/2,axis=1)
        near=self.tree.query_ball_point(center,radius+self.radius+1e-12)
        counts=np.array([len(group) for group in near])
        if not counts.sum():
            return False
        j=np.concatenate(near).astype(int)
        i=np.repeat(np.arange(len(tool)),counts)
        # XY intersection and possible ordering overlap in Z.
        keep=np.all((self.hand_max[j,:2]>=min_t[i,:2]-1e-12)&(self.hand_min[j,:2]<=max_t[i,:2]+1e-12),axis=1)
        keep &= self.hand_max[j,2]>=min_t[i,2]-1e-12
        i,j=i[keep],j[keep]
        if not len(i):
            return False
        a,b=tool[i],self.hand_triangles[j]
        axy,bxy=a[:,:,:2],b[:,:,:2]
        tol=1e-9
        p,q=bary(axy,bxy)
        inside=(p>=-tol)&(q>=-tol)&(p+q<=1+tol)
        z=b[:,0,2,None]+p*(b[:,1,2]-b[:,0,2])[:,None]+q*(b[:,2,2]-b[:,0,2])[:,None]
        if np.any(inside & (z >= a[:, :, 2] - 1e-12)):
            return True
        p,q=bary(bxy,axy)
        inside=(p>=-tol)&(q>=-tol)&(p+q<=1+tol)
        z=a[:,0,2,None]+p*(a[:,1,2]-a[:,0,2])[:,None]+q*(a[:,2,2]-a[:,0,2])[:,None]
        if np.any(inside & (b[:, :, 2] >= z - 1e-12)):
            return True
        # At edge intersections, both heights follow by linear interpolation.
        av=np.roll(a,-1,axis=1)-a
        bv=np.roll(b,-1,axis=1)-b
        rel=b[:,None,:,:2]-a[:,:,None,:2]
        det=cross(av[:,:,None,:2],bv[:,None,:,:2])
        with np.errstate(divide='ignore',invalid='ignore'):
            t=cross(rel,bv[:,None,:,:2])/det
            w=cross(rel,av[:,:,None,:2])/det
        hit=(t>=-tol)&(t<=1+tol)&(w>=-tol)&(w<=1+tol)
        with np.errstate(invalid='ignore'):
            za=a[:,:,None,2]+t*av[:,:,None,2]
            zb=b[:,None,:,2]+w*bv[:,None,:,2]
        return bool(np.any(hit & (zb>=za-1e-12)))
