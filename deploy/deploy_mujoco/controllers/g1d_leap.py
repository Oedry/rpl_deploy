"""ROS 2 bridge. Same four public topics and message types as legacy publisher."""
import time
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray, PoseStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from controllers.g1d_math import SIDES,quat_matrix,metrics,curls_from_metrics

def grouped_grip_metric(fingers):
    """Thumb-tip distance to the centroid of the other four fingertips (m).

    No spread rejection: the wrist tracking must remain available even
    when the user briefly separates their fingers.
    """
    tips = np.asarray([finger[0] for finger in fingers], dtype=float)
    center = tips[1:5].mean(axis=0)
    return np.array([np.linalg.norm(tips[0] - center)])


def pose(p):
    a=p.position; q=p.orientation
    return np.array([a.x,a.y,a.z]),np.array([q.x,q.y,q.z,q.w])

class LeapInput(Node):
    def __init__(self,gripper=False):
        super().__init__('mujoco_g1d_leap'); self.gripper=gripper; self.lock=threading.Lock(); self.data={s:{} for s in SIDES}
        self.open={s:np.array([.038,-.32,-.32,-.32,-.32]) for s in SIDES}; self.closed={s:np.array([-.005,-1.9,-1.95,-1.95,-1.95]) for s in SIDES}
        if self.gripper:
            self.open={s:np.array([.085]) for s in SIDES}
            self.closed={s:np.array([.025]) for s in SIDES}
        qos=QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT,history=HistoryPolicy.KEEP_LAST)
        for s in SIDES:
            self.create_subscription(PoseStamped,f'/leap_motion/{s}/wrist_pose',lambda m,s=s:self.receive(s,'wrist',m),qos)
            self.create_subscription(PoseArray,f'/leap_motion/{s}/fingers',lambda m,s=s:self.receive(s,'fingers',m),qos)
        self.thread=threading.Thread(target=self.spin_loop,daemon=True); self.thread.start()
    def spin_loop(self):
        while rclpy.ok():
            try: rclpy.spin_once(self,timeout_sec=.05)
            except Exception:
                if rclpy.ok(): raise
                break
    def receive(self,s,kind,msg):
        expected='leap_motion' if kind=='wrist' else f'leap_{s}_wrist'
        if msg.header.frame_id!=expected:return
        if kind=='fingers' and len(msg.poses)!=5:return
        val=pose(msg.pose) if kind=='wrist' else [pose(p) for p in msg.poses]
        try:
            for p,q in ([val] if kind=='wrist' else val):
                if not np.isfinite(p).all():return
                quat_matrix(q)
        except ValueError:return
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        with self.lock:self.data[s][kind]=(time.monotonic(),stamp,val)
    def sample(self,s,timeout):
        with self.lock: d=dict(self.data[s])
        if not all(k in d for k in ('wrist','fingers')):return None
        w,f=d['wrist'],d['fingers']; now=time.monotonic()
        if max(now-w[0],now-f[0])>timeout or abs(w[1]-f[1])>.10:return None
        p,q=w[2]
        raw=grouped_grip_metric(f[2]) if self.gripper else metrics(s,q,f[2])
        return p,quat_matrix(q),raw,curls_from_metrics(raw,self.open[s],self.closed[s])
    def calibrate(self,s,mode,raw):
        if mode=='open':self.open[s]=raw.copy()
        else:
            if self.gripper:
                if self.open[s][0]-raw[0]<.010:return False
                self.closed[s]=raw.copy(); return True
            if np.any(abs(self.open[s]-raw)<np.array([.005,.10,.10,.10,.10])):return False
            self.closed[s]=raw.copy()
        return True
    def close(self):
        if rclpy.ok():rclpy.shutdown()
        self.thread.join(timeout=1); self.destroy_node()
