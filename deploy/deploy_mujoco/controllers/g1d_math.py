"""Pure functions, independently testable without ROS or MuJoCo."""
import numpy as np

# Desktop Leap: right, up, toward operator -> robot left negative, up, forward negative.
LEAP_TO_ROBOT=np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]])
ARM=('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')
SIDES=('left','right')

def wheel_targets(v,w,radius,track):
    # +x forward; right wheel axis +Y, left axis -Y (official URDF).
    return np.array([-(v-w*track/2)/radius,(v+w*track/2)/radius])

def height_targets(total):
    return np.full(2,np.clip(total,0.,0.42)/2)

def finger_targets(side,curls,joints):
    result={}
    for i,curl in enumerate(curls,1):
        for k in (1,2):
            name=f'{side}_{i}{k}_joint'; lo,hi=joints[name]['range']
            # In official model zero is open; thumb closure has opposite sign to other digits.
            closed=lo if abs(lo)>abs(hi) else hi
            result[name]=float(np.clip(curl,0,1)*closed)
    return result

def quat_matrix(q):
    x,y,z,w=np.asarray(q,dtype=float); n=np.linalg.norm([x,y,z,w])
    if not np.isfinite(n) or n<1e-8: raise ValueError('invalid quaternion')
    x,y,z,w=np.array([x,y,z,w])/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def metrics(side,wrist_q,fingers):
    # Publisher contract: local positions, sensor-frame distal orientations.
    palm=quat_matrix(wrist_q)[:,2]; p=np.asarray(fingers[0][0]); out=[(p[0] if side=='left' else -p[0])+.5*p[1]]
    out.extend(-np.arccos(np.clip(palm@quat_matrix(q)[:,2],-1,1)) for _,q in fingers[1:5]); return np.array(out)

def curls_from_metrics(raw,opened,closed):
    span=opened-closed
    return np.clip((opened-raw)/np.where(abs(span)>1e-6,span,1),0,1)

def dls(jac,error,damping):
    return jac.T@np.linalg.solve(jac@jac.T+damping**2*np.eye(jac.shape[0]),error)
