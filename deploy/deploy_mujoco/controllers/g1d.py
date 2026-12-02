"""Name-indexed torque control and numerical seven-axis palm IK for simulation."""
import math
import numpy as np
import mujoco as mj
from controllers.g1d_math import ARM,SIDES,LEAP_TO_ROBOT,wheel_targets,height_targets,finger_targets,dls

class G1DController:
    def __init__(self,m,d,manifest,cfg):
        self.m,self.d,self.cfg=m,d,cfg; self.info=manifest['joints']; self.radius=manifest['wheel_radius']; self.track=manifest['track']; self.idx={}; self.target={}; self.goal={}; self.wheels=('Left_Wheel_Joint','Right_Wheel_Joint'); self.lift=('LZ_mt_Joint','LZ_it_Joint'); self.arm={}; self.sites={}; self.neutral={s:None for s in SIDES}; self.enabled={s:False for s in SIDES}; self.ik_data=mj.MjData(m)
        for name,info in self.info.items():
            j=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,name)
            if j<0:raise ValueError(f'joint absent {name}')
            if 'actuator' not in info:continue
            a=mj.mj_name2id(m,mj.mjtObj.mjOBJ_ACTUATOR,info['actuator'])
            if a<0 or int(m.actuator_trnid[a,0])!=j:raise ValueError(f'actionneur incohérent {name}')
            self.idx[name]=(j,int(m.jnt_qposadr[j]),int(m.jnt_dofadr[j]),a)
            if name not in self.wheels:self.target[name]=self.goal[name]=0.
        self.torso=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'torso_link')
        self.base=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'AGV_link')
        self.gripper=all(f'{s}_dex1_finger_joint_{k}' in self.idx for s in SIDES for k in (1,2)); self.height=float(np.clip(cfg['height_initial'],0,.42)); self.cmd=np.zeros(2)
        for s in SIDES:
            self.arm[s]=[f'{s}_{n}_joint' for n in ARM]; self.sites[s]=mj.mj_name2id(m,mj.mjtObj.mjOBJ_SITE,f'{s}_palm')
            assert self.sites[s]>=0
            for n,name in zip(ARM,self.arm[s]):self.goal[name]=float(cfg['initial_arm'][n])*(-1 if s=='right' and n=='shoulder_roll' else 1)
        for name,val in zip(self.lift,height_targets(self.height)):self.goal[name]=val
        if self.gripper:
            for side in SIDES:
                for k in (1,2):
                    name=f'{side}_dex1_finger_joint_{k}'
                    self.goal[name]=self.info[name]['range'][1]
        for name in self.goal:
            lo,hi=self.info[name]['range']; self.goal[name]=self.target[name]=float(np.clip(self.goal[name],lo,hi)); d.qpos[self.idx[name][1]]=self.target[name]
        # Lift motors: native velocity-dependent actuator force. With implicitfast,
        # MuJoCo accounts for this damping in its velocity integration.
        self.lift_kv=600.0  # N s/m; simulation tuning, not a hardware parameter
        self.lift_kp=3000.0 # N/m
        # Bounded integral on position error, learned at settled setpoints only.
        # Simulation tuning; no change to physical effort or joint limits.
        self.lift_ki=2000.0 # N/(m s)
        self.lift_i_max=60.0 # N
        self.lift_i={name:0. for name in self.lift}
        for name in self.lift:
            j,q,v,a=self.idx[name]
            if (m.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT
                or m.actuator_trnid[a,0] != j
                or m.actuator_dyntype[a] != mj.mjtDyn.mjDYN_NONE
                or m.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED
                or m.actuator_biastype[a] != mj.mjtBias.mjBIAS_NONE
                or not np.isclose(m.actuator_gear[a,0],1.)
                or not np.isclose(m.actuator_gainprm[a,0],1.)
                or not m.actuator_forcelimited[a]):
                raise ValueError(f'Actionneur de levage incompatible: {name}')
            m.actuator_biastype[a]=int(mj.mjtBias.mjBIAS_AFFINE)
            m.actuator_biasprm[a,:]=0.
            m.actuator_biasprm[a,2]=-self.lift_kv
        if self.gripper:
            self.grip_kp=400.0; self.grip_kd=12.0
            for side in SIDES:
                for k in (1,2):
                    name=f'{side}_dex1_finger_joint_{k}'; a=self.idx[name][3]
                    m.actuator_biastype[a]=int(mj.mjtBias.mjBIAS_AFFINE)
                    m.actuator_biasprm[a,:]=0.
                    m.actuator_biasprm[a,2]=-self.grip_kd
        mj.mj_forward(m,d)
        print('[Lift V5] Amortissement moteur natif + compensation du biais + integrale bornee',flush=True)
    def base_command(self,v,w,dt,immediate=False):
        goal=np.clip([v,w],[-self.cfg['max_forward'],-self.cfg['max_yaw']],[self.cfg['max_forward'],self.cfg['max_yaw']]); step=np.array([self.cfg['forward_accel'],self.cfg['yaw_accel']])*dt
        self.cmd=goal if immediate else self.cmd+np.clip(goal-self.cmd,-step,step)
    def height_command(self,delta):
        self.height=float(np.clip(self.height+delta,0,.42))
        for name,val in zip(self.lift,height_targets(self.height)):self.goal[name]=val
    def palm_local(self,s,d=None):
        d=self.d if d is None else d; R=d.xmat[self.torso].reshape(3,3); site=self.sites[s]
        return R.T@(d.site_xpos[site]-d.xpos[self.torso]),R.T@d.site_xmat[site].reshape(3,3)
    def calibrate(self,s,p,R):
        pos,ori=self.palm_local(s); self.neutral[s]=(p.copy(),R.copy(),pos.copy(),ori.copy())
    def lost(self,s):
        # Freeze the last bounded setpoint, require a new relative reference when tracking returns.
        self.enabled[s]=False; self.neutral[s]=None
    def leap(self,s,p,R,curls,move_arm=True):
        if self.neutral[s] is None:self.calibrate(s,p,R)
        self.enabled[s]=True
        if self.gripper:
            self.gripper_command(s,float(curls[0]))
        else:
            self.goal.update(finger_targets(s,np.asarray(curls)*np.asarray(self.cfg['finger_closure_fraction']),self.info))
        if not move_arm:return
        p0,R0,r0,A0=self.neutral[s]; C=LEAP_TO_ROBOT
        pos=r0+self.cfg['leap_position_gain']*(C@(p-p0)); ori=C@R@R0.T@C.T@A0
        self.ik(s,pos,ori)
    def gripper_command(self,side,closure):
        # q=0 corresponds to closed, increasing q opens both opposing jaws.
        # 5 mm minimum per jaw avoids the overlapping convex collision hulls.
        for k in (1,2):
            name=f'{side}_dex1_finger_joint_{k}'
            lo,hi=self.info[name]['range']; lo=max(lo,.005)
            self.goal[name]=float(hi-(hi-lo)*np.clip(closure,0.,1.))
    def ik(self,s,pos,ori):
        m,d=self.m,self.ik_data; d.qpos[:]=self.d.qpos; d.qvel[:]=0
        names=self.arm[s]; qids=np.array([self.idx[n][1] for n in names]); vids=np.array([self.idx[n][2] for n in names]); limits=np.array([self.info[n]['range'] for n in names]); d.qpos[qids]=[self.goal[n] for n in names]; site=self.sites[s]
        jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv)); weight=self.cfg['ik_orientation_weight']
        for _ in range(self.cfg['ik_iterations']):
            mj.mj_kinematics(m,d); mj.mj_comPos(m,d); T=d.xmat[self.torso].reshape(3,3); actual=d.site_xmat[site].reshape(3,3)
            pe=d.xpos[self.torso]+T@pos-d.site_xpos[site]; desired=T@ori
            # SO(3) logarithm via MuJoCo quaternion difference, then rotate local error to world.
            q1=np.zeros(4); q2=np.zeros(4); er=np.zeros(3); mj.mju_mat2Quat(q1,desired.ravel()); mj.mju_mat2Quat(q2,actual.ravel()); mj.mju_subQuat(er,q1,q2); er=actual@er
            if np.linalg.norm(pe)<.002 and np.linalg.norm(er)<.02:break
            mj.mj_jacSite(m,d,jp,jr,site); J=np.vstack([jp[:,vids],weight*jr[:,vids]]); error=np.r_[np.clip(pe,-.15,.15),weight*er]; delta=dls(J,error,self.cfg['ik_damping']); delta=np.clip(delta,-self.cfg['ik_max_step'],self.cfg['ik_max_step']); d.qpos[qids]=np.clip(d.qpos[qids]+delta,limits[:,0],limits[:,1])
        for name,q in zip(names,d.qpos[qids]):self.goal[name]=float(q)
    def apply(self,dt):
        m,d=self.m,self.d; d.ctrl[:]=0
        wt=wheel_targets(*self.cmd,self.radius,self.track)
        for name,w in zip(self.wheels,wt):
            j,q,v,a=self.idx[name]; limit=self.info[name]['effort']; w=np.clip(w,-self.info[name]['velocity'],self.info[name]['velocity']); d.ctrl[a]=np.clip(self.cfg['wheel_kv']*(w-d.qvel[v]),-limit,limit)
        for name in self.goal:
            j,q,v,a=self.idx[name]; info=self.info[name]; lo,hi=info['range']; vmax=info['velocity']; effort=info['effort']; target=np.clip(self.goal[name],lo,hi)
            # More conservative command slew than mechanical limit for upper body.
            rate=min(vmax, .05 if name in self.lift else 3. if name.split('_')[1].isdigit() else 1.8)
            self.target[name]+=float(np.clip(target-self.target[name],-rate*dt,rate*dt))
            if name in self.lift:
                # Speed reference bounded by the URDF, without the previous
                # discontinuous cutoff to zero force during overspeed.
                error=float(self.target[name]-d.qpos[q])
                vref=float(np.clip(self.lift_kp/self.lift_kv*error,-vmax,vmax))
                bias=float(d.qfrc_bias[v])
                integral=self.lift_i[name]
                raw=bias+self.lift_kv*vref+integral
                # Anti-windup: integrate only near a fixed target, away from
                # mechanical stops, and while motor/command are unsaturated.
                if (abs(self.goal[name]-self.target[name])<1e-7
                    and abs(error)<.025 and abs(d.qvel[v])<.04
                    and abs(self.lift_kp*error)<self.lift_kv*vmax
                    and lo+.0005<d.qpos[q]<hi-.0005
                    and abs(raw)<effort-1.0
                    and abs(d.actuator_force[a])<effort-1.0):
                    integral=float(np.clip(integral+self.lift_ki*error*dt,-self.lift_i_max,self.lift_i_max))
                # Prevent a stored offset from continuing to push into a stop.
                if (d.qpos[q]>=hi-.0005 and integral>0) or (d.qpos[q]<=lo+.0005 and integral<0):
                    integral=0.
                self.lift_i[name]=integral
                # Actual motor force = ctrl - kv*qvel, clipped by MJCF forcerange.
                d.ctrl[a]=np.clip(bias+self.lift_kv*vref+integral,-effort,effort)
                continue
            elif '_dex1_finger_joint_' in name:
                # Native damping, effort limited by official URDF.
                d.ctrl[a]=np.clip(self.grip_kp*(self.target[name]-d.qpos[q])+d.qfrc_bias[v],-effort,effort)
                continue
            elif name.split('_')[1].isdigit():kp,kd=1.5,.035
            elif 'wrist_' in name:kp,kd=18.,1.
            else:kp,kd=65.,4.
            torque=kp*(self.target[name]-d.qpos[q])-kd*d.qvel[v]+d.qfrc_bias[v]
            # Mechanical velocity limit is applied to target; braking also limits overspeed tendency.
            if d.qvel[v]>vmax:torque=min(torque,0.)
            if d.qvel[v]<-vmax:torque=max(torque,0.)
            d.ctrl[a]=np.clip(torque,-effort,effort)
