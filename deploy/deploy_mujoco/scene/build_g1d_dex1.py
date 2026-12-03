"""Reproducible URDF assembly and explicit MJCF conversion (SI). No MuJoCo required."""
from pathlib import Path
import xml.etree.ElementTree as E
import json, math, struct, hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE/'assets/g1d'
SIDES=('left','right')

def write(root,path):
    E.indent(root); E.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

def fmt(a): return ' '.join(f'{float(x):.12g}' for x in a)
def vec(e,k,default='0 0 0'): return np.fromstring(e.get(k,default) if e is not None else default,sep=' ')
def origin(e):
    o=e.find('origin'); return vec(o,'xyz'),vec(o,'rpy')
def rot(rpy):
    x,y,z=rpy; cx,sx=np.cos(x),np.sin(x); cy,sy=np.cos(y),np.sin(y); cz,sz=np.cos(z),np.sin(z)
    return np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
def quat(rpy):
    x,y,z=rpy/2; cx,sx=np.cos(x),np.sin(x); cy,sy=np.cos(y),np.sin(y); cz,sz=np.cos(z),np.sin(z)
    return [cz*cy*cx+sz*sy*sx,cz*cy*sx-sz*sy*cx,cz*sy*cx+sz*cy*sx,sz*cy*cx-cz*sy*sx]
def stl_points(path):
    with path.open('rb') as f:
        f.read(80); n=struct.unpack('<I',f.read(4))[0]
        a=np.fromfile(f,dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attr','<u2')]),count=n)
    assert len(a)==n and n>0 and np.isfinite(a['vertices']).all(),path
    return a['vertices'].reshape(-1,3)

def assemble():
    r=E.parse(SRC/'g1/g1_d_with_dex1_1.urdf').getroot()
    r.set('name','G1_D_Dex1_1')
    for elem in list(r):
        if elem.tag=='mujoco': r.remove(elem)
    for mesh in r.iter('mesh'): mesh.set('filename','g1/'+mesh.get('filename'))
    write(r,SRC/'g1d_dex1_1.urdf'); return r

def build():
    r=assemble(); links={l.get('name'):l for l in r.findall('link')}; joints={j.get('name'):j for j in r.findall('joint')}
    bychild={j.find('child').get('link'):j for j in joints.values()}; children={n:[] for n in links}
    for c,j in bychild.items(): children[j.find('parent').get('link')].append(c)
    assert set(links)-set(bychild)=={'AGV_link'} and len(bychild)==len(links)-1
    root=E.Element('mujoco',model='g1d_dex1_1'); E.SubElement(root,'compiler',angle='radian',eulerseq='XYZ',meshdir='assets',autolimits='true',fusestatic='false',inertiafromgeom='false')
    E.SubElement(root,'option',timestep='0.002',gravity='0 0 -9.81',integrator='implicitfast',cone='elliptic')
    E.SubElement(root,'size',memory='128M'); asset=E.SubElement(root,'asset'); world=E.SubElement(root,'worldbody'); act=E.SubElement(root,'actuator'); contact=E.SubElement(root,'contact')
    E.SubElement(world,'light',pos='0 0 3',dir='0 0 -1'); E.SubElement(world,'geom',name='g1d_floor',type='plane',size='10 10 0.1',rgba='0.3 0.35 0.4 1',friction='1 0.005 0.0001')
    mesh_names={}; manifest={'joints':{},'links':{},'collision_exclusions':[]}; cluster={}; visited=set()
    wheel_pts=stl_points(SRC/'g1/meshes/Left_Wheel_Link.STL'); radius=float(np.max(np.linalg.norm(wheel_pts[:,[0,2]],axis=1)))
    track=abs(float(origin(joints['Left_Wheel_Joint'])[0][1]-origin(joints['Right_Wheel_Joint'])[0][1])); manifest.update(wheel_radius=radius,track=track)
    # Lowest official wheel/caster at q=0 (all origins have zero rpy in base assembly).
    lowest=[]
    for n in links:
        if 'wheel_link' in n.lower():
            v=links[n].find('collision/geometry/mesh'); p=stl_points(SRC/v.get('filename')); cur=n; z=0.
            while cur in bychild:
                j=bychild[cur]; z+=origin(j)[0][2]; cur=j.find('parent').get('link')
            lowest.append(z+float(p[:,2].min()))
    spawn=-min(lowest)+0.002; manifest['spawn_z']=spawn
    def body(n,parent):
        assert n not in visited; visited.add(n); l=links[n]; j=bychild.get(n); xyz,rpy=origin(j) if j is not None else (np.array([0,0,spawn]),np.zeros(3))
        b=E.SubElement(parent,'body',name=n,pos=fmt(xyz),quat=fmt(quat(rpy))); kind=j.get('type') if j is not None else 'floating'
        cluster[n]=cluster[j.find('parent').get('link')] if kind=='fixed' else n
        if j is None: E.SubElement(b,'freejoint',name='floating_base_joint')
        elif kind!='fixed':
            name=j.get('name'); axis=vec(j.find('axis'),'xyz'); axis/=np.linalg.norm(axis); lim=j.find('limit'); info={'type':kind,'axis':axis.tolist(),'parent':j.find('parent').get('link'),'child':n,'origin_xyz':xyz.tolist(),'origin_rpy':rpy.tolist()}
            attr={'name':name,'type':'slide' if kind=='prismatic' else 'hinge','axis':fmt(axis),'limited':'false' if kind=='continuous' else 'true','damping':'0.02' if name.startswith('Caster') else '0.05','armature':'0.0001'}
            if kind!='continuous':
                low,high=float(lim.get('lower')),float(lim.get('upper')); attr['range']=fmt([low,high]); info['range']=[low,high]
            E.SubElement(b,'joint',**attr)
            if lim is not None:
                effort,vel=float(lim.get('effort')),float(lim.get('velocity')); info.update(effort=effort,velocity=vel)
                if effort>0:
                    E.SubElement(act,'motor',name=name+'_motor',joint=name,gear='1',ctrllimited='true',ctrlrange=fmt([-effort,effort]),forcelimited='true',forcerange=fmt([-effort,effort])); info['actuator']=name+'_motor'
            manifest['joints'][name]=info
        i=l.find('inertial'); ip,ir=origin(i); ia=i.find('inertia').attrib; I=np.array([[float(ia['ixx']),float(ia['ixy']),float(ia['ixz'])],[float(ia['ixy']),float(ia['iyy']),float(ia['iyz'])],[float(ia['ixz']),float(ia['iyz']),float(ia['izz'])]]); R=rot(ir); I=R@I@R.T; ev=np.linalg.eigvalsh(I); assert ev[0]>0 and ev[2]<=ev[0]+ev[1],n
        mass=float(i.find('mass').get('value')); E.SubElement(b,'inertial',pos=fmt(ip),mass=str(mass),fullinertia=fmt([I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]])); manifest['links'][n]={'mass':mass,'visual':len(l.findall('visual')),'collision':len(l.findall('collision'))}
        for tag in ('visual','collision'):
            for k,g in enumerate(l.findall(tag)):
                gm=g.find('geometry/mesh'); gp,gr=origin(g); a=dict(name=f'g1d_{n}_{tag}_{k}',pos=fmt(gp),quat=fmt(quat(gr)),density='0')
                if gm is not None:
                    f=gm.get('filename'); scale=gm.get('scale','1 1 1'); key=(f,scale)
                    if key not in mesh_names:
                        mesh_names[key]='g1d_mesh_'+str(len(mesh_names)); assert (SRC/f).is_file(); E.SubElement(asset,'mesh',name=mesh_names[key],file='g1d/'+f,scale=scale)
                    a.update(type='mesh',mesh=mesh_names[key])
                else:
                    cylinder=g.find('geometry/cylinder'); assert cylinder is not None,(n,tag)
                    a.update(type='cylinder',size=fmt([float(cylinder.get('radius')),float(cylinder.get('length'))/2]))
                if tag=='visual':
                    color=g.find('material/color'); a.update(contype='0',conaffinity='0',group='2',rgba=color.get('rgba') if color is not None else '0.7 0.7 0.7 1')
                else: a.update(contype='1',conaffinity='1',group='3',rgba='0.3 0.7 0.3 0.25',friction='1 0.005 0.0001',condim='3')
                E.SubElement(b,'geom',**a)
        if n.endswith('_dex1_base_link'): E.SubElement(b,'site',name=n[:n.index('_')]+'_palm',pos='0 0 0',size='0.008',rgba='0 1 0 1')
        for c in children[n]: body(c,b)
    body('AGV_link',world); assert visited==set(links)
    # Adjacent rigid clusters: fixed attachments must not collide with their neighbours.
    edges={frozenset((cluster[j.find('parent').get('link')],cluster[c])) for c,j in bychild.items() if j.get('type')!='fixed'}
    coll=[n for n,l in links.items() if l.findall('collision')]
    for i,a in enumerate(coll):
        for b in coll[i+1:]:
            if cluster[a]==cluster[b] or frozenset((cluster[a],cluster[b])) in edges:
                E.SubElement(contact,'exclude',body1=a,body2=b); manifest['collision_exclusions'].append([a,b])
    # AGV housing wheel recesses are concave; convex hull overlaps caster assemblies.
    for n in coll:
        if n.startswith('Caster') and cluster[n]!=cluster['AGV_link'] and ['AGV_link',n] not in manifest['collision_exclusions']:
            E.SubElement(contact,'exclude',body1='AGV_link',body2=n); manifest['collision_exclusions'].append(['AGV_link',n])
    # Grasping collision hulls from the actual distal jaw components; omit internal sliding carriage.
    # Full visual geometry, inertial data and mechanical limits are preserved.
    for idx in (1,2):
        key=f'g1d_dex1_jaw_{idx}'
        E.SubElement(asset,'mesh',name=key,file=f'g1d/dex1_contact/jaw_{idx}.stl')
        for side in SIDES:
            g=next(x for x in root.iter('geom') if x.get('name')==f'g1d_{side}_dex1_finger_link_{idx}_collision_0')
            g.set('mesh',key)
    write(root,HERE/'g1d_dex1_1.xml')
    # Merge with original static environment rather than duplicate compiler/default sections.
    import copy
    metro=E.parse(HERE/'rico_scene_static.xml').getroot(); metro.set('model','rico_g1d_dex1_1'); metro.find('compiler').set('fusestatic','false'); metro.find('compiler').set('inertiafromgeom','auto'); metro.find('option').set('timestep','0.002')
    metro.find('asset').extend(copy.deepcopy(list(asset))); mb=copy.deepcopy(world.find('body')); mb.set('pos',fmt([32,0,spawn])); metro.find('worldbody').insert(0,mb)
    for sec in (act,contact):
        dst=metro.find(sec.tag)
        if dst is None: dst=E.SubElement(metro,sec.tag)
        dst.extend(copy.deepcopy(list(sec)))
    write(metro,HERE/'rico_scene_g1d_dex1_1.xml')
    (HERE/'g1d_dex1_1_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'{len(links)} links, {len(manifest["joints"])} movable joints, {len(act)} motors; radius={radius:.6f}, track={track:.4f}, spawn={spawn:.5f}')
if __name__=='__main__': build()

