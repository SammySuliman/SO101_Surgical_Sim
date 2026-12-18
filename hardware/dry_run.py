"""Pen-up position replay with an explicit, slow wrist unwind. Default: preview only."""
import argparse,csv,hashlib,io,json,math,time,zipfile
from pathlib import Path
import numpy as np

DT=.05
VMAX=5.0  # degrees/s; conservative test target, not a hardware rating
AMAX=10.0 # degrees/s²


def validate_plan(p,bounds):
 q=p['degrees'];bounds=np.asarray(bounds,float)
 if q.ndim!=2 or q.shape[1]!=5 or not np.isfinite(q).all():raise ValueError('Invalid motor targets')
 if np.any(q<bounds[:,0]-1e-8) or np.any(q>bounds[:,1]+1e-8):raise ValueError('Motor limit violation')
 v=np.diff(q,axis=0)/DT;a=np.diff(v,axis=0)/DT
 if np.max(abs(v),initial=0)>VMAX+1e-7:raise ValueError('Velocity limit violation')
 if np.max(abs(a),initial=0)>AMAX+1e-7:raise ValueError('Acceleration limit violation')
 return float(np.max(abs(v),initial=0)),float(np.max(abs(a),initial=0))


def plan_motion(start,times,targets,bounds,unwind_time_scale=1.):
 if not np.isfinite(unwind_time_scale) or unwind_time_scale<1:raise ValueError("Unwind time scale must be >=1")
 start=np.asarray(start,float);q=np.asarray(targets,float);t=np.asarray(times,float);bounds=np.asarray(bounds,float)
 if start.shape!=(5,) or q.shape!=(len(t),5) or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid trajectory or times')
 if not np.isfinite(q).all() or not np.isfinite(start).all():raise ValueError('Nonfinite trajectory')
 if np.any(q<bounds[:,0]) or np.any(q>bounds[:,1]) or np.any(start<bounds[:,0]) or np.any(start>bounds[:,1]):raise ValueError('Target outside motor limits')
 samples=[start.copy(),start.copy()];phases=['hold','hold']
 def append_curve(path,clock,label):
  path=np.asarray(path);clock=np.asarray(clock)
  if len(path)==1:return
  duration=max(float(clock[-1]-clock[0]),.5,1.875*np.max(np.sum(abs(np.diff(path,axis=0)),axis=0))/VMAX)
  if label=="unwind":duration*=unwind_time_scale
  for _ in range(30):
   count=max(2,math.ceil(duration/DT));u=np.linspace(0,1,count+1)
   s=u**3*(10+u*(-15+6*u));at=clock[0]+s*(clock[-1]-clock[0])
   values=np.column_stack([np.interp(at,clock,path[:,j]) for j in range(5)])
   trial=np.vstack((samples[-2:],values[1:],values[-1],values[-1]))
   v=np.diff(trial,axis=0)/DT;a=np.diff(v,axis=0)/DT
   ratio=max(np.max(abs(v),initial=0)/VMAX,np.sqrt(np.max(abs(a),initial=0)/AMAX))
   if ratio<=1+1e-9:
    samples.extend(values[1:]);phases.extend([label]*len(values[1:]))
    samples.extend([values[-1].copy(),values[-1].copy()]);phases.extend(['hold','hold']);return
   duration*=max(1.15,ratio*1.02)
  raise ValueError('Cannot retime within velocity/acceleration limits')
 append_curve([start,q[0]],[0,1],'approach')
 splits=np.where(abs(np.diff(q[:,4]))>=180)[0]+1
 first=0
 for boundary in [*splits,len(q)]:
  chunk=q[first:boundary];clock=t[first:boundary]
  if len(chunk)>1:append_curve(chunk,clock,'stroke')
  if boundary<len(q):
   # Pause progression and hold all other joints during the long wrist reversal.
   unwind=q[boundary-1].copy();unwind[4]=q[boundary,4]
   append_curve([q[boundary-1],unwind],[0,1],'unwind')
   append_curve([unwind,q[boundary]],[0,.1],'resume')
  first=boundary
 p={'degrees':np.array(samples),'phase':np.array(phases)};validate_plan(p,bounds);return p


def load_stroke(source,alignment,model,bounds):
 import read_arm
 with zipfile.ZipFile(source) as z:rows=list(csv.DictReader(io.StringIO(z.read('mpcc.csv').decode())))
 rows=[r for r in rows if r['stroke']=='2']
 if len({(r['env'],r['episode'],r['path']) for r in rows})!=1:raise ValueError('Expected exactly one stroke-2 episode')
 t=np.array([float(r['time_s']) for r in rows]);q=np.array([[float(r[f'qcmd{j}']) for j in range(5)] for r in rows])
 if not read_arm.within_limits(q,np.array([j['limits_rad'] for j in model['joints']])).all():raise ValueError('Simulation joint limit violation')
 raw=np.array([read_arm.motor_angles(x,alignment['zero_deg'],alignment['signs']) for x in q])
 return t,np.array([read_arm.wrap_wrist_roll(x,bounds) for x in raw])


def gripper_target(start,calibration,close_by):
 if not np.isfinite(close_by) or not 0<=close_by<=2:raise ValueError('Gripper closure must be between 0 and 2 points')
 if not calibration.range_min<=start<=calibration.range_max:raise ValueError('Gripper start outside saved range')
 return max(calibration.range_min,round(start-close_by*(calibration.range_max-calibration.range_min)/100))


def gripper_goal_at(start,finish,elapsed):
 u=min(1.,max(0.,elapsed/2.));s=u**3*(10+u*(-15+6*u))
 return round(start+s*(finish-start))


def execute(bus,plan,snapshot,calibration,resolution,log_path):
 """Execute a validated preview; stop on tracking/transport/timing faults and request a hold."""
 import read_arm
 if not bus.is_calibrated:raise ValueError('Motor calibration mismatch')
 current=bus.sync_read('Present_Position',normalize=False,num_retry=2)
 if any(abs(current[n]-snapshot['measured_raw'][n])*360/resolution[n]>1 for n in current):raise ValueError('Arm moved since preview; regenerate preview')
 for n in current:
  if bus.read('Torque_Enable',n,normalize=False)!=snapshot['torque'][n]:raise ValueError('Torque state changed since preview')
  if bus.read('Operating_Mode',n,normalize=False)!=0:raise ValueError('Not in position mode')
  if not 100<=bus.read('Present_Voltage',n,normalize=False)<=130:raise ValueError('Supply check failed')
  if bus.read('Present_Temperature',n,normalize=False)>=50:raise ValueError('Temperature check failed')
 def raw(degrees):
  result={}
  for n,d in zip(read_arm.JOINT_NAMES,degrees):
   c=calibration[n];value=round(d*resolution[n]/360+(c.range_min+c.range_max)/2)
   if not c.range_min<=value<=c.range_max:raise ValueError('Encoder target outside saved limits')
   result[n]=value
  return result
 energized=False
 grip_start=snapshot['hold_raw']['gripper']
 grip_finish=snapshot.get('gripper_goal_raw',grip_start)
 if not calibration['gripper'].range_min<=grip_finish<=grip_start<=calibration['gripper'].range_max:
  raise ValueError('Invalid preview gripper closure')
 last_grip=grip_start
 try:
  initial=raw(plan['degrees'][0]);initial['gripper']=snapshot['hold_raw']['gripper']
  for n,value in initial.items():bus.write('Goal_Position',n,value,normalize=False)
  energized=True
  for n in current:bus.write('Torque_Enable',n,1,normalize=False)
  time.sleep(.3)
  began=time.monotonic();previous=began;phase=None
  with open(log_path,'x',newline='') as f:
   w=csv.writer(f);w.writerow(['elapsed_s','phase',*[f'goal_{n}' for n in read_arm.JOINT_NAMES],*[f'measured_{n}' for n in read_arm.JOINT_NAMES],'goal_gripper','measured_gripper'])
   for i,(goal,label) in enumerate(zip(plan['degrees'],plan['phase'])):
    due=began if i==0 else previous+DT
    time.sleep(max(0,due-time.monotonic()));now=time.monotonic()
    if now-due>.15:raise RuntimeError('Command deadline missed; refusing catch-up motion')
    if label!=phase:print('Phase:',label,flush=True);phase=label
    for n,value in raw(goal).items():bus.write('Goal_Position',n,value,normalize=False)
    last_grip=gripper_goal_at(grip_start,grip_finish,i*DT)
    bus.write('Goal_Position','gripper',last_grip,normalize=False)
    observed=bus.sync_read('Present_Position',num_retry=2)
    measured=np.array([observed[n] for n in read_arm.JOINT_NAMES])
    c=calibration['gripper'];grip_percent=100*(last_grip-c.range_min)/(c.range_max-c.range_min)
    w.writerow([time.monotonic()-began,label,*goal,*measured,grip_percent,observed['gripper']]);f.flush()
    if np.max(abs(measured-goal))>5:raise RuntimeError('Tracking error exceeds 5 degrees')
    # Catch large measured moves without relying on wrapped angular differences.
    if i and np.max(abs(measured-last_measured))>5:raise RuntimeError('Unexpected measured joint jump')
    last_measured=measured;previous=now
  print('Sequence finished. Motors remain holding; physical path accuracy is not established.',flush=True)
 finally:
  if energized:
   try:
    measured=bus.sync_read('Present_Position',normalize=False,num_retry=2)
    for n,value in measured.items():bus.write('Goal_Position',n,last_grip if n=='gripper' else value,normalize=False)
    print('Requested hold at measured pose; torque remains enabled.',flush=True)
   except Exception:
    print('HOLD REQUEST FAILED: disconnect motor power if unsafe. Support arm before power removal.',flush=True)


def main():
 import read_arm
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--execute',action='store_true');p.add_argument('--confirm-clear-workspace',action='store_true')
 p.add_argument('--unwind-time-scale',type=float,default=1.)
 p.add_argument('--gripper-close-by',type=float,default=0.,help='Additional closure on the 0–100 scale (max 2)')
 p.add_argument('--port',default='/dev/ttyACM0');args=p.parse_args()
 args.output.mkdir(parents=True,exist_ok=True)
 from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
 alignment=json.loads(read_arm.DEFAULT_ALIGNMENT.read_text())
 robot=SO101Follower(SO101FollowerConfig(port=args.port,id=alignment['robot_id'],use_degrees=True));bus=robot.bus
 if hashlib.sha256(robot.calibration_fpath.read_bytes()).hexdigest()!=alignment['calibration_sha256']:raise ValueError('Calibration changed since alignment')
 resolution={n:bus.resolution(bus.motors[n].model)-1 for n in bus.motors}
 bounds=read_arm.motor_limits(robot.calibration,[resolution[n]+1 for n in read_arm.JOINT_NAMES])
 model=read_arm.load_model(read_arm.DEFAULT_MODEL)
 t,targets=load_stroke(args.source,alignment,model,bounds)
 preview=args.output/'preview.csv';metadata=args.output/'preview.json'
 bus.connect()
 try:
  if not bus.is_calibrated:raise ValueError('Calibration mismatch')
  if args.execute:
   if not args.confirm_clear_workspace:raise ValueError('Execution requires --confirm-clear-workspace and accessible power stop')
   meta=json.loads(metadata.read_text())
   if meta['source_sha256']!=hashlib.sha256(args.source.read_bytes()).hexdigest():raise ValueError('Source changed')
   if meta['calibration_sha256']!=alignment['calibration_sha256'] or meta['alignment_sha256']!=hashlib.sha256(read_arm.DEFAULT_ALIGNMENT.read_bytes()).hexdigest():raise ValueError('Alignment changed')
   rows=list(csv.DictReader(preview.open()));plan={'degrees':np.array([[float(r[n]) for n in read_arm.JOINT_NAMES] for r in rows]),'phase':np.array([r['phase'] for r in rows])}
   validate_plan(plan,bounds)
   if hashlib.sha256(preview.read_bytes()).hexdigest()!=meta['preview_sha256']:raise ValueError('Preview modified')
   execute(bus,plan,meta['snapshot'],robot.calibration,resolution,args.output/f'run_{time.time_ns()}.csv')
  else:
   if preview.exists() or metadata.exists():raise ValueError('Use a new output directory; preserve existing previews')
   measured=bus.sync_read('Present_Position',normalize=False,num_retry=2)
   torque={n:int(bus.read('Torque_Enable',n,normalize=False)) for n in bus.motors}
   hold={n:int(bus.read('Goal_Position',n,normalize=False)) if torque[n] else measured[n] for n in bus.motors}
   if any(abs(hold[n]-measured[n])*360/resolution[n]>5 for n in measured):raise ValueError('Existing hold error exceeds 5 degrees')
   start=np.array([(hold[n]-(robot.calibration[n].range_min+robot.calibration[n].range_max)/2)*360/resolution[n] for n in read_arm.JOINT_NAMES])
   plan=plan_motion(start,t,targets,bounds,unwind_time_scale=args.unwind_time_scale);v,a=validate_plan(plan,bounds)
   grip_goal=gripper_target(hold['gripper'],robot.calibration['gripper'],args.gripper_close_by)
   with preview.open('x',newline='') as f:
    w=csv.writer(f);w.writerow(['time_s','phase',*read_arm.JOINT_NAMES])
    for i,(q,label) in enumerate(zip(plan['degrees'],plan['phase'])):w.writerow([i*DT,label,*q])
   summary={'duration_s':(len(plan['degrees'])-1)*DT,'peak_deg_s':v,'peak_deg_s2':a,'phase_seconds':{str(n):float(sum(plan['phase']==n)*DT) for n in np.unique(plan['phase'])},'unwind_time_scale':args.unwind_time_scale,'gripper_close_by':args.gripper_close_by,'gripper_target_percent':100*(grip_goal-robot.calibration['gripper'].range_min)/(robot.calibration['gripper'].range_max-robot.calibration['gripper'].range_min)}
   meta={**summary,'snapshot':{'measured_raw':measured,'torque':torque,'hold_raw':hold,'gripper_goal_raw':grip_goal},'calibration_sha256':alignment['calibration_sha256'],'alignment_sha256':hashlib.sha256(read_arm.DEFAULT_ALIGNMENT.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),'preview_sha256':hashlib.sha256(preview.read_bytes()).hexdigest()}
   metadata.write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(summary,indent=2));print('PREVIEW ONLY: no motor writes. Inspect the approach and full-turn unwind clearance before execution.')
 finally:bus.disconnect(disable_torque=False)

if __name__=='__main__':main()
