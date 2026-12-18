import unittest,numpy as np
from dry_run import plan_motion,validate_plan
class Tests(unittest.TestCase):
 def test_unwind_has_no_jump_and_pauses_other_joints(self):
  start=np.zeros(5);q=np.array([[0,0,0,0,179.8],[1,1,1,1,179.9],[1.1,1.1,1.1,1.1,-179.9],[2,2,2,2,-179.]])
  p=plan_motion(start,np.arange(4)*.02,q,np.array([[-180,180]]*5))
  validate_plan(p,np.array([[-180,180]]*5))
  ids=np.where(p['phase']=='unwind')[0];self.assertGreater(len(ids),1)
  self.assertGreater(p['degrees'][ids[0],4],179)
  self.assertLess(p['degrees'][ids[-1],4],-179)
  np.testing.assert_allclose(p['degrees'][ids,:4],np.tile(q[1,:4],(len(ids),1)))
 def test_rejects_other_joint_limit_violation(self):
  with self.assertRaises(ValueError):plan_motion(np.zeros(5),[0,.02],np.ones((2,5))*200,np.array([[-180,180]]*5))
 def test_start_and_finish(self):
  q=np.array([[1,2,3,4,5],[2,3,4,5,6.]])
  p=plan_motion(np.zeros(5),[0,.02],q,np.array([[-180,180]]*5))
  np.testing.assert_allclose(p['degrees'][0],0)
  np.testing.assert_allclose(p['degrees'][-1],q[-1])
 def test_invalid_times(self):
  with self.assertRaises(ValueError):plan_motion(np.zeros(5),[0,0],np.zeros((2,5)),np.array([[-180,180]]*5))

class ExecutionTests(unittest.TestCase):
 def test_tracking_fault_requests_hold_and_preloads_before_torque(self):
  from unittest.mock import patch
  from types import SimpleNamespace
  from tempfile import TemporaryDirectory
  from pathlib import Path
  import sys
  sys.path.insert(0,str(Path(__file__).resolve().parent))
  import read_arm
  from dry_run import execute
  names=(*read_arm.JOINT_NAMES,'gripper')
  class Bus:
   is_calibrated=True
   def __init__(self):self.writes=[]
   def sync_read(self,reg,normalize=True,num_retry=0):return {n:(10. if normalize else 2000) for n in names}
   def read(self,reg,n,normalize=False):return {'Torque_Enable':0,'Operating_Mode':0,'Present_Voltage':120,'Present_Temperature':30}[reg]
   def write(self,reg,n,value,normalize=False):self.writes.append((reg,n,value))
  b=Bus();snap={'measured_raw':dict.fromkeys(names,2000),'hold_raw':dict.fromkeys(names,2000),'torque':dict.fromkeys(names,0)}
  cal={n:SimpleNamespace(range_min=1000,range_max=3000) for n in names}
  p={'degrees':np.zeros((2,5)),'phase':np.array(['hold','hold'])}
  with TemporaryDirectory() as d,patch('dry_run.time.sleep'):
   with self.assertRaisesRegex(RuntimeError,'Tracking error'):execute(b,p,snap,cal,dict.fromkeys(names,4095),Path(d)/'log.csv')
  self.assertTrue(all(x[0]=='Goal_Position' for x in b.writes[:6]))
  self.assertTrue(all(x[0]=='Torque_Enable' and x[2]==1 for x in b.writes[6:12]))
  self.assertEqual(b.writes[-6:],[('Goal_Position',n,2000) for n in names])

class RevisionTests(unittest.TestCase):
 def test_only_unwind_duration_changes(self):
  q=np.array([[0,0,0,0,179.8],[1,1,1,1,179.9],[1.1,1.1,1.1,1.1,-179.9],[2,2,2,2,-179.]])
  bounds=np.array([[-180,180]]*5)
  old=plan_motion(np.zeros(5),np.arange(4)*.02,q,bounds)
  slow=plan_motion(np.zeros(5),np.arange(4)*.02,q,bounds,unwind_time_scale=2.)
  np.testing.assert_allclose(old['degrees'][old['phase']!='unwind'],slow['degrees'][slow['phase']!='unwind'])
  self.assertGreaterEqual(sum(slow['phase']=='unwind'),2*sum(old['phase']=='unwind')-1)
  ids=np.where(slow['phase']=='unwind')[0]
  self.assertLessEqual(np.max(abs(np.diff(slow['degrees'][ids,4])))/.05,2.5)
 def test_gripper_closes_by_half_point(self):
  from types import SimpleNamespace
  from dry_run import gripper_target,gripper_goal_at
  c=SimpleNamespace(range_min=2041,range_max=3152)
  target=gripper_target(2125,c,.5)
  self.assertEqual(target,2119)
  self.assertEqual(gripper_goal_at(2125,target,0),2125)
  self.assertEqual(gripper_goal_at(2125,target,1),2122)
  self.assertEqual(gripper_goal_at(2125,target,2),target)
  self.assertEqual(gripper_target(2041,c,.5),2041)
  with self.assertRaises(ValueError):gripper_target(2125,c,-1)
 def test_invalid_unwind_scale(self):
  with self.assertRaises(ValueError):plan_motion(np.zeros(5),[0,.02],np.zeros((2,5)),np.array([[-180,180]]*5),unwind_time_scale=.5)

if __name__=='__main__':unittest.main()
