"""Run an isolated ROS soft-scene smoke test; source ROS and install/setup first."""
import subprocess,os,time,signal,json
from pathlib import Path
import cv2,numpy as np,rclpy
from sensor_msgs.msg import JointState,CompressedImage
from std_msgs.msg import Float32
from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
from rclpy.qos import qos_profile_sensor_data,QoSProfile
root=Path(__file__).resolve().parents[1];os.chdir(root);log=open('/tmp/softbody-ros-smoke.log','w')
p=subprocess.Popen(['ros2','launch','smolvla_mujoco_bridge','mujoco_bridge.launch.py','viewer:=false','robot_namespace:=smolvla_soft_validation','timing_log_period_s:=2.0'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
rclpy.init();node=rclpy.create_node('softbody_validation_listener');counts={k:0 for k in ('joint','gripper','wrist','external')};states=[];grips=[];shapes={};stamp={}
def state(msg):
 counts['joint']+=1;states.append(list(msg.position));assert len(msg.position)==6 and np.isfinite(msg.position).all()
def grip(msg):counts['gripper']+=1;grips.append(msg.data)
def camera(msg,name):
 counts[name]+=1
 im=cv2.imdecode(np.frombuffer(msg.data,np.uint8),cv2.IMREAD_COLOR);assert im.shape==(480,640,3);shapes[name]=list(im.shape);stamp[name]=(msg.header.stamp.sec,msg.header.stamp.nanosec)
subs=[node.create_subscription(JointState,'/smolvla_soft_validation/observation/joint_states',state,qos_profile_sensor_data),node.create_subscription(Float32,'/smolvla_soft_validation/observation/gripper_closedness',grip,qos_profile_sensor_data)]
for name in ('wrist','external'):subs.append(node.create_subscription(CompressedImage,f'/smolvla_soft_validation/camera/{name}/image_compressed',lambda m,n=name:camera(m,n),QoSProfile(depth=1)))
pub=node.create_publisher(Float32,'/smolvla_soft_validation/command/gripper_closedness',qos_profile_sensor_data)
start=time.monotonic();first=None
try:
 while time.monotonic()-start<22:
  if p.poll() is not None:raise RuntimeError('bridge exited: '+Path('/tmp/softbody-ros-smoke.log').read_text())
  rclpy.spin_once(node,timeout_sec=.02)
  if states:
   if first is None:first=time.monotonic()
   elapsed=time.monotonic()-first
   pub.publish(Float32(data=.6 if elapsed<5 else 0.))
 report={'counts':counts,'image_shapes':shapes,'state_finite':True,'gripper_min_max':[min(grips),max(grips)],'observed_wall_s':time.monotonic()-first}
 assert min(counts.values())>20,report
 assert max(grips)-min(grips)>.2,report
 (root/'docs/softbody-ros-smoke-20260917.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
finally:
 node.destroy_node();rclpy.shutdown();p.send_signal(signal.SIGINT)
 try:p.wait(timeout=10)
 except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=5)
 log.close()
