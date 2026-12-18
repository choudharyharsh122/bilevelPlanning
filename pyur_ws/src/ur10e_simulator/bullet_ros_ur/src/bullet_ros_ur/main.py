#!/usr/bin/env python3
import csv
import json
import threading
import time

import rospy
from pyUR.gripper import weld_cube_to_gripper
from pyUR.pyur import pyUR
from bullet_ros_ur.msg import bullet_to_ros, AirskinStatus, Collisions, ros_to_bullet, OtherObjects
import numpy as np
from controller_manager_msgs.srv import ListControllers
from sensor_msgs.msg import JointState
from std_msgs.msg import Header, String, Bool, Float32, Float64MultiArray
from bullet_ros_ur.srv import grip, gripResponse, changeObjPose, changeObjPoseResponse, activateAirskin, activateAirskinResponse
import tf.transformations as ts
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion, WrenchStamped
import os
import sys
from std_srvs.srv import SetBool, SetBoolResponse


CONTACT_ARROW_METRES_PER_NEWTON = 0.004


class BulletROS:
    def __init__(self, config):
        rospy.init_node("pyUR")
        self.client = pyUR(config=config)
        self.gripper = "rg6" in self.client.config.robot_urdf_path or "softhand" in self.client.config.robot_urdf_path

        self.R_URDFs = {}

        # UR10e joint names in the correct order
        joints = "shoulder_pan_joint;shoulder_lift_joint;elbow_joint;wrist_1_joint;wrist_2_joint;wrist_3_joint"

        # Get the joint ids of the UR10e joints
        self.joint_names = joints.split(";")
        self.joint_ids = []
        for joint in self.joint_names:
            self.joint_ids.append(self.client.find_joint_id(joint)[0])
        self.joint_names = np.array(self.joint_names)

        # Initialize the message to be published
        self.msg = bullet_to_ros()
        self.msg.positions = [0] * len(self.joint_ids)
        self.msg.velocities = [0] * len(self.joint_ids)
        self.msg.efforts = [0] * len(self.joint_ids)

        # Initialize the grip service
        if self.gripper:
            if "softhand" in self.client.config.robot_urdf_path:
                self.grip_service = rospy.Service("/robot/ur_hardware_interface/grip", grip, self.grip)
                self.MAX_WIDTH = 1
                self.MAX_FORCE = -1
            else:
                self.grip_service = rospy.Service("/robot/ur_hardware_interface/grip", grip, self.grip)
                self.MAX_WIDTH = 150
                self.MAX_FORCE = 180

        self.obj_collision_service = rospy.Service("/bullet_ros/change_obj_col", SetBool, self.change_obj_collision)

        # Initialize the initial joint angles
        init_pos = []
        for j_name in self.joint_names:
            for joint in self.client.joints:
                if j_name == joint.name:
                    if hasattr(self.client.config.initial_joint_angles, joint.name):
                        init_pos.append(np.deg2rad(getattr(self.client.config.initial_joint_angles, joint.name)))
                    else:
                        init_pos.append(0)
                    break

        # Set the joint names and initial joint angles as parameters
        rospy.set_param("/bullet_ros/joint_names", joints)
        rospy.set_param("/bullet_ros/init_pos", ";".join(map(str, init_pos)))
        self.cmd = None
        self.move_type = 0  # 0 - position, 1 - velocity

        # Initialize the finger joint state
        if self.gripper:
            if "softhand" in self.client.config.robot_urdf_path:
                self.finger_js = JointState()
                self.finger_js.header = Header()
                self.finger_js.name = ["qbhand_synergy_joint"] + [_ for _ in self.client.gripper.JOINTS]
            else:
                self.finger_js = JointState()
                self.finger_js.header = Header()
                self.finger_js.name = [self.client.gripper.control_joint_name]

        # Initialize the joint state publisher for finger joint
        self.js_pub = rospy.Publisher("/finger/joint_states", JointState, queue_size=1)

        # Initialize the skin publisher
        self.skin_pub = rospy.Publisher("/bullet_ros/airskin_status", AirskinStatus, queue_size=1)
        self.airskin_msg = AirskinStatus()
        self.airskin_msg.pressures = [0] * 11

        # Initialize the marker publisher for balls in RVIZ
        self.marker_array = MarkerArray()
        self.marker_pub = rospy.Publisher("/other_objects", MarkerArray, queue_size=1)

        # Initialize the publisher for the bullet to ros message
        self.pub = rospy.Publisher("/bullet_ros/read", bullet_to_ros, queue_size=1)
        self.step_timing_pub = rospy.Publisher("/bullet_ros/step_timing", Float64MultiArray, queue_size=100)
        self.feedback_trace_pub = rospy.Publisher("/bullet_ros/feedback_trace", Float64MultiArray, queue_size=100)
        self.command_state_pub = rospy.Publisher("/bullet_ros/command_state", Float64MultiArray, queue_size=100)

        self.collisions_pub = rospy.Publisher("/bullet_ros/collisions", Collisions, queue_size=1)
        self.mission_fingers_pub = None
        self.mission_contacts_pub = None
        self.mission_blocks_pub = None
        self.weld_id = None
        self.weld_block_name = ""
        self.weld_pub = None
        self.weld_lock = threading.Lock()
        self.midpoint_writer = None
        weld_enabled = rospy.get_param("~weld", False)
        midpoint_csv = rospy.get_param("~midpoint_csv", "")

        if getattr(self.client.config, "rg6_hold_mission_block", False):
            self.mission_finger_ids = [self.client.get_link_id(name) for name in
                                       ("left_inner_finger", "right_inner_finger")]
            self.mission_fingers_pub = rospy.Publisher("/bullet_ros/mission_fingers", PoseArray, queue_size=1)
            self.mission_contacts_pub = rospy.Publisher("/bullet_ros/mission_contacts", MarkerArray, queue_size=1)
            self.mission_block_id = next(obj_id for obj_id, name, *_ in self.client.other_objects
                                         if name == "mission_block")
            self.mission_blocks = {
                name: obj_id for obj_id, name, *_ in self.client.other_objects
                if name == "mission_block" or name.startswith("mission_block_")
            }
            if len(self.mission_blocks) > 1:
                self.mission_blocks_pub = rospy.Publisher("/bullet_ros/mission_blocks", String, queue_size=1)
                # Hold the bridge's 75 mm opening even before it connects.
                self.client.gripper.set_gripper_pose(75.0, velocity=0.5, wait=False)
            # PyUR's Y axis points opposite MuJoCo's. Descending Y orders p0, p1, p2.
            supports = [(self.client.getBasePositionAndOrientation(obj_id)[0], obj_id)
                        for obj_id, name, *_ in self.client.other_objects if name == "mission_support"]
            self.mission_platform_ids = [body for _, body in sorted(supports, key=lambda item: -item[0][1])]
            self.mission_destination_id = min(supports, key=lambda item: item[0][0])[1]
            self.mission_support_pub = rospy.Publisher("/bullet_ros/mission_destination_load", Float32, queue_size=1)
        if (weld_enabled or midpoint_csv) and self.mission_fingers_pub is None:
            raise ValueError("Weld and midpoint CSV options require an RG6 mission scene")
        if weld_enabled:
            self.weld_parent_link = self.client.get_link_id("onrobot_rg6_base_link")
            self.weld_pub = rospy.Publisher("/bullet_ros/mission_welded_block", String, queue_size=1, latch=True)
            self.weld_pub.publish(self.weld_block_name)
        if midpoint_csv:
            self.midpoint_file = open(midpoint_csv, "w", newline="")
            rospy.on_shutdown(self.close_mission_midpoint)
            self.midpoint_writer = csv.writer(self.midpoint_file)
            self.midpoint_writer.writerow([
                "step", "sim_time_s", "block_name", "weld_attached",
                "pad_midpoint_x_m", "pad_midpoint_y_m", "pad_midpoint_z_m",
                "cube_x_m", "cube_y_m", "cube_z_m",
                "pad_minus_cube_x_m", "pad_minus_cube_y_m", "pad_minus_cube_z_m",
            ])
        self.other_objects_joints = rospy.Publisher("/bullet_ros/other_objects", OtherObjects, queue_size=1)

        self.wrench_pub = rospy.Publisher("/robot/wrench", WrenchStamped, queue_size=1)
        self.wrench_compensated_pub = rospy.Publisher("/robot/wrench_compensated", WrenchStamped, queue_size=1)
        self.grip_status_pub = rospy.Publisher("/robot/ur_hardware_interface/grip_status", Bool, queue_size=0)

        # Initialize the controller service
        self.controller_srv = rospy.ServiceProxy("/robot/controller_manager/list_controllers", ListControllers)

        # Initialize the service to change the object pose
        self.free_obj_service = rospy.Service("/bullet_ros/change_obj_pose", changeObjPose, self.change_obj_pose)
        self.pad_to_activate = None
        if self.client.config.skin.use:
            self.activate_airskin_service = rospy.Service("/bullet_ros/activate_airskin", activateAirskin, self.activate_airskin_cb)
            self.airskin_ball_id = None
            self.airskin_pad_id = None
            self.airskin_effort = None
            self.airskin_effort_init = None
            self.airskin_ball_pos = None
            self.follow_pad = None
            self.increase_effort = None

        # Initialize other variables
        self.fixed_states = None
        self.last_pos_cmd = None
        self.last_skin_time = rospy.get_time()

        # Lister to ROS RobotHW interface
        self.sub = rospy.Subscriber("/bullet_ros/write", ros_to_bullet, self.read, queue_size=1)

    def change_obj_collision(self, request):
        for obj_id, obj_name, _, _, _ in self.client.other_objects:
            for finger_link_id in self.client.gripper.all_finger_links_ids:
                for obj_link_id in np.array(range(len(self.client.urdfs[obj_name].links))) - 1:
                    self.client.setCollisionFilterPair(self.client.robot, obj_id, finger_link_id, obj_link_id, request.data)
        return SetBoolResponse(success=True, message="")

    def change_obj_pose(self, request):
        """
        Change pose of other than robot object

        :param request: request fot the pose change
        :type request: bullet_ros_ur.srv.changeObjPoseRequest
        :return:
        :rtype:
        """
        # Check if the object exists
        found = False
        for obj_id, obj_name, _, _, _ in self.client.other_objects:
            if obj_name == request.name.data:
                found = True
                break
        if not found:
            rospy.logerr(f"Object {request.name.data} not found")
            return changeObjPoseResponse(0)

        # Prepare pose based on request
        if len(request.position) != 3:
            pos = [0, 0, 0]
        else:
            pos = request.position
        if len(request.orientation) != 4:
            ori = [0, 0, 0, 1]
        else:
            ori = request.orientation

        # Call bullet to change the pose
        self.client.resetBasePositionAndOrientation(obj_id, pos, ori)
        return changeObjPoseResponse(1)

    def activate_airskin_cb(self, request):
        """
        Callback for airskin activation request

        :param request: request with all the info
        :type request: bullet_ros_ur.srv.activateAirskinRequest
        :return:
        :rtype:
        """
        if not (0 <= request.effort <= 1):
            rospy.logerr("Effort must be between 0-1")
            return activateAirskinResponse(0)

        # Change 0-1 to -1 - 1 because of some magic
        self.airskin_effort = ((request.effort - 0) / (1 - 0)) * (1 - -1) + -1
        self.airskin_effort_init = self.airskin_effort
        self.pad_to_activate = request.pad_id

        # if any pad to activate
        if request.pad_id != -1:
            # find ball id (need to be done just for the first time)
            if self.airskin_ball_id is None:
                for obj_id, obj_name, _, _, _ in self.client.other_objects:
                    if obj_name == "airskin_ball":
                        break
                self.airskin_ball_id = obj_id
            # find pad id
            for link in self.client.links:
                if "airskin" in link.name and "__" not in link.name and int(link.name.split("_")[-1]) == request.pad_id:
                    #if self.airskin_pad_id is not None and self.airskin_pad_id != link.robot_link_id:
                    self.airskin_ball_pos = None
                    self.airskin_pad_id = link.robot_link_id
                    break
            self.follow_pad = request.follow
            self.increase_effort = request.increase_effort
        return activateAirskinResponse(1)

    def activate_airskin(self):
        """
        Function to activate the airskin based on variables that had been set through service

        :return:
        :rtype:
        """
        offsets = [0.1, 0.1, 0.1, 0.1, 0.1, 0.075, 0.075, 0.1, 0.1, 0.1, 0]
        # if current activation
        if self.pad_to_activate is None:
            return 0
        # deaction of the activation
        elif self.pad_to_activate == -1:
            self.pad_to_activate = None
            self.airskin_pad_id = None
            self.airskin_effort = None
            self.airskin_effort_init = None
            self.airskin_ball_pos = None
            self.increase_effort = None
            # This is just to put the ball out of view of the user
            self.client.resetBasePositionAndOrientation(self.airskin_ball_id, [0, 0, -1], [0, 0, 0, 1])
            return 0
        # Compute new ball position
        if (self.follow_pad or self.airskin_ball_pos is None or
                (self.increase_effort and self.airskin_effort < (self.airskin_effort_init+0.25) and self.airskin_effort < 1)):

            linkState = self.client.getLinkState(self.client.robot, self.airskin_pad_id, computeLinkVelocity=1, computeForwardKinematics=0)
            pos = np.array(linkState[self.client.linkInfo["WORLDPOS"]])
            ori = np.array(linkState[self.client.linkInfo["WORLDORI"]])
            R = np.eye(4)
            R[:3, :3] = np.reshape(self.client.getMatrixFromQuaternion(ori), (3, 3))
            u = np.matmul(R, np.hstack(([0, 0, 1], 1)))[:3]  # go in normal of the given link
            u /= np.linalg.norm(u)
            u *= (1-self.airskin_effort)*0.03+offsets[self.pad_to_activate]#(0.1 if self.pad_to_activate not in [10] else 0)
            pos += u
            self.airskin_ball_pos = pos
            if self.increase_effort:
                self.airskin_effort += 0.02
                self.airskin_effort = np.min([1, self.airskin_effort])
        # Set the ball position (either new or use old one)
        self.client.resetBasePositionAndOrientation(self.airskin_ball_id, self.airskin_ball_pos, [0, 0, 0, 1])

    def read(self, msg):
        """
        Function to read the message from the RobotHW interface and send it to the bullet

        :param msg: msg with velocity and joint angles
        :type msg: bullet_ros_ur.msg.ros_to_bullet
        :return:
        :rtype:
        """
        ros_command_received = time.monotonic()
        measure = self.step_timing_pub.get_num_connections() > 0
        if measure:
            started = time.perf_counter_ns()
        self.cmd = msg

        # Check which controller is running and based on that select how to move the robot (velocity or position)
        controller_info = self.controller_srv.call()
        for c in controller_info.controller:
            if c.name == "joint_group_vel_controller":
                if c.state == "running":
                    if self.move_type == 0:
                        self.last_pos_cmd = self.cmd.cmd
                    self.move_type = 1
                else:
                    if self.move_type == 1:
                        if self.last_pos_cmd is not None and np.allclose(self.last_pos_cmd, self.cmd.cmd):
                            self.move_type = 1
                        else:
                            self.last_pos_cmd = None
                            self.move_type = 0
                    else:
                        self.move_type = 0
                break

        # Main loop - > call bullet movement function, update simulation, read new state, activate airskin and send all
        target = self.move()
        with self.weld_lock:
            command_state = None
            if target is not None and self.command_state_pub.get_num_connections():
                positions = [state[0] for state in self.client.getJointStates(self.client.robot, self.joint_ids)]
                command_state = [time.monotonic(), *positions, *target]
            step_ms = self.client.update_simulation(None, measure_step=measure)
            if command_state is not None:
                self.command_state_pub.publish(Float64MultiArray(data=[*command_state, self.client.steps_done, ros_command_received]))
            if self.midpoint_writer is not None and not self.midpoint_file.closed:
                self.log_mission_midpoint()
        sample_time = time.monotonic()
        self.read_state()
        if self.gripper:
            self.send_finger_joint()
        self.activate_airskin()
        if self.client.config.skin.use and rospy.get_time() - self.last_skin_time > self.client.config.skin.period:
            self.send_skin()
            self.last_skin_time = rospy.get_time()
        self.publish_other_objects()
        self.publish_collision_forces()
        if self.mission_fingers_pub is not None:
            poses = PoseArray(header=Header(stamp=rospy.Time.now(), frame_id="base_link"))
            for link_id in self.mission_finger_ids:
                state = self.client.getLinkState(self.client.robot, link_id)
                poses.poses.append(Pose(Point(*state[self.client.linkInfo["URDFPOS"]]),
                                        Quaternion(*state[self.client.linkInfo["URDFORI"]])))
            self.mission_fingers_pub.publish(poses)
            support_contacts = self.client.getContactPoints(self.mission_block_id, self.mission_destination_id)
            self.mission_support_pub.publish(Float32(sum(hit[self.client.contactPoints["FORCE"]]
                                                          for hit in support_contacts)))
            if self.mission_blocks_pub is not None:
                blocks = {}
                for name, body in self.mission_blocks.items():
                    position, orientation = self.client.getBasePositionAndOrientation(body)
                    loads = {
                        support: sum(hit[self.client.contactPoints["FORCE"]]
                                     for hit in self.client.getContactPoints(body, support))
                        for support in self.mission_platform_ids
                    }
                    blocks[name] = {
                        "position": position,
                        "orientation": orientation,
                        "destination_load": loads[self.mission_destination_id],
                        "platform_loads": list(loads.values()),
                    }
                self.mission_blocks_pub.publish(String(data=json.dumps(blocks)))
        self.publish_wrench()
        #self.publish_grip_status()
        publish_time = time.monotonic()
        self.pub.publish(self.msg)
        if self.feedback_trace_pub.get_num_connections():
            self.feedback_trace_pub.publish(Float64MultiArray(
                data=[sample_time, publish_time, *self.msg.positions, *self.msg.velocities]))
        if step_ms is not None:
            finished = time.perf_counter_ns()
            self.step_timing_pub.publish(Float64MultiArray(
                data=[finished / 1e9, step_ms, (finished - started) / 1e6]
            ))

    def publish_wrench(self):
        """
        Function to publish the wrench of the end effector

        :return:
        :rtype:
        """
        wrench = self.client.wrench
        msg = WrenchStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "wrist_ft_sensor"
        msg.wrench.force.x = wrench[0]
        msg.wrench.force.y = wrench[1]
        msg.wrench.force.z = wrench[2]
        msg.wrench.torque.x = wrench[3]
        msg.wrench.torque.y = wrench[4]
        msg.wrench.torque.z = wrench[5]
        self.wrench_pub.publish(msg)

        wrench_comp = self.client.wrench_compensated
        msg = WrenchStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "wrist_ft_sensor"
        msg.wrench.force.x = wrench_comp[0]
        msg.wrench.force.y = wrench_comp[1]
        msg.wrench.force.z = wrench_comp[2]
        msg.wrench.torque.x = wrench_comp[3]
        msg.wrench.torque.y = wrench_comp[4]
        msg.wrench.torque.z = wrench_comp[5]
        self.wrench_compensated_pub.publish(msg)

    def publish_grip_status(self):
        self.grip_status_pub.publish(True)

    def publish_collision_forces(self):
        msg = Collisions()
        show_contacts = self.mission_contacts_pub is not None and self.mission_contacts_pub.get_num_connections()
        markers = MarkerArray()
        contact_fields = self.client.contactPoints
        header = Header(stamp=rospy.Time.now(), frame_id="base_link") if show_contacts else None
        for obj_id, obj_name, _, _, _ in self.client.other_objects:
            collisions = self.client.getContactPoints(self.client.robot, obj_id)
            for contact_id, contact in enumerate(collisions):
                force = contact[contact_fields["FORCE"]]
                if force != 0:
                    msg.forces.append(force)
                    msg.obj_names.append(obj_name)
                    for link in self.client.links:
                        if link.robot_link_id == contact[contact_fields["INDEXA"]]:
                            msg.robot_links.append(link.name)
                            break
                    msg.distances.append(contact[contact_fields["DISTANCE"]])
                    if show_contacts and obj_name in self.mission_blocks:
                        finger_id = contact[contact_fields["INDEXA"]]
                        if finger_id in self.mission_finger_ids:
                            side = ("left", "right")[self.mission_finger_ids.index(finger_id)]
                            markers.markers.extend(self.mission_contact_arrows(header, side, contact_id, contact))
        if len(msg.forces) > 0:
            self.collisions_pub.publish(msg)
        if show_contacts:
            self.mission_contacts_pub.publish(markers)

    def mission_contact_arrows(self, header, side, contact_id, contact):
        fields = self.client.contactPoints
        origin = np.asarray(contact[fields["POSITIONB"]])
        # The reported normal points from body B (cube) to body A (finger).
        normal = -contact[fields["FORCE"]] * np.asarray(contact[fields["NORMAL"]])
        # For this PyBullet contact query, signed lateral terms give the force on B.
        tangent = sum(contact[fields[f"FRICTION{i}"]] * np.asarray(contact[fields[f"FRICTIONDIR{i}"]])
                      for i in (1, 2))
        for name, vector, rgb in (("normal", normal, (0.2, 0.7, 1.0)),
                                  ("friction", tangent, (1.0, 0.7, 0.1))):
            magnitude = np.linalg.norm(vector)
            if magnitude < 1e-6:
                continue
            endpoint = origin + CONTACT_ARROW_METRES_PER_NEWTON * vector
            arrow = Marker(header=header, ns=f"{side}_{name}", id=contact_id,
                           type=Marker.ARROW, action=Marker.ADD, lifetime=rospy.Duration(0.15))
            arrow.pose.orientation.w = 1.0
            arrow.points = [Point(*origin), Point(*endpoint)]
            arrow.scale.x = 0.0015
            arrow.scale.y = 0.003
            arrow.scale.z = min(0.004, 0.4 * CONTACT_ARROW_METRES_PER_NEWTON * magnitude)
            arrow.color.r, arrow.color.g, arrow.color.b = rgb
            arrow.color.a = 1.0
            yield arrow

    def publish_other_objects(self):
        """
        Function to publish other than robot objects to RVIZ

        :return:
        :rtype:
        """
        marker_id = 0
        other_objs_msg = OtherObjects()
        for obj_id, obj_name, is_fixed, color, mesh in self.client.other_objects:
            # pos, ori = self.client.getBasePositionAndOrientation(obj_id)
            #print(obj_name, self.client.getNumJoints(obj_id))
            for j in range(self.client.getNumJoints(obj_id)):
                other_objs_msg.object.append(obj_name)
                other_objs_msg.joint.append(self.client.getJointInfo(obj_id, j)[1].decode("utf-8"))
                other_objs_msg.joint_position.append(self.client.getJointState(obj_id, j)[0])


            visualData = self.client.getVisualShapeData(obj_id)

            for m in visualData:
                # Get information about individual parts of the object
                f_path = m[self.client.visualShapeData["FILE"]].decode("utf-8")

                if f_path not in self.R_URDFs:
                    # URDF rotations and translations
                    init_xyz, init_rpy, scale, link_name = self.client.find_xyz_rpy(os.path.basename(f_path),
                                                                                    urdf_name=obj_name)

                    R_urdf = np.eye(4)
                    R_urdf[:3, :3] = np.reshape(
                        self.client.getMatrixFromQuaternion(self.client.getQuaternionFromEuler(init_rpy)), (3, 3))
                    R_urdf[:3, 3] = init_xyz
                    self.R_URDFs[f_path] = R_urdf
                else:
                    R_urdf = self.R_URDFs[f_path]

                if self.client.config.show_collision:
                    f_path = f_path.replace("visual", "collision").replace(".obj", "_vhacd.obj")

                col = m[self.client.visualShapeData["COLOR"]]
                link = m[self.client.visualShapeData["LINK"]]
                link_name = os.path.basename(m[self.client.visualShapeData["FILE"]].decode("utf-8")).split(".")[0]
                # non-base links
                if link != -1:
                    # get link info
                    linkState = self.client.getLinkState(obj_id, link, computeLinkVelocity=0,
                                                         computeForwardKinematics=0)
                    # get orientation and position wrt URDF - better than in world
                    ori = linkState[self.client.linkInfo["URDFORI"]]
                    pos = linkState[self.client.linkInfo["URDFPOS"]]
                # link == -1 is base. For that, getBasePosition... needs to be used. This joint must not contain URDF visual xyz and rpy
                else:
                    pos, ori = self.client.getBasePositionAndOrientation(obj_id)

                # get ori and position as 4x4 transformation matrix
                R = np.eye(4)
                R[:3, :3] = np.reshape(self.client.getMatrixFromQuaternion(ori), (3, 3))
                R[:3, 3] = pos


                R = R @ R_urdf
                if not self.client.config.show_collision:
                    f_path = f_path.replace("collision", "visual").replace("_vhacd.obj", ".obj")

                if marker_id >= len(self.marker_array.markers):
                    marker = Marker()
                    marker.id = marker_id
                    marker_id += 1
                    marker.ns = 'mesh_marker'
                    marker.header.frame_id = "base_link"
                    marker.action = marker.ADD
                    marker.scale.x = scale
                    marker.scale.y = scale
                    marker.scale.z = scale
                    marker.color.a = 1.0
                    marker.color.r = col[0]
                    marker.color.g = col[1]
                    marker.color.b = col[2]
                    marker.type = marker.MESH_RESOURCE
                    marker.mesh_resource = "package://bullet_ros_ur/../other_meshes/" + f_path.split("/other_meshes/")[-1]
                    marker.pose.position = Point(*R[:3, 3])
                    marker.pose.orientation = Quaternion(*ts.quaternion_from_matrix(R))
                    self.marker_array.markers.append(marker)
                else:
                    self.marker_array.markers[marker_id].action = Marker.MODIFY
                    self.marker_array.markers[marker_id].pose.position = Point(*R[:3, 3])
                    self.marker_array.markers[marker_id].pose.orientation = Quaternion(*ts.quaternion_from_matrix(R))
                    marker_id += 1
            other_objs_msg.position += pos
            other_objs_msg.orientation += ori
            other_objs_msg.link.append(link_name)
        self.marker_pub.publish(self.marker_array)
        self.other_objects_joints.publish(other_objs_msg)

    def send_skin(self):
        """
        Function to send current airskin values to /airskin_status topic

        :return:
        :rtype:
        """
        noise = np.random.uniform(-1, 1, len(self.client.activated_skin))
        for pad in range(len(self.client.activated_skin)):
            # if self.client.activated_skin[self.client.sorted_skin_links[pad]] != 0:
            #     self.airskin_msg.pressures[pad] = self.client.activated_skin[self.client.sorted_skin_links[pad]] + noise[pad]
            # elif self.client.activated_skin[self.client.sorted_skin_links[pad]] == 0 and self.airskin_msg.pressures[pad] != 0:
            #     self.airskin_msg.pressures[pad] *= 0.9
            self.airskin_msg.pressures[pad] = self.client.activated_skin[self.client.sorted_skin_links[pad]] + noise[pad]
        self.skin_pub.publish(self.airskin_msg)

    def read_state(self):
        """
        Read current robot state to be sent back to RobotGH interface

        :return:
        :rtype:
        """
        state = self.client.getJointStates(self.client.robot, self.joint_ids)
        for idx, j_state in enumerate(state):
            self.msg.positions[idx] = j_state[0]
            self.msg.velocities[idx] = j_state[1]
            self.msg.efforts[idx] = j_state[3]

    def send_finger_joint(self):
        """
        Get state of finger joint and publish it

        :return:
        :rtype:
        """
        if "softhand" not in self.client.config.robot_urdf_path:
            state = self.client.getJointState(self.client.robot, self.client.gripper.finger_joint_id)
            self.finger_js.header.stamp = rospy.Time.now()
            self.finger_js.position = [state[0]]
            self.finger_js.velocity = [state[1]]
            self.finger_js.effort = [state[3]]
        else:
            state = self.client.getJointStates(self.client.robot, [self.client.gripper.finger_joint_id] + self.client.gripper.joints_ids)
            self.finger_js.header.stamp = rospy.Time.now()
            self.finger_js.position = [s[0] for s in state]
            self.finger_js.velocity = [s[1] for s in state]
            self.finger_js.effort = [s[3]*1e14 for s in state] # scale so it is simlar to the real world

        self.js_pub.publish(self.finger_js)

    def move(self):
        """
        Based on move_type (velocity or position) move the robot in the given pose or fix it in place

        :return:
        :rtype:
        """
        if self.cmd is None:
            return 0
        if self.move_type == 0:  # Position = just send directly
            self.client.move_position(self.joint_names, self.cmd.cmd, wait=False)

        elif self.move_type == 1:
            velocity = tuple(self.cmd.vel_cmd)
            moving = not np.allclose(velocity, 0.0)
            target = velocity if moving else (0.0,) * len(self.joint_ids)
            if moving:
                self.fixed_states = None
                self.client.move_velocity(self.joint_names, np.array(velocity))
            else: # all velocities 0
                if self.fixed_states is None:  # we do not know where to keep the robot
                    state = self.client.getJointStates(self.client.robot, self.joint_ids)
                    pos = np.zeros(len(self.joint_ids))
                    for idx, j_state in enumerate(state):
                        pos[idx] = j_state[0]
                    self.fixed_states = pos
                # Keep the robot on place
                self.client.move_position(self.joint_names, self.fixed_states, wait=False)
            return target

    def close_mission_midpoint(self):
        with self.weld_lock:
            self.midpoint_file.close()

    def log_mission_midpoint(self):
        pads = []
        for finger in self.mission_finger_ids:
            state = self.client.getLinkState(self.client.robot, finger)
            position, orientation = state[4:6]
            pad_direction = ts.quaternion_matrix(orientation)[:3, 2]
            pads.append(np.asarray(position) + 0.045 * pad_direction)
        midpoint = np.mean(pads, axis=0)
        step = self.client.steps_done
        timestep = self.client.config.simulation_step
        for name, body in self.mission_blocks.items():
            cube, _ = self.client.getBasePositionAndOrientation(body)
            self.midpoint_writer.writerow([
                step, step * timestep, name, int(self.weld_block_name == name),
                *midpoint, *cube, *(midpoint - cube),
            ])
        if step % max(1, round(1 / timestep)) == 0:
            self.midpoint_file.flush()

    def grip(self, request):
        """
        Grip request callback

        :param request: request to close/open the gripper
        :type request: bullet_ros_ur/srv/gripRequest
        :return:
        :rtype:
        """
        if not (0 <= request.width <= self.MAX_WIDTH):
            rospy.logerr("Width must be between 0-150")
            out = gripResponse()
            out.success = False
            return out

        if self.MAX_FORCE != -1 and not (0 < request.force <= self.MAX_FORCE):
            rospy.logerr("Force must be between 0-180")
            out = gripResponse()
            out.success = False
            return out
        if self.MAX_FORCE == -1:
            request.force = 100

        velocity = 0.5

        cur_state = self.client.getJointState(self.client.robot, self.client.gripper.finger_joint_id)[self.client.jointStates["POSITION"]]
        with self.weld_lock:
            previous_target = self.client.gripper.joint_ref.set_point
            self.client.gripper.set_gripper_pose(request.width, velocity=velocity, wait=False)
            if self.weld_id is not None and self.client.gripper.joint_ref.set_point < previous_target:
                self.client.removeConstraint(self.weld_id)
                self.weld_id = None
                self.weld_block_name = ""
                self.weld_pub.publish(self.weld_block_name)
        self.client.gripper.max_force = request.force/20

        if self.client.gripper.joint_ref.set_point < cur_state:
            closing = False
        else:
            closing = True

        mission_block = None
        if closing and getattr(self.client.config, "rg6_hold_mission_block", False):
            block_name = (rospy.get_param("~mission_active_block", "mission_block")
                          if self.mission_blocks_pub is not None else "mission_block")
            mission_block = self.mission_blocks.get(block_name)
            if mission_block is None:
                rospy.logerr("Unknown mission block: %s", block_name)
                return gripResponse(success=False)
            if mission_block is not None:
                self.client.setJointMotorControl2(
                    self.client.robot, self.client.gripper.finger_joint_id,
                    self.client.POSITION_CONTROL,
                    targetPosition=self.client.gripper.joint_ref.set_point,
                    force=self.client.gripper.max_force, maxVelocity=velocity,
                )

        num_refs = 8
        last_refs = -99*np.ones(num_refs)
        ref_id = 0
        grip_deadline = time.monotonic() + 12.0
        # wait until the gripper is closed
        while not rospy.is_shutdown():
            if mission_block is not None and time.monotonic() >= grip_deadline:
                self.client.stop_robot([self.client.gripper.control_joint_name])
                rospy.logwarn("Timed out closing the RG6 on the mission block")
                return gripResponse(success=False)

            if closing:
                touch_counter = 0
                for f_link_id in self.client.gripper.finger_links_ids:
                    bodies = {"bodyA": self.client.robot, "linkIndexA": f_link_id}
                    if mission_block is not None:
                        bodies["bodyB"] = mission_block
                    cp = self.client.getContactPoints(**bodies)
                    for c in cp:
                        if c[self.client.contactPoints["FORCE"]] > 1.5:
                            touch_counter += 1
                            break
                if touch_counter >= 2:
                    if mission_block is None:
                        rospy.logwarn("Gripper touched the object, stopping it")
                        self.client.stop_robot([self.client.gripper.control_joint_name])
                    else:
                        rospy.loginfo("RG6 holding the mission block under motor force")
                        if self.weld_pub is not None:
                            with self.weld_lock:
                                if self.weld_id is None:
                                    self.weld_id = weld_cube_to_gripper(
                                        self.client, mission_block, self.weld_parent_link
                                    )
                                    self.weld_block_name = block_name
                                    self.weld_pub.publish(self.weld_block_name)
                    break

            info = self.client.getJointState(self.client.robot, self.client.gripper.finger_joint_id)
            # if np.abs(info[self.client.jointStates["TORQUE"]]) > 3:
            #     rospy.logwarn("Gripper force is too high, stopping it")
            #     self.client.stop_robot(["finger_joint"])
            #     break
            if np.abs(info[self.client.jointStates["POSITION"]] - self.client.gripper.joint_ref.set_point) <= self.client.joint_tolerance:
                self.client.stop_robot([self.client.gripper.control_joint_name])
                break
            if (mission_block is None and last_refs[0] != -99
                    and np.allclose(last_refs, info[self.client.jointStates["POSITION"]], atol=0.001)):
                rospy.logwarn("Gripper is not moving, stopping it")
                self.client.stop_robot([self.client.gripper.control_joint_name])
                break

            last_refs[ref_id] = info[self.client.jointStates["POSITION"]]
            ref_id = (ref_id + 1) % num_refs
            rospy.sleep(0.01)

        out = gripResponse()
        out.success = True
        return out


if __name__ == "__main__":
    config = "ros.yaml"
    for arg in sys.argv:
        if "config=" in arg:
            config = arg.split("config=")[-1]
            break

    c = BulletROS(config)
    rospy.spin()
