#!/usr/bin/env python3
"""Run a bounded TCP integration test against the PyUR simulator (ROS Noetic)."""

import argparse
from bisect import bisect_right
from collections import Counter, deque
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import socket
from threading import Lock
import time
from uuid import uuid4

import rosnode
import rospy
from controller_manager_msgs.srv import SwitchController, SwitchControllerRequest
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Float64MultiArray, String


POSITION = "scaled_pos_joint_traj_controller"
VELOCITY = "joint_group_vel_controller"
SWITCH = "/robot/controller_manager/switch_controller"
MAX_SPEED = 0.1
WATCHDOG = 0.75
TWO_BLOCK_NAMES = ("mission_block", "mission_block_blue")
FIVE_BLOCK_NAMES = ("mission_block", "mission_block_yellow", "mission_block_blue",
                    "mission_block_green", "mission_block_purple")
MULTI_BLOCK_OPEN_WIDTH = 75.0


def switch_controller(service, start, stop):
    request = SwitchControllerRequest(
        start_controllers=[start], stop_controllers=[stop],
        strictness=SwitchControllerRequest.STRICT, timeout=2.0,
    )
    if not service(request).ok:
        raise RuntimeError(f"Could not switch from {stop} to {start}")


def classify_commands(commands, steps):
    """Classify observable transitions, leaving ambiguous or incomplete traces unresolved."""
    timestamps = [step[0] for step in steps]
    boundaries = [bisect_right(timestamps, stamp) for stamp, _, _ in commands]
    outcomes = [("unresolved", None, None)] * len(commands)
    pending_targets = set()
    for i, (_, target, seq) in enumerate(commands):
        start = boundaries[i]
        end = boundaries[i + 1] if i + 1 < len(commands) else len(steps)
        if start and target != steps[start - 1][2] and target not in pending_targets:
            for index in range(start, end):
                if steps[index][2] != target:
                    continue
                if steps[index][1] - steps[start - 1][1] == index - start + 1:
                    if seq is not None:
                        count = index - start
                        outcomes[i] = ("delayed" if count else "on_time", count, steps[index])
                    pending_targets.clear()
                break
        if start == end or outcomes[i][2] is None:
            pending_targets.add(target)

    next_application = None
    for i in reversed(range(len(commands))):
        _, target, seq = commands[i]
        _, _, applied = outcomes[i]
        if applied is not None:
            next_application = bisect_right(timestamps, applied[0]) - 1
        elif seq is not None and next_application is not None:
            start = boundaries[i]
            last = next_application
            if (start and start <= last and steps[start - 1][2] != target
                    and steps[last][1] - steps[start - 1][1] == last - start + 1
                    and all(step[2] != target for step in steps[start:last + 1])):
                outcomes[i] = ("dropped", None, None)
    return outcomes


class CommandStateLog:
    """Compare ROS velocity publishes with the targets used in completed physics steps."""

    def __init__(self, stream, joints):
        self.stream = stream
        self.session = uuid4().hex
        self.writer = csv.writer(stream)
        self.writer.writerow(["session", "sequence", "ros_publish_wall_s", "applied_wall_s",
                              "joint_names", "q_applied_rad", "command_outcome",
                              "steps_using_previous_target", "publish_to_apply_ms", "ros_command_callback_wall_s"])
        stream.flush()
        simulator_joints = rospy.get_param("/bullet_ros/joint_names").split(";")
        self.order = [simulator_joints.index(name) for name in joints]
        self.joint_names = json.dumps(joints)
        self.commands = []
        self.steps = []
        self.feedback_samples = deque(maxlen=128)
        self.lock = Lock()
        self.subscriber = rospy.Subscriber("/bullet_ros/command_state", Float64MultiArray,
                                           self.capture, queue_size=100)
        self.feedback_subscriber = rospy.Subscriber("/bullet_ros/feedback_trace", Float64MultiArray,
                                                    self.capture_feedback, queue_size=100)

    def capture_feedback(self, message):
        data = message.data
        if len(data) == 14:
            key = tuple(data[2 + i] for i in self.order) + tuple(data[8 + i] for i in self.order)
            with self.lock:
                self.feedback_samples.append((key, data[0], data[1]))

    def feedback_times(self, state):
        ros_stamp = state.get("ros_published")
        if ros_stamp is None:
            return {}
        key = tuple(state["q"] + state["qd"])
        with self.lock:
            candidates = [(sample, publish) for values, sample, publish in self.feedback_samples
                          if values == key and 0 <= ros_stamp - publish <= 0.15]
        times = {"ros_feedback_publish_wall_s": ros_stamp}
        if len(candidates) == 1:
            times["pybullet_feedback_sample_wall_s"], times["pybullet_feedback_publish_wall_s"] = candidates[0]
        return times

    def publish(self, publisher, command, seq):
        with self.lock:
            self.commands.append((time.monotonic(), tuple(command), seq))
            publisher.publish(Float64MultiArray(data=command))

    def capture(self, message):
        data = message.data
        if len(data) not in (14, 15):
            return
        with self.lock:
            if not self.stream.closed:
                target = tuple(data[7 + i] for i in self.order)
                positions = [data[1 + i] for i in self.order]
                self.steps.append((data[0], int(data[13]), target, positions, data[14] if len(data) == 15 else None))

    def close(self):
        self.subscriber.unregister()
        self.feedback_subscriber.unregister()
        with self.lock:
            steps = sorted(self.steps, key=lambda step: step[1])
            outcomes = classify_commands(self.commands, steps)
            counts = Counter()
            for (published, _, seq), (outcome, previous_steps, applied) in zip(self.commands, outcomes):
                if seq is None:
                    continue
                stamp = applied[0] if applied else None
                positions = json.dumps(applied[3]) if applied else None
                latency = (stamp - published) * 1000 if applied else None
                self.writer.writerow([self.session, seq, published, stamp, self.joint_names, positions,
                                      outcome, previous_steps, latency, applied[4] if applied else None])
                counts[outcome] += 1
            self.stream.close()
        total = sum(counts.values())
        if total:
            rospy.loginfo("Command outcomes (%d publishes): %s", total, ", ".join(
                f"{label}={counts[label] / total:.1%}"
                for label in ("on_time", "delayed", "dropped", "unresolved")
            ))


def exchange(connection, latest_state, joints, publisher, approach_feedback=None, close_gripper=None, *,
             carry=False, open_gripper=None, select_block=None, transfer_count=2, command_log=None):
    last_command = [0.0] * len(joints)
    time_limit = 480.0 if open_gripper else 240.0 if carry else 120.0 if approach_feedback else 30.0
    if select_block:
        time_limit *= transfer_count
    deadline = time.monotonic() + time_limit
    connection.settimeout(WATCHDOG)
    closed = False
    release_deferred_load = None

    def publish_command(command, seq=None):
        if command_log is None:
            publisher.publish(Float64MultiArray(data=command))
        else:
            command_log.publish(publisher, command, seq)

    with connection.makefile("rb") as stream:
        for seq in range(8500 * transfer_count if select_block else 5200 if open_gripper else 2600 if carry else 1000):
            if rospy.is_shutdown() or time.monotonic() >= deadline:
                break
            state = latest_state()
            if state is None or time.monotonic() - state["received"] > 0.15:
                raise RuntimeError("No fresh PyUR arm feedback")
            observation = {"q": state["q"], "qd": state["qd"], "seq": seq,
                           "names": joints, "last_command": last_command}
            if command_log is not None:
                observation.update(command_state_session=command_log.session,
                                   feedback_received_wall_s=state["received"],
                                   **command_log.feedback_times(state))
            if approach_feedback:
                observation.update(approach_feedback())
            observation["gripper_closed"] = closed
            if release_deferred_load is not None:
                observation["release_deferred_load_N"] = release_deferred_load
                release_deferred_load = None
            connection.sendall(json.dumps(observation, allow_nan=False).encode() + b"\n")
            line = stream.readline(4096)
            if not line:
                break
            if not line.endswith(b"\n"):
                raise ValueError("Invalid command framing")
            reply = json.loads(line)
            if reply.get("seq") != seq:
                raise ValueError("Command sequence does not match observation")
            if reply.get("stop") is True:
                break
            if time.monotonic() >= deadline or rospy.is_shutdown():
                break
            if "select_block" in reply:
                if select_block is None or closed:
                    raise ValueError("Block selection requires an open gripper in multi-block mode")
                last_command = [0.0] * len(joints)
                publish_command(last_command)
                select_block(reply["select_block"])
                continue
            if reply.get("close_gripper") is True:
                if close_gripper is None or closed:
                    raise ValueError("Unexpected gripper close request")
                last_command = [0.0] * len(joints)
                publish_command(last_command)
                if not close_gripper().success:
                    message = "PyUR failed to close the RG6 on the block. Check the simulator log for the grip failure."
                    connection.sendall(json.dumps({"error": message}).encode() + b"\n")
                    raise RuntimeError(message)
                closed = True
                continue
            if reply.get("open_gripper") is True:
                if open_gripper is None or not closed:
                    raise ValueError("Unexpected gripper open request")
                last_command = [0.0] * len(joints)
                publish_command(last_command)
                placement = approach_feedback()
                platform = reply.get("destination_platform")
                if platform is None:
                    load = placement["destination_load"]
                else:
                    loads = placement["blocks"][placement["active_block"]].get("platform_loads", [])
                    if type(platform) is not int or not 0 <= platform < len(loads):
                        raise ValueError("Invalid destination platform or missing simulator support feedback")
                    load = loads[platform]
                welded_release = (reply.get("welded_release") is True
                                  and placement.get("weld_attached") is True)
                if load < 0.2 and not welded_release:
                    release_deferred_load = load
                    rospy.logwarn("Release deferred: destination load %.3f N is below 0.2 N", load)
                    continue
                if not open_gripper().success:
                    raise RuntimeError("PyUR rejected the RG6 open request")
                closed = False
                continue
            command = reply["velocity"]
            if (not isinstance(command, list) or len(command) != len(joints)
                    or any(type(v) not in (int, float) or not math.isfinite(v)
                           or abs(v) > MAX_SPEED for v in command)):
                raise ValueError("Expected six finite velocities within ±0.1 rad/s")
            publish_command(command, seq)
            last_command = command


def make_approach_feedback(pick=False, place=False, active_block=None):
    import tf2_ros
    from bullet_ros_ur.msg import Collisions
    from geometry_msgs.msg import PoseArray
    from tf.transformations import quaternion_matrix
    from visualization_msgs.msg import MarkerArray

    buffer = tf2_ros.Buffer()
    listener = None if pick else tf2_ros.TransformListener(buffer)
    block = None
    blocks = None
    contacts = None
    finger_poses = None

    def capture(message):
        nonlocal block
        for marker in message.markers:
            if marker.header.frame_id == "base_link" and marker.mesh_resource.endswith("/mission_block.obj"):
                p = marker.pose.position
                block = ([p.x, p.y, p.z], time.monotonic())
                return

    def capture_blocks(message):
        nonlocal blocks
        blocks = (json.loads(message.data), time.monotonic())

    if active_block:
        subscriber = rospy.Subscriber("/bullet_ros/mission_blocks", String, capture_blocks, queue_size=1)
    else:
        subscriber = rospy.Subscriber("/other_objects", MarkerArray, capture, queue_size=1)
    contact_subscriber = None
    finger_subscriber = None
    support_subscriber = None
    destination_load = None
    welded_block = ""
    weld_subscriber = None
    if place:
        def capture_weld(message):
            nonlocal welded_block
            welded_block = message.data

        weld_subscriber = rospy.Subscriber("/bullet_ros/mission_welded_block", String, capture_weld, queue_size=1)
    if place and not active_block:
        def capture_support(message):
            nonlocal destination_load
            if math.isfinite(message.data):
                destination_load = (message.data, time.monotonic())

        support_subscriber = rospy.Subscriber("/bullet_ros/mission_destination_load", Float32,
                                             capture_support, queue_size=1)
    if pick:
        def capture_contacts(message):
            nonlocal contacts
            forces = {}
            for name, link, force in zip(message.obj_names, message.robot_links, message.forces):
                if math.isfinite(force) and force > 0:
                    key = (name, link)
                    forces[key] = forces.get(key, 0.0) + force
            contacts = (forces, time.monotonic())

        contact_subscriber = rospy.Subscriber("/bullet_ros/collisions", Collisions,
                                              capture_contacts, queue_size=1)

        def capture_fingers(message):
            nonlocal finger_poses
            if message.header.frame_id == "base_link" and len(message.poses) == 2:
                finger_poses = (message.poses, time.monotonic())

        finger_subscriber = rospy.Subscriber("/bullet_ros/mission_fingers", PoseArray,
                                             capture_fingers, queue_size=1)

    def read(timeout=0.2):
        frames = ("left_inner_finger", "right_inner_finger")
        if pick:
            deadline = time.monotonic() + timeout
            while True:
                now = time.monotonic()
                sample = finger_poses
                block_sample = blocks if active_block else block
                fingers_fresh = sample is not None and now - sample[1] <= 0.25
                block_fresh = block_sample is not None and now - block_sample[1] <= 0.25
                if fingers_fresh and block_fresh:
                    break
                if now >= deadline or rospy.is_shutdown():
                    if not fingers_fresh:
                        raise RuntimeError("No fresh PyBullet RG6 finger poses. Check the mission scene.")
                    raise RuntimeError("No fresh mission block feedback. Check the simulator scene.")
                time.sleep(0.01)
            poses = [(pose.position, pose.orientation) for pose in sample[0]]
        else:
            latest = [buffer.lookup_transform("base_link", frame, rospy.Time(0), rospy.Duration(timeout))
                      for frame in frames]
            stamp = min(transform.header.stamp for transform in latest)
            age = (rospy.Time.now() - stamp).to_sec()
            if age > 0.5:
                raise RuntimeError(f"Stale RG6 finger transforms ({age:.3f} s old)")
            transforms = [buffer.lookup_transform("base_link", frame, stamp, rospy.Duration(0.2)).transform
                          for frame in frames]
            poses = [(transform.translation, transform.rotation) for transform in transforms]
        block_name = active_block() if active_block else "mission_block"
        sample = blocks if active_block else block
        if sample is None or time.monotonic() - sample[1] > 0.25:
            raise RuntimeError("No fresh mission block feedback. Check the simulator scene.")
        fingers = []
        pads = []
        for p, r in poses:
            fingers.append((p.x, p.y, p.z))
            if pick:
                axis = quaternion_matrix((r.x, r.y, r.z, r.w))[:3, 2]
                # RG6 finger mesh extends about 67 mm along local +Z.
                pads.append([value + 0.045 * direction
                             for value, direction in zip(fingers[-1], axis)])
        opening = math.sqrt(sum((left - right) ** 2 for left, right in zip(*fingers)))
        if not pick and opening < 0.065:
            raise RuntimeError(f"Simulated RG6 finger-frame separation too small: {opening * 1000:.1f} mm")
        center = [(left + right) / 2 for left, right in zip(*fingers)]
        if active_block:
            block_states = sample[0]
            result = {
                "active_block": block_name,
                "blocks": block_states,
                "block_center_base_link": block_states[block_name]["position"],
                "destination_load": block_states[block_name]["destination_load"],
            }
        else:
            result = {"block_center_base_link": sample[0]}
        result["grasp_center_base_link"] = center
        if pick:
            contact_sample = contacts
            forces = {}
            if contact_sample is not None and time.monotonic() - contact_sample[1] <= 0.25:
                forces = {link: force for (name, link), force in contact_sample[0].items()
                          if name == block_name}
            per_jaw = [forces.get(frame, 0.0) for frame in frames]
            result.update(
                pad_center_base_link=[(left + right) / 2 for left, right in zip(*pads)],
                finger_separation=opening,
                block_contact_links=sorted(forces),
                per_jaw_force=per_jaw,
                bilateral_contact=min(per_jaw) >= 0.1,
            )
        if place and not active_block:
            load = destination_load
            if load is None or time.monotonic() - load[1] > 0.25:
                raise RuntimeError("No fresh destination load. Restart the mission simulator.")
            result["destination_load"] = load[0]
        if place:
            result["weld_attached"] = welded_block == block_name
        return result

    return read, (listener, subscriber, contact_subscriber, finger_subscriber, support_subscriber, weld_subscriber)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--grip-force", type=float, default=100.0,
                        help="Simulated RG6 close force setting for --pick and --carry")
    parser.add_argument("--state-mismatch", action="store_true",
                        help="Record the simulated joint state at matched velocity changes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--approach", action="store_true", help="Include RG6 and block feedback")
    mode.add_argument("--pick", action="store_true", help="Allow one RG6 close during PickLift")
    mode.add_argument("--carry", action="store_true", help="Allow a continuous PickLift and carry session")
    mode.add_argument("--place", action="store_true", help="Allow pick, carry, and a supported release")
    mode.add_argument("--two-block", action="store_true", help="Allow two identified block transfers")
    mode.add_argument("--five-block", action="store_true", help="Allow five identified block transfers")
    parser.add_argument("--rounds", type=int, default=1, help="Number of five-block color rounds")
    args = parser.parse_args()
    if args.rounds < 1 or (args.rounds != 1 and not args.five_block):
        parser.error("--rounds must be positive and multiple rounds require --five-block")
    multi_block = args.two_block or args.five_block
    block_names = FIVE_BLOCK_NAMES if args.five_block else TWO_BLOCK_NAMES
    args.place = args.place or multi_block
    if not 0 < args.grip_force <= 180.0:
        parser.error("--grip-force must be greater than 0 and at most 180")

    rospy.init_node("pyur_mpc_test_bridge")
    if "/pyUR" not in rosnode.get_node_names():
        raise RuntimeError("Start the PyUR simulator on this ROS master first")
    rospy.wait_for_service(SWITCH, timeout=5)
    joints = rospy.get_param(f"/robot/{VELOCITY}/joints")
    if len(joints) != 6 or len(set(joints)) != 6:
        raise ValueError("Expected six distinct arm joints")
    state = None
    use_sim_time = rospy.get_param("/use_sim_time", False)

    def capture(message):
        nonlocal state
        position = dict(zip(message.name, message.position))
        velocity = dict(zip(message.name, message.velocity))
        if all(name in position and name in velocity for name in joints):
            q = [position[name] for name in joints]
            qd = [velocity[name] for name in joints]
            if all(math.isfinite(value) for value in q + qd):
                received = time.monotonic()
                age = time.time() - message.header.stamp.to_sec()
                ros_published = received - age if not use_sim_time and 0 <= age <= 0.15 else None
                state = {"q": q, "qd": qd, "received": received, "ros_published": ros_published}

    feedback = rospy.Subscriber("/robot/joint_states", JointState, capture, queue_size=1)
    approach_feedback = None
    close_gripper = None
    open_gripper = None
    select_block = None
    active_block = block_names[0]
    if multi_block:
        def select_block(name):
            nonlocal active_block
            if name not in block_names:
                raise ValueError(f"Unknown block target: {name!r}")
            active_block = name
    if args.approach or args.pick or args.carry or args.place:
        from bullet_ros_ur.srv import grip

        approach_feedback, approach_subscriptions = make_approach_feedback(
            not args.approach, args.place, (lambda: active_block) if multi_block else None
        )
        grip_service = "/robot/ur_hardware_interface/grip"
        rospy.wait_for_service(grip_service, timeout=5)
        gripper = rospy.ServiceProxy(grip_service, grip)
        open_width = MULTI_BLOCK_OPEN_WIDTH if multi_block else 150.0
        if args.approach or args.place:
            if not gripper(open_width, 100.0).success:
                raise RuntimeError("Could not open the simulated RG6 gripper")
        if not args.approach:
            def close_gripper():
                if multi_block:
                    rospy.set_param("/pyUR/mission_active_block", active_block)
                rospy.loginfo("Closing simulated RG6 with force setting %.1f", args.grip_force)
                return gripper(0.0, args.grip_force)
            if args.place:
                def open_gripper():
                    return gripper(open_width, 100.0)
    publisher = rospy.Publisher("/joint_group_vel_controller/command", Float64MultiArray,
                                queue_size=1)
    service = rospy.ServiceProxy(SWITCH, SwitchController)
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.bind, args.port))
        server.listen(1)
        server.settimeout(1.0)
        if approach_feedback:
            approach_feedback(timeout=5.0)
        rospy.loginfo("Waiting for MPC client on %s:%d", args.bind, args.port)
        while not rospy.is_shutdown():
            try:
                connection, _ = server.accept()
                break
            except socket.timeout:
                continue
        else:
            return

        with connection, ExitStack() as stack:
            if approach_feedback:
                approach_feedback(timeout=3.0)
            command_log = None
            if args.state_mismatch:
                suffix = "five_blocks" if args.five_block else "two_blocks" if args.two_block else "latest"
                path = Path(__file__).resolve().parent / "timing" / f"pyur_command_state_{suffix}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                command_log = CommandStateLog(stack.enter_context(path.open("w", newline="")), joints)
                stack.callback(command_log.close)
                ready_by = time.monotonic() + 3.0
                while not command_log.subscriber.get_num_connections():
                    if rospy.is_shutdown() or time.monotonic() >= ready_by:
                        raise RuntimeError("No PyBullet command-state publisher. Restart the simulator with the updated code.")
                    time.sleep(0.01)
                rospy.loginfo("PyUR command-state CSV: %s", path)
            switch_controller(service, VELOCITY, POSITION)
            try:
                ready_by = time.monotonic() + 3.0
                while not publisher.get_num_connections() or state is None:
                    if rospy.is_shutdown() or time.monotonic() >= ready_by:
                        raise RuntimeError("PyUR joint feedback or velocity controller unavailable")
                    time.sleep(0.01)
                exchange(connection, lambda: state, joints, publisher, approach_feedback,
                         close_gripper, carry=args.carry or args.place, open_gripper=open_gripper,
                         select_block=select_block, transfer_count=len(block_names) * args.rounds, command_log=command_log)
            finally:
                try:
                    stop_command = [0.0] * len(joints)
                    if command_log is None:
                        publisher.publish(Float64MultiArray(data=stop_command))
                    else:
                        command_log.publish(publisher, stop_command, seq=None)
                    time.sleep(0.1)
                finally:
                    switch_controller(service, POSITION, VELOCITY)
                    feedback.unregister()


if __name__ == "__main__":
    main()
