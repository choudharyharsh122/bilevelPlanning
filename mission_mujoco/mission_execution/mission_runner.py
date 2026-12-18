#!/usr/bin/env python3
"""Drive a sequence of free-space PyUR reaches using the MuJoCo MPC predictor."""

import argparse
import csv
import json
import socket
import sys
import time
from math import degrees
from pathlib import Path


PULSE_PERIOD = 0.05
PULSE_CYCLES = 160
DEFAULT_OFFSETS = [(0.0, 0.0, 0.03), (0.02, 0.0, 0.03), (0.02, 0.0, 0.01)]
# PyBullet RG6 jaws sweep downward as they close. This fixture's measured
# open-jaw offset leaves both fingers room to clear the support.
RG6_OPEN_JAW_Z_OFFSET = 0.047
RG6_SINGLE_PLACE_OPEN_PAD_HEIGHT = 0.05017436
# Hold-fixture XY offset transformed from PyUR base_link into MuJoCo coordinates.
RG6_SINGLE_PLACE_XY_OFFSET = (-0.00083422, -0.00008676)
# Open pad midpoint measured above the cube before a 75 mm two-block grasp.
RG6_TWO_BLOCK_OPEN_PAD_HEIGHT = 0.01218236
GRASP_XY_TOLERANCE = 0.001
WELDED_RELEASE_HEIGHT_TOLERANCE = 0.005
RG6_TWO_BLOCK_GRASP_Z_TOLERANCE = 0.00075
TWO_BLOCK_NAMES = ("mission_block", "mission_block_blue")
TWO_BLOCK_SOURCES = {0: "p0c0", 1: "p0c1"}
TWO_BLOCK_GOAL = ("p1c1", "p1c0")
FIVE_BLOCK_NAMES = ("mission_block", "mission_block_yellow", "mission_block_blue",
                    "mission_block_green", "mission_block_purple")
FIVE_BLOCK_SOURCES = {i: f"p0c{i}" for i in range(5)}



def send(connection, seq, **fields):
    connection.sendall(json.dumps({"seq": seq, **fields}, allow_nan=False).encode() + b"\n")


def make_controller(approach=False, two_block=False, five_block=False):
    # Prefer this checkout over another installation in the Python environment.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "src"))
    import mujoco
    import numpy as np

    from mission_mujoco.controller import MPC
    from mission_mujoco.physics import Config, R_DOWN, World

    class ReachWorld(World):
        # Use the measured starting tool orientation for this free-space reach.
        orientation = R_DOWN

        def ik(self, target, q0=None, R=None):
            return super().ik(target, q0, R=self.orientation if R is None else R)

    class ReachMPC(MPC):
        def tracking(self, q, p, R, qref, target):
            orientation_in_reference_frame = R_DOWN @ self.w.orientation.T @ R
            return super().tracking(q, p, orientation_in_reference_frame, qref, target)

    supports = FIVE_BLOCK_SOURCES if five_block else TWO_BLOCK_SOURCES if two_block else (
        {0: "p0c0"} if approach else {}
    )
    world = ReachWorld(supports=supports, config=Config(dt=0.03, velocity_limit=0.1, slew=0.04))
    return mujoco, np, world, ReachMPC(world, horizon=1, maxiter=3)


def plan_two_block_swap(world):
    return plan_color_transfers(world, TWO_BLOCK_SOURCES, fixed_goal=TWO_BLOCK_GOAL)


def plan_color_transfers(world, sources, fixed_goal=None, *, platform=1, executor=None):
    from mission_mujoco.execution import Executor
    from mission_mujoco.geometry import CandidateGeometry
    from mission_mujoco.learning import Models
    from mission_mujoco.model import cells
    from mission_mujoco.planning import Planner, color_goals, order_from_supports

    if executor is None:
        executor = Executor(world, Models(), plot_dir=None, plot_mode="none")
    models = executor.models
    if executor.supports != sources:
        raise RuntimeError(f"Unexpected initial supports in the predictor: {executor.supports}")
    planner = Planner(models, geometry=CandidateGeometry(world))
    if fixed_goal is None:
        goals = color_goals(order_from_supports(sources, "color"), platform, models)
        destination_cells = [cell for cell in cells() if cell.startswith(f"p{platform}")]
    else:
        goals = [(fixed_goal, 0.0)]
        destination_cells = list(fixed_goal)
    sites = [*sources.values(), *destination_cells]
    plan, terminal = planner.solve(sources, goals, sites, anchor=executor.anchor, held=executor.held)
    kinds = ("MoveEmpty", "PickLift", "MoveHolding", "PlaceRelease")
    transfers = []
    for index in range(0, len(plan), len(kinds)):
        actions = plan[index:index + len(kinds)]
        if tuple(action[0] for action in actions) != kinds:
            raise RuntimeError(f"Expected a complete transfer, got {actions}")
        _, block, destination = actions[-1]
        if any(action[1] != block for action in actions) or actions[2][2] != destination:
            raise RuntimeError(f"Inconsistent transfer in planned actions: {actions}")
        transfers.append((block, destination))
    goal = tuple(terminal)
    if goal not in {candidate[0] for candidate in goals} or sorted(transfers) != list(enumerate(goal)):
        raise RuntimeError(f"Expected {len(sources)} direct transfers for a color goal, got {transfers}")
    print(f"{len(sources)}-block color planner actions: {plan}", flush=True)
    return executor, plan, iter(transfers)


def plan_color_rounds(world, sources, rounds):
    from mission_mujoco.learning import HiddenEvaluator
    from mission_mujoco.planning import order_from_supports

    evaluator = HiddenEvaluator()
    executor = None
    schedule = []
    for index in range(rounds):
        platform = (index + 1) % 3
        executor, _, transfers = plan_color_transfers(world, sources, platform=platform, executor=executor)
        transfers = list(transfers)
        schedule.append((platform, sources, transfers))
        sources = dict(transfers)
        executor.supports = sources
        executor.anchor = ("low", transfers[-1][1])
        leader = order_from_supports(sources, "color")[0]
        executor.models.rate_color(platform, leader, evaluator.color(platform, leader))

    # Plan before connecting so search time does not consume the TCP watchdog.
    executor.supports = schedule[0][1].copy()
    executor.anchor = ("home", None)
    return executor, iter(schedule)


def main(controller_factory=make_controller, *, description=__doc__, timing_directory=None):
    parser = argparse.ArgumentParser(description=description)
    timing_help = ("Timing CSV path, overwritten on each acados run (default: timing/mpc_timing_latest.csv, "
                   "with separate defaults for --two-block and --five-block)"
                   if timing_directory is not None
                   else "Timing CSV path (default: a new CSV in acados_mpc/timing/)")
    parser.add_argument("--timing-csv", type=Path, help=timing_help)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pulse", action="store_true", help="Test TCP with a fixed shoulder pulse")
    mode.add_argument("--approach", action="store_true", help="Run the planner's MoveEmpty approach only")
    mode.add_argument("--pick", action="store_true", help="Descend, grasp, and verify a short lift from pregrasp")
    mode.add_argument("--carry", action="store_true", help="Pick, hold for three seconds, then carry to preplace")
    mode.add_argument("--place", action="store_true", help="Approach, pick, carry, and release in one run")
    mode.add_argument("--two-block", action="store_true", help="Plan and execute the two-block color derangement")
    mode.add_argument("--five-block", action="store_true", help="Run the five-cube color derangement")
    grasp_mode = parser.add_mutually_exclusive_group()
    grasp_mode.add_argument("--baseline-grasp", action="store_true",
                            help="Use the centered grasp with no wrist tilt (default)")
    grasp_mode.add_argument("--offset-grasp", action="store_true",
                            help="Test the 47 mm, -2 degree, +3/-4 mm grasp from the sweep")
    slip_options = parser.add_mutually_exclusive_group()
    slip_options.add_argument("--slip-limit-mm", type=float,
                              help="Override the 8 mm slip limit after the hold in a PyBullet --place test")
    slip_options.add_argument("--ignore-slip", action="store_true",
                              help="Log positional slip without stopping after the hold in PyBullet --place")
    parser.add_argument("--offset", type=float, nargs=3, action="append",
                        metavar=("DX", "DY", "DZ"),
                        help="Repeat for multiple targets. Offsets are in meters from the starting tool position.")
    parser.add_argument("--rounds", type=int, default=1, help="Number of five-block color rounds")
    args = parser.parse_args()
    if args.rounds < 1 or (args.rounds != 1 and not args.five_block):
        parser.error("--rounds must be positive and multiple rounds require --five-block")
    round_number = 1
    destination_platform = 1
    multi_block = args.two_block or args.five_block
    block_names = FIVE_BLOCK_NAMES if args.five_block else TWO_BLOCK_NAMES
    block_sources = FIVE_BLOCK_SOURCES if args.five_block else TWO_BLOCK_SOURCES
    args.place = args.place or multi_block
    open_pad_height = (
        RG6_TWO_BLOCK_OPEN_PAD_HEIGHT if multi_block else 0.003 + RG6_OPEN_JAW_Z_OFFSET
    )
    carry = args.carry or args.place
    pick = args.pick or carry
    mission = args.approach or pick
    if (args.offset_grasp or args.baseline_grasp) and not pick:
        parser.error("Grasp options require --pick, --carry, or --place")
    if args.slip_limit_mm is not None and (not args.place or not 8 <= args.slip_limit_mm <= 20):
        parser.error("--slip-limit-mm requires --place and a value between 8 and 20")
    if args.ignore_slip and not args.place:
        parser.error("--ignore-slip requires --place")
    if mission and args.offset:
        parser.error("--offset is only for the free-space reach")
    controller = None if args.pulse else controller_factory(mission, args.two_block, args.five_block)
    approaching = args.approach or args.place
    grasp_orientation = None
    grasp_xy_offset = [0.003, -0.004] if args.offset_grasp else [0.0, 0.0]
    single_calibrated_place = args.place and not multi_block and not args.offset_grasp
    if single_calibrated_place:
        open_pad_height = RG6_SINGLE_PLACE_OPEN_PAD_HEIGHT
        grasp_xy_offset = RG6_SINGLE_PLACE_XY_OFFSET
    if mission:
        from run_pyur_approach import plan_approach

        if multi_block:
            from mission_mujoco.model import cells

            source_centers = cells()
            if args.five_block:
                executor, color_rounds = plan_color_rounds(controller[2], block_sources, args.rounds)
                destination_platform, block_sources, round_transfers = next(color_rounds)
                transfers = iter(round_transfers)
            else:
                executor, plan, transfers = plan_two_block_swap(controller[2])
            block, destination = next(transfers)
            approach_orientation = controller[2].orientation.copy()
        else:
            executor, plan = plan_approach(controller[2])
            _, block, _ = plan[0]
        if args.offset_grasp:
            from scipy.spatial.transform import Rotation

            world = controller[2]
            grasp_orientation = Rotation.from_euler("y", -2, degrees=True).as_matrix() @ world.orientation
            if not approaching:
                world.orientation = grasp_orientation
        if pick:
            print("Grasp: shifted (+3/-4 mm, -2 deg)" if args.offset_grasp
                  else "Grasp: baseline (centered target, no wrist tilt)", flush=True)
        if carry and not multi_block:
            kind, carry_block, destination = plan[2]
            if kind != "MoveHolding" or carry_block != block:
                raise RuntimeError(f"Expected a MoveHolding action for block {block}: {plan}")
            if args.place and plan[3] != ("PlaceRelease", block, destination):
                raise RuntimeError(f"Expected PlaceRelease after MoveHolding: {plan}")
    block_start = None
    closing = False
    contact_deadline = None
    grasp_relative = None
    hold_started = None
    next_grasp_log = 0.0
    reported_baseline_slip = False
    support_samples = 0
    release_started = None
    settled_since = None
    settled_position = None
    phases = None
    step_limit = 8500 if args.place else 2500 if carry else 900 if mission else 300
    placed = {}
    round_source_positions = {}
    if multi_block:
        step_limit *= len(block_names) * args.rounds
    targets = None
    target_index = 0
    solve_times = []
    settling_cycles = 0
    dwell = 0
    pulse_start = None

    profile_timing = timing_directory is not None
    timing_directory = timing_directory or Path(__file__).resolve().parent / "timing"
    if profile_timing and args.two_block:
        timing_name = "mpc_timing_two_blocks.csv"
    elif profile_timing and args.five_block:
        timing_name = "mpc_timing_five_blocks.csv"
    elif profile_timing:
        timing_name = "mpc_timing_latest.csv"
    else:
        timing_name = f"mpc_timing_{time.time_ns()}.csv"
    timing_path = args.timing_csv or timing_directory / timing_name
    profile_fields = getattr(controller[3], "timing_fields", ()) if controller else ()
    timing_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        connection = socket.create_connection((args.host, args.port), timeout=5.0)
    except ConnectionRefusedError:
        parser.exit(1, f"No MPC bridge accepted a TCP connection at {args.host}:{args.port}. "
                    "Start the PyUR bridge and wait for its listening message.\n")

    with connection, timing_path.open("w" if profile_timing else "x", newline="") as timing_file:
        timing = csv.writer(timing_file)
        columns = ["sequence", "phase", "mpc_solve_ms", "mujoco_step_total_ms",
                   "mujoco_step_calls", "command_sent_wall_s", "command_interval_ms"]
        if profile_timing:
            columns += ["tcp_read_ms", "client_work_ms", "tcp_send_ms", "pacing_since_previous_command_ms",
                        "mujoco_feedback_forward_ms", *profile_fields, "command_state_session",
                        "feedback_received_wall_s", "joint_names", "q_feedback_rad",
                        'pybullet_feedback_sample_wall_s', 'pybullet_feedback_publish_wall_s', 'ros_feedback_publish_wall_s']
        timing.writerow(columns)
        timing_file.flush()
        print(f"MPC timing CSV: {timing_path.resolve()}", flush=True)
        last_command_ns = None
        pacing_ns = tcp_read_ns = 0

        def pace(seconds):
            nonlocal pacing_ns
            started = time.perf_counter_ns() if profile_timing else 0
            time.sleep(seconds)
            if profile_timing:
                pacing_ns += time.perf_counter_ns() - started

        def send_command(seq, velocity):
            nonlocal last_command_ns, pacing_ns, tcp_read_ns
            send_started = time.perf_counter_ns() if profile_timing else 0
            send(connection, seq, velocity=velocity)
            sent_ns = time.perf_counter_ns()
            interval_ms = None if last_command_ns is None else (sent_ns - last_command_ns) / 1e6
            row = [seq, *command_timing, sent_ns / 1e9, interval_ms]
            if profile_timing:
                row += [tcp_read_ns / 1e6, (send_started - received_ns) / 1e6,
                        (sent_ns - send_started) / 1e6, pacing_ns / 1e6, forward_ms,
                        *[solver_timing.get(field) for field in profile_fields],
                        state.get("command_state_session"), state.get("feedback_received_wall_s"),
                        json.dumps(state["names"]), json.dumps(state["q"]),
                        state.get('pybullet_feedback_sample_wall_s'), state.get('pybullet_feedback_publish_wall_s'), state.get('ros_feedback_publish_wall_s')]
                pacing_ns = tcp_read_ns = 0
            timing.writerow(row)
            timing_file.flush()
            last_command_ns = sent_ns

        connection.settimeout(5.0)
        with connection.makefile("rb") as stream:
            for step in range(step_limit):
                read_started = time.perf_counter_ns() if profile_timing else 0
                line = stream.readline(8192)
                received_ns = time.perf_counter_ns() if profile_timing else 0
                tcp_read_ns += received_ns - read_started
                forward_ms = None
                solver_timing = {}
                if not line.endswith(b"\n"):
                    raise RuntimeError("Bridge closed the connection or sent an invalid observation")
                state = json.loads(line)
                if "error" in state:
                    raise RuntimeError(f"PyUR bridge: {state['error']}")
                seq = state["seq"]
                tick = time.monotonic()
                command_timing = [phases[target_index] if phases and target_index < len(phases) else "",
                                  None, None, None]

                if args.pulse:
                    shoulder = state["names"].index("shoulder_pan_joint")
                    position = state["q"][shoulder]
                    if pulse_start is None:
                        pulse_start = position
                    if step == PULSE_CYCLES:
                        send(connection, seq, stop=True)
                        change = position - pulse_start
                        print(f"Measured shoulder change: {change:+.4f} rad ({degrees(change):+.1f}°)")
                        return
                    command = [0.05 if name == "shoulder_pan_joint" else 0.0
                               for name in state["names"]]
                    period = PULSE_PERIOD
                else:
                    mujoco, np, world, mpc = controller
                    order = [state["names"].index(world.model.joint(j).name) for j in range(6)]
                    world.data.qpos[:6] = np.asarray(state["q"])[order]
                    world.data.qvel[:6] = np.asarray(state["qd"])[order]
                    world.last_u[:] = np.asarray(state["last_command"])[order]
                    if multi_block:
                        block_states = state.get("blocks")
                        if not isinstance(block_states, dict) or set(block_states) != set(block_names):
                            raise RuntimeError("Expected the configured blocks from the PyUR multi-block bridge")
                        for index, name in enumerate(block_names):
                            block_state = block_states[name]
                            position = np.asarray(block_state["position"]) * [-1, -1, 1]
                            x, y, z, w = block_state["orientation"]
                            # Convert base_link XYZW to MuJoCo WXYZ after a half-turn about Z.
                            world.data.joint(f"free{index}").qpos[:] = [*position, -z, -y, x, w]
                            if index in placed:
                                original, platform = placed[index]
                                load = (block_state["platform_loads"][platform] if args.rounds > 1
                                        else block_state["destination_load"])
                                if (np.linalg.norm(position - original) > 0.005
                                        or load < 0.2):
                                    raise RuntimeError(f"Previously placed block {name} moved or lost support")
                        if state["active_block"] != block_names[block]:
                            send(connection, seq, select_block=block_names[block])
                            continue
                        if args.rounds > 1:
                            loads = block_states[block_names[block]].get("platform_loads", [])
                            if len(loads) != 3:
                                raise RuntimeError("Multi-round color needs three-platform feedback from the updated simulator")
                            state["destination_load"] = loads[destination_platform]
                    weld_attached = args.place and state.get("weld_attached") is True
                    grasp_confirmed = state.get("bilateral_contact", False) or weld_attached
                    centering_grasp = pick and not approaching and not closing and target_index == 0
                    if mission:
                        # The corresponding PyUR base_link is rotated 180 degrees around Z.
                        actual_pose = np.asarray(state["grasp_center_base_link"]) * [-1, -1, 1]
                        block_pose = np.asarray(state["block_center_base_link"]) * [-1, -1, 1]
                        if not np.isfinite([actual_pose, block_pose]).all():
                            raise ValueError("Invalid RG6 or block feedback")
                        retreating_after_release = multi_block and placed and target_index == 0
                        if approaching and not retreating_after_release and actual_pose[2] - block_pose[2] < 0.085:
                            raise RuntimeError("Grasp center is too close to the block for pregrasp")
                        if block_start is None:
                            source = (round_source_positions.get(block, source_centers[block_sources[block]])
                                      if multi_block else world.blockpos(block))
                            if np.linalg.norm(block_pose - source) > 0.015:
                                raise RuntimeError("PyUR block is outside the expected source cell")
                            block_start = block_pose
                        elif not closing and np.linalg.norm(block_pose - block_start) > 0.008:
                            raise RuntimeError("The PyUR block moved before grasping")
                        if pick and not approaching:
                            if targets is None:
                                relative = actual_pose - block_pose
                                if (np.linalg.norm(relative[:2]) > 0.015
                                        or abs(relative[2] - 0.12) > 0.02
                                        or state["finger_separation"] < 0.065):
                                    raise RuntimeError("Run --approach first and leave the RG6 open at pregrasp")
                            actual_pose = np.asarray(state["pad_center_base_link"]) * [-1, -1, 1]
                            if not np.isfinite(actual_pose).all():
                                raise ValueError("Invalid RG6 pad-center feedback")
                            if not closing and actual_pose[2] - block_pose[2] < -0.006:
                                raise RuntimeError("RG6 descended below the expected grasp height")
                            if target_index == 1 and hold_started is None and np.linalg.norm(block_pose - actual_pose - grasp_relative) > 0.025:
                                raise RuntimeError("Block slipped relative to the RG6 during lift")
                        if centering_grasp:
                            grasp_target = block_pose + [
                                *grasp_xy_offset, open_pad_height
                            ]
                        world.data.joint(f"free{block}").qpos[:3] = block_pose
                    if closing and target_index >= 1:
                        world.data.qpos[6:8] = 0.038
                    elif multi_block:
                        world.data.qpos[6:8] = 0.0
                    forward_started = time.perf_counter_ns() if profile_timing else 0
                    mujoco.mj_forward(world.model, world.data)
                    if profile_timing:
                        forward_ms = (time.perf_counter_ns() - forward_started) / 1e6
                    pose, rotation = world.pose()
                    if release_started is not None and "release_deferred_load_N" in state:
                        print(f"Release deferred at {state['release_deferred_load_N']:.3f} N. "
                              "Checking destination support again.", flush=True)
                        release_started = None
                        support_samples = 0
                        connection.settimeout(5.0)
                    if release_started is not None:
                        connection.settimeout(5.0)
                        center = executor.support_center(destination)
                        horizontal = np.linalg.norm(block_pose[:2] - center[:2])
                        height = abs(block_pose[2] - center[2])
                        released = (not state["gripper_closed"] and not weld_attached
                                    and max(state["per_jaw_force"]) < 0.05
                                    and state["finger_separation"] >= 0.065)
                        if state["destination_load"] >= 0.2 and released and horizontal <= 0.018 and height <= 0.015:
                            if settled_position is None or np.linalg.norm(block_pose - settled_position) > 0.002:
                                settled_position = block_pose.copy()
                                settled_since = tick
                            elif tick - settled_since >= 1.0:
                                print(f"PlaceRelease verified at {destination}. Horizontal error "
                                      f"{horizontal * 1000:.1f} mm, vertical error {height * 1000:.1f} mm, "
                                      f"support load {state['destination_load']:.2f} N.", flush=True)
                                if multi_block:
                                    placed[block] = (block_pose.copy(), destination_platform)
                                    executor.supports[block] = destination
                                    executor.anchor = ("low", destination)
                                    following = next(transfers, None)
                                    if following is None and args.five_block:
                                        print(f"Color round {round_number}/{args.rounds} verified on platform "
                                              f"{destination_platform}.", flush=True)
                                        if round_number < args.rounds:
                                            round_number += 1
                                            round_source_positions = {
                                                index: position for index, (position, _) in placed.items()
                                            }
                                            destination_platform, block_sources, round_transfers = next(color_rounds)
                                            transfers = iter(round_transfers)
                                            following = next(transfers)
                                    if following is not None:
                                        block, destination = following
                                        placed.pop(block, None)
                                        world.orientation = approach_orientation
                                        approaching, closing = True, False
                                        targets = phases = block_start = None
                                        release_started = settled_since = settled_position = None
                                        contact_deadline = grasp_relative = hold_started = None
                                        target_index = dwell = support_samples = 0
                                        next_grasp_log = 0.0
                                        reported_baseline_slip = False
                                        send(connection, seq, select_block=block_names[block])
                                        continue
                                    if args.five_block:
                                        print(f"Five-block color task verified for {args.rounds} round(s).", flush=True)
                                    else:
                                        print("Two-block derangement verified: blue then red on platform 1.",
                                              flush=True)
                                send(connection, seq, stop=True)
                                return
                        else:
                            settled_position = None
                        if tick - release_started > 15.0:
                            raise RuntimeError(f"Cube did not settle at {destination} after release. "
                                               f"Horizontal error {horizontal * 1000:.1f} mm, "
                                               f"support load {state['destination_load']:.2f} N")
                        send_command(seq, velocity=[0.0] * 6)
                        pace(world.cfg.dt)
                        continue
                    if targets is None:
                        if approaching:
                            phases, targets = zip(*executor.move_empty_targets(block, start=actual_pose))
                            print(f"Initial MuJoCo TCP minus RG6 midpoint [m]: {pose - actual_pose}", flush=True)
                        elif pick:
                            phases = ("descend", "lift")
                            targets = [grasp_target, None]
                        else:
                            offsets = np.asarray(args.offset or DEFAULT_OFFSETS)
                            distances = np.linalg.norm(offsets, axis=1)
                            if not np.isfinite(offsets).all() or np.any(distances < 0.01) or np.any(distances > 0.05):
                                raise ValueError("Use finite target offsets between 1 and 5 cm")
                            targets = pose + offsets
                            world.orientation = rotation
                        for index, waypoint in enumerate(targets, start=1):
                            if waypoint is None:
                                continue
                            phase = f" {phases[index - 1]}" if phases else ""
                            print(f"Target {index}/{len(targets)}{phase} in MuJoCo base frame [m]: {waypoint}", flush=True)
                    if pick and closing and target_index == 0:
                        connection.settimeout(5.0)
                        if state["gripper_closed"] and grasp_confirmed:
                            grasp_relative = block_pose - actual_pose
                            targets[1] = actual_pose + [0, 0, 0.06]
                            target_index = 1
                            grasp_mode = "RG6 weld" if weld_attached else "Bilateral RG6 contact"
                            print(f"{grasp_mode} confirmed. Lifting 60 mm.", flush=True)
                        else:
                            if contact_deadline is None:
                                contact_deadline = time.monotonic() + 2.0
                            if time.monotonic() >= contact_deadline:
                                raise RuntimeError("RG6 closed without bilateral block contact. "
                                                   f"Block contact links: {state['block_contact_links']}; "
                                                   f"finger separation: {state['finger_separation'] * 1000:.1f} mm")
                            send_command(seq, velocity=[0.0] * 6)
                            pace(world.cfg.dt)
                            continue
                    if args.place and phases and phases[target_index] == "placement descent":
                        center = executor.support_center(destination)
                        height_error = abs(block_pose[2] - center[2])
                        if weld_attached:
                            ready_to_release = height_error <= WELDED_RELEASE_HEIGHT_TOLERANCE
                        else:
                            ready_to_release = state["destination_load"] >= 0.2 and height_error <= 0.015
                        if ready_to_release:
                            support_samples += 1
                            if support_samples >= 3:
                                if weld_attached:
                                    print(f"Cube is {height_error * 1000:.1f} mm from placement height. "
                                          "Opening RG6 and releasing weld.", flush=True)
                                else:
                                    print(f"Destination carries {state['destination_load']:.2f} N. Opening RG6.", flush=True)
                                platform_field = {"destination_platform": destination_platform} if args.rounds > 1 else {}
                                send(connection, seq, open_gripper=True, welded_release=weld_attached,
                                     **platform_field)
                                connection.settimeout(15.0)
                                release_started = time.monotonic()
                            else:
                                send_command(seq, velocity=[0.0] * 6)
                                pace(world.cfg.dt)
                            continue
                        support_samples = 0
                    if hold_started is not None:
                        relative = block_pose - actual_pose
                        slip = np.linalg.norm(relative - grasp_relative)
                        limit_mm = (args.slip_limit_mm or 8.0) if target_index > 1 else 8.0
                        log_only = args.ignore_slip and target_index > 1
                        exceeded = not log_only and slip * 1000 > limit_mm
                        if (log_only or limit_mm > 8) and slip > 0.008 and not reported_baseline_slip:
                            policy = "logging slip only" if log_only else f"allowing up to {limit_mm:g} mm of slip"
                            print(f"Slip exceeds the usual 8 mm limit. In this simulation test, {policy} "
                                  f"while both fingers retain contact.", flush=True)
                            reported_baseline_slip = True
                        if tick >= next_grasp_log or not grasp_confirmed or exceeded:
                            stage = "hold" if target_index == 1 else phases[target_index]
                            print(f"Grasp {stage} +{tick - hold_started:.2f}s: "
                                  f"forces [N] {state['per_jaw_force']}, separation "
                                  f"{state['finger_separation'] * 1000:.1f} mm, "
                                  f"block relative to RG6 [mm] {np.round(relative * 1000, 1)}, "
                                  f"slip {slip * 1000:.1f} mm", flush=True)
                            next_grasp_log = tick + (0.25 if target_index == 1 else 2.0)
                        if not grasp_confirmed:
                            send(connection, seq, stop=True)
                            raise RuntimeError("Bilateral grasp contact lost; carry stopped")
                        if exceeded:
                            send(connection, seq, stop=True)
                            raise RuntimeError(f"Block slipped more than {limit_mm:g} mm; carry stopped")
                        if target_index == 1:
                            if tick - hold_started < 3.0:
                                send_command(seq, velocity=[0.0] * 6)
                                pace(world.cfg.dt)
                                continue
                            grasp_relative = relative
                            waypoints = executor.move_holding_targets(destination, start=actual_pose)
                            for phase, waypoint in waypoints:
                                if phase != "lifted transit height":
                                    waypoint[:2] -= grasp_relative[:2]
                                phases += (phase,)
                                targets.append(waypoint)
                                print(f"MoveHolding {phase} [m]: {waypoint}", flush=True)
                            target_index += 1
                            print(f"Hold passed. Carrying to {destination}.", flush=True)
                    target = grasp_target if centering_grasp else targets[target_index]
                    if args.place and phases[target_index] in ("preplace", "placement descent"):
                        target = target.copy()
                        center_xy = executor.support_center(destination)[:2]
                        target[:2] = actual_pose[:2] + center_xy - block_pose[:2]
                    measured_pose = actual_pose if mission else pose
                    error = np.linalg.norm(target - measured_pose)
                    tolerance = 0.003 if pick and not approaching and target_index == 0 else 0.006
                    aligned = True
                    if grasp_orientation is not None and not approaching and target_index == 0:
                        aligned = Rotation.from_matrix(world.orientation @ rotation.T).magnitude() <= np.deg2rad(1)
                    needs_motion = error > tolerance or not aligned
                    if centering_grasp:
                        xy_error = np.linalg.norm(target[:2] - actual_pose[:2])
                        needs_motion = needs_motion or xy_error > GRASP_XY_TOLERANCE
                        if multi_block or single_calibrated_place:
                            z_error = abs(target[2] - actual_pose[2])
                            needs_motion = needs_motion or z_error > RG6_TWO_BLOCK_GRASP_Z_TOLERANCE
                    dwell = dwell + 1 if not needs_motion and np.linalg.norm(world.data.qvel[:6]) <= 0.025 else 0
                    if dwell >= 3:
                        phase = f" {phases[target_index]}" if phases else ""
                        print(f"Reached target {target_index + 1}/{len(targets)}{phase}. "
                              f"Position error: {error * 1000:.1f} mm", flush=True)
                        if args.place and approaching:
                            target_index += 1
                            dwell = 0
                            if target_index == len(targets):
                                approaching = False
                                targets = None
                                target_index = 0
                                if grasp_orientation is not None:
                                    world.orientation = grasp_orientation
                                print("Approach verified. Starting PickLift in the same session.", flush=True)
                            send_command(seq, velocity=[0.0] * 6)
                            pace(world.cfg.dt)
                            continue
                        if centering_grasp:
                            pad_height_mm = (actual_pose[2] - block_pose[2]) * 1000
                            print(f"Closing RG6. Open pad midpoint {pad_height_mm:.2f} mm above the cube center "
                                  f"(target {open_pad_height * 1000:.2f} mm, XY error {xy_error * 1000:.2f} mm).",
                                  flush=True)
                            send(connection, seq, close_gripper=True)
                            connection.settimeout(15.0)
                            closing = True
                            dwell = 0
                            continue
                        if pick and target_index == 1:
                            rise = block_pose[2] - block_start[2]
                            if rise < 0.04 or not grasp_confirmed:
                                raise RuntimeError(f"PickLift not confirmed. Measured block rise: {rise * 1000:.1f} mm")
                            grasp_mode = "RG6 weld" if weld_attached else "bilateral contact"
                            print(f"PickLift verified. Block rose {rise * 1000:.1f} mm with {grasp_mode}.", flush=True)
                            if carry:
                                grasp_relative = block_pose - actual_pose
                                hold_started = time.monotonic()
                                dwell = 0
                                send_command(seq, velocity=[0.0] * 6)
                                pace(world.cfg.dt)
                                continue
                        if args.place and phase == "placement descent":
                            raise RuntimeError("Reached descent limit before meeting the release condition")
                        target_index += 1
                        dwell = 0
                        if target_index == len(targets):
                            if carry:
                                center = executor.support_center(destination)
                                clearance = block_pose[2] - center[2]
                                if clearance < 0.08:
                                    raise RuntimeError(f"Block clearance at preplace is {clearance * 1000:.1f} mm; "
                                                       "expected at least 80 mm")
                                if not args.place:
                                    horizontal_error = np.linalg.norm(block_pose[:2] - center[:2])
                                    if horizontal_error > 0.015:
                                        raise RuntimeError(f"Block missed preplace at {destination}: "
                                                           f"horizontal error {horizontal_error * 1000:.1f} mm")
                                print(f"MoveHolding verified at {destination}. Clearance above placement center "
                                      f"{clearance * 1000:.1f} mm.")
                                if args.place:
                                    # Match the executor's lower-to-support logic using the observed grasp offset.
                                    target = actual_pose + center - block_pose - [0, 0, 0.008]
                                    targets.append(target)
                                    phases += ("placement descent",)
                                    print(f"Lowering toward {destination} for release.", flush=True)
                                    send_command(seq, velocity=[0.0] * 6)
                                    pace(world.cfg.dt)
                                    continue
                            send(connection, seq, stop=True)
                            if args.approach:
                                delta = actual_pose - block_pose
                                print(f"RG6 midpoint above block center: {delta[2] * 1000:.1f} mm; "
                                      f"horizontal offset: {np.linalg.norm(delta[:2]) * 1000:.1f} mm")
                            if solve_times:
                                p50, p95 = np.percentile(solve_times, [50, 95])
                                over_budget = sum(ms > world.cfg.dt * 1000 for ms in solve_times)
                                print(f"MPC solves: {len(solve_times)} | median {p50:.1f} ms | "
                                      f"p95 {p95:.1f} ms | max {max(solve_times):.1f} ms | "
                                      f"{over_budget} over {world.cfg.dt * 1000:.0f} ms")
                            print(f"Zero-velocity settling cycles: {settling_cycles}")
                            return
                    if needs_motion:
                        world.prediction_step_ns = 0
                        world.prediction_step_calls = 0
                        solve_started = time.perf_counter_ns()
                        mpc_target = target + pose - actual_pose if mission else target
                        holding = closing and target_index >= 1
                        phase = phases[target_index] if phases else "reach"
                        set_context = getattr(mpc, "set_mission_context", None)
                        if set_context is not None:
                            set_context(
                                block if centering_grasp else None,
                                destination if args.place and phase == "placement descent" else None,
                            )
                        speeds = mpc.solve(mpc_target, grip=0.038 if holding else 0.0,
                                           held=block if holding else None)
                        solve_ms = (time.perf_counter_ns() - solve_started) / 1e6
                        if profile_timing:
                            solver_timing = getattr(mpc, "last_timing", {})
                        solve_times.append(solve_ms)
                        command_timing = [
                            phase, solve_ms,
                            world.prediction_step_ns / 1e6, world.prediction_step_calls,
                        ]
                        if step % 10 == 0:
                            print(f"Cycle {step}: target {target_index + 1}/{len(targets)}, "
                                  f"position error {error * 1000:.1f} mm, solve {solve_times[-1]:.1f} ms", flush=True)
                    else:
                        settling_cycles += 1
                        speeds = np.zeros(6)
                    command = [0.0] * len(order)
                    for model_index, command_index in enumerate(order):
                        command[command_index] = float(speeds[model_index])
                    period = world.cfg.dt

                send_command(seq, velocity=command)
                pace(max(0.0, period - (time.monotonic() - tick)))

    raise RuntimeError(f"Target sequence did not settle within {step_limit} steps ({target_index} reached)")


if __name__ == "__main__":
    main()
