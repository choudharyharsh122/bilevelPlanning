# PyUR acados MPC

The host runs the acados client. The Docker container runs PyBullet, ROS, and the TCP bridge. MuJoCo on the host supplies the robot model, kinematics, and collision geometry for the MPC and planner.

## Project layout

| Path | Purpose |
| --- | --- |
| `acados_mpc/run_pyur_reach.py` | Main entry point for running the MPC from the host |
| `acados_mpc/mission_runner.py` | Shared control loop, block transfers, and timing recorder |
| `acados_mpc/velocity_mpc.py` | acados solver and velocity constraints |
| `acados_mpc/run_pyur_approach.py` | Single-block approach planner and waypoint preview |
| `acados_mpc/mpc_timing.ipynb` | Timing, command outcomes, and state mismatch plots |
| `scripts/src/mission_mujoco/` | Planner, controller, world construction, and robot assets |
| `scripts/` | Offline verification, replay, and diagnostics |

Set up the host environment with [Conda or Python venv](SETUP.md). The host commands below assume your working directory is `pyUR/mission_mujoco`.

## Run the five-block mission

Start the simulator and bridge in separate Docker shells with the ROS workspace sourced. Adjust the setup path if your workspace uses an install space.

```bash
source /opt/ros/noetic/setup.bash
source /home/docker/data/devel/setup.bash
roslaunch bullet_ros_ur simulation.launch \
  gripper:=rg6 sim_config:=/home/docker/data/tuts/ros_mission_five_blocks.yaml \
  rviz:=true weld:=true
```

In the second Docker shell:

```bash
source /opt/ros/noetic/setup.bash
source /home/docker/data/devel/setup.bash
python3 /home/docker/data/tuts/pyur_mpc_bridge.py --five-block
```

Once the bridge prints its listening message, run the MPC on the host:

```bash
python acados_mpc/run_pyur_reach.py --five-block
```

For three rounds, add `--rounds 3` to both the bridge and MPC commands. The blocks travel from platform 0 to 1, then to 2, then back to 0. For two blocks, use `ros_mission_two_blocks.yaml` and pass `--two-block` to both programs. For one block, use `sim_config:=ros_mission_approach.yaml` and pass `--place` to both. Use `weld:=false` to run with gripper contact alone.

The client connects to `127.0.0.1:8765` by default. This assumes the Docker bridge is reachable on the host loopback interface. Run `python acados_mpc/run_pyur_reach.py --help` for the other mission and connection options.

## Save and plot timing data

The MPC client creates its CSV under `acados_mpc/timing/`. Five-block runs write `mpc_timing_five_blocks.csv`, two-block runs write `mpc_timing_two_blocks.csv`, and other modes write `mpc_timing_latest.csv`. The client overwrites the selected file on each run. Pass `--timing-csv PATH` to keep a separate capture or `--timing-csv /dev/null` to discard the client timing output.

To collect ROS and PyBullet timings for a five-block run, start this in a third Docker shell **before** starting the MPC. Stop it with Ctrl+C after the run. Use `--two-block` for the two-block task.

```bash
python3 /home/docker/data/tuts/record_pyur_timing.py --five-block
```

For state mismatch, command outcomes, and the forward and reverse timelines, add `--state-mismatch` to the **bridge** command. The bridge writes its command-state CSV under `pyur_ws/tuts/timing/` as it exits. Use the MPC and bridge captures from the same run so the notebook can pair them by session and sequence.

Open [mpc_timing.ipynb](acados_mpc/mpc_timing.ipynb) and select **Run All**. The notebook finds the default CSV names automatically. For a custom capture, edit the path settings in the notebook. The timeline defaults to sequence 2590. Change `start_sequence` in the plot call to inspect a different window when needed.

## Run the retained backend checks

```bash
python -m pip install -e '.[test,video]'
PYTHONPATH=scripts/src python -m pytest -q
```

The optional tools in `scripts/` use the same installed backend package. Launch them from `mission_mujoco/` so their relative run and output paths resolve there.
