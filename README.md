# Mission planning in simulation

This project demonstrates a UR10e robot picking and placing colored blocks in simulation. It has two components:

- **[`mission_mujoco/`](mission_mujoco/), on the host:** mission planning and acados MPC. MuJoCo supplies the robot model, kinematics, and collision geometry for planning and control. The execution scripts are in `mission_execution/`.
- **[`pyur_ws/`](pyur_ws/), in Docker:** ROS Noetic and the PyUR simulator. PyBullet simulates the robot, gripper, and blocks; RViz displays the scene. `mission_bridge/pyur_mpc_bridge.py` exchanges simulator feedback and commands with the host over TCP.

These instructions assume **one Linux PC**, with the simulator and bridge in Docker and the MPC on the host.

## 1. Set up `mission_mujoco`

Set your project path and install the build tools:

```bash
export PROJECT_ROOT=/absolute/path/to/bilevelPlanning
sudo apt update
sudo apt install -y git cmake build-essential
cd "$PROJECT_ROOT/mission_mujoco"
```

Choose one environment:

### Conda

```bash
conda env create -f environment.yml
conda activate pyur-acados
python -m pip install -e '.[mpc,notebook]'
```

### Python venv

With Python 3.11 and its venv support installed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mpc,notebook]'
```

### acados

With your chosen environment active, build acados and install its Python interface. Skip the build if you already have this checkout installed.

```bash
git clone https://github.com/acados/acados.git "$HOME/acados"
export ACADOS_SOURCE_DIR="$HOME/acados"
git -C "$ACADOS_SOURCE_DIR" checkout 21376cb1af6b7dd45f675367272d3ba8100b26c0
git -C "$ACADOS_SOURCE_DIR" submodule update --init --recursive
cmake -S "$ACADOS_SOURCE_DIR" -B "$ACADOS_SOURCE_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ACADOS_SOURCE_DIR"
cmake --build "$ACADOS_SOURCE_DIR/build" --parallel
cmake --install "$ACADOS_SOURCE_DIR/build"

export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install -e "$ACADOS_SOURCE_DIR/interfaces/acados_template"
python -c 'from acados_template.utils import get_tera; get_tera()'
python -c 'import casadi, mujoco; from acados_template import AcadosOcpSolver'
```

## 2. Set up Docker

Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) and complete its [Linux post-installation steps](https://docs.docker.com/engine/install/linux-postinstall/). Use a desktop session with X11/XWayland for RViz.

On the host:

```bash
sudo apt install -y xauth
cd "$PROJECT_ROOT/pyur_ws/Docker"
python3 deploy.py -c pyur -p "$PROJECT_ROOT/pyur_ws" -b
```

This builds the image, opens the `pyur` container, and mounts `pyur_ws` at `/home/docker/data`. The container provides ROS Noetic, Python 3.8, and PyBullet. The build command replaces an existing `pyur` container; use `docker start pyur` for subsequent runs.

In the container, build the ROS workspace once:

```bash
source /opt/ros/noetic/setup.bash
cd /home/docker/data
rosdep update --rosdistro noetic --include-eol-distros
rosdep install --from-paths src --ignore-src --rosdistro noetic -y
catkin config --extend /opt/ros/noetic --init
catkin build
source devel/setup.bash
```

## 3. IP configuration

The scripts are in [`pyur_ws/mission_bridge/networking/`](pyur_ws/mission_bridge/networking/):

- `ros_talker_ipconfig.sh` — use in the simulator and bridge terminals.
- `ros_listener_ipconfig.sh` — available for additional ROS listener terminals.

Both use `127.0.0.1` and ROS master port `11311`. Source them to apply the settings; the remote IP settings are comments. The host MPC connects to the bridge at `127.0.0.1:8765` and needs no ROS setup.

## 4. Run in three terminals

Start the container with `docker start pyur` if it is stopped. Open three terminals on the same PC and run these in order.

### Terminal 1 — simulator (Docker)

```bash
docker exec -it pyur /bin/bash
source /home/docker/data/mission_bridge/networking/ros_talker_ipconfig.sh
source /home/docker/data/devel/setup.bash
roslaunch bullet_ros_ur simulation.launch \
  gripper:=rg6 sim_config:=/home/docker/data/mission_bridge/ros_mission_five_blocks.yaml \
  rviz:=true weld:=true
```

Leave it running and wait for the scene to load. `weld:=true` enables grasp attachment assistance.

### Terminal 2 — bridge (Docker)

```bash
docker exec -it pyur /bin/bash
source /home/docker/data/mission_bridge/networking/ros_talker_ipconfig.sh
source /home/docker/data/devel/setup.bash
python3 /home/docker/data/mission_bridge/pyur_mpc_bridge.py --five-block
```

Wait for `Waiting for MPC client on 127.0.0.1:8765`.

### Terminal 3 — planner and MPC (host)

```bash
cd /absolute/path/to/bilevelPlanning/mission_mujoco
conda activate pyur-acados  # For venv, use: source .venv/bin/activate
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python mission_execution/run_pyur_reach.py --five-block
```

Watch execution in RViz. To run two blocks, use `ros_mission_two_blocks.yaml` in Terminal 1 and `--two-block` in Terminals 2 and 3. For three five-block rounds, add `--rounds 3` in Terminals 2 and 3.

For a fresh run, restart the simulator, then the bridge, then the MPC. To interrupt a run, stop the MPC first, then the bridge, then the simulator with Ctrl+C.

Host timing CSVs are saved in `mission_mujoco/mission_execution/timing/`. Add `--state-mismatch` to the bridge command to save command-state CSVs in `pyur_ws/mission_bridge/timing/`.
