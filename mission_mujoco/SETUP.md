# Host environment setup

The examples use Linux and Python 3.11. Install Git, CMake, Make, and a C/C++ toolchain before building acados. Run the environment commands from `pyUR/mission_mujoco`. Choose either Conda or Python venv, then follow the common acados steps.

## Option A · Conda

```bash
conda env create -f environment.yml
conda activate pyur-acados
python -m pip install -e '.[mpc,notebook]'
```

## Option B · Python venv

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mpc,notebook]'
```

The `mpc` extra installs CasADi. The `notebook` extra installs JupyterLab and a kernel for the timing notebook. Use `.[mpc]` for a terminal-only installation. The shared package declares the MuJoCo, NumPy, SciPy, and Matplotlib requirements in [pyproject.toml](pyproject.toml).

## acados libraries and Python interface

If you already have a working acados build, set `ACADOS_SOURCE_DIR` to its root and start at the Python install step below. To reproduce the native build used for this setup, use the revision shown here.

```bash
git clone https://github.com/acados/acados.git "$HOME/acados"
export ACADOS_SOURCE_DIR="$HOME/acados"
git -C "$ACADOS_SOURCE_DIR" checkout 21376cb1af6b7dd45f675367272d3ba8100b26c0
git -C "$ACADOS_SOURCE_DIR" submodule update --init --recursive
cmake -S "$ACADOS_SOURCE_DIR" -B "$ACADOS_SOURCE_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ACADOS_SOURCE_DIR"
cmake --build "$ACADOS_SOURCE_DIR/build" --parallel
cmake --install "$ACADOS_SOURCE_DIR/build"
```

Install the Python interface from the **same checkout** into your active Conda or venv environment. Set these exports again when you open a new host terminal.

```bash
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install -e "$ACADOS_SOURCE_DIR/interfaces/acados_template"
python -c 'from acados_template.utils import get_tera; get_tera()'
python -c 'import casadi, mujoco; from acados_template import AcadosOcpSolver'
python acados_mpc/run_pyur_reach.py --help
```

The renderer command may download the acados template renderer on first use. A successful import checks the Python environment. The first MPC run also generates, compiles, and loads the solver.

[acados installation guide](https://docs.acados.org/installation/index.html) · [acados Python interface](https://docs.acados.org/python_interface/index.html)

For VS Code, select the active environment as the notebook kernel. To open it from the terminal instead, run:

```bash
python -m jupyterlab acados_mpc/mpc_timing.ipynb
```

Continue with the [simulator, bridge, and MPC commands](README.md#run-the-five-block-mission).
