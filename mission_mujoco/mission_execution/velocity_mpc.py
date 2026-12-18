"""One-step acados MPC with velocity inputs and geometric clearance constraints."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


N_JOINTS = 6
CLEARANCE = 0.003
DISTANCE_CUTOFF = 0.03
INACTIVE_BOUND = 1e4


def limit_norm(vector, limit):
    magnitude = np.linalg.norm(vector)
    return vector * (limit / magnitude) if magnitude > limit else vector


class AcadosVelocityMPC:
    timing_fields = (
        "mujoco_kinematics_ms", "mujoco_tcp_jacobian_ms", "tracking_reference_ms",
        "clearance_total_ms", "mujoco_geom_distance_ms", "geom_distance_calls",
        "mujoco_contact_jacobian_ms", "contact_jacobian_calls",
        "acados_setup_ms", "acados_solve_ms", "acados_output_ms",
    )

    def __init__(self, world):
        self.last_timing = {}
        self.world = world
        self.model = world.model
        self.data = mj.MjData(self.model)
        self.dt = world.cfg.dt
        self.selected_block = None
        self.destination_geom = None
        self.tool_body = int(self.model.site_bodyid[world.tcp])

        names = {self.model.geom(i).name: i for i in range(self.model.ngeom)}
        arm = [i for name, i in names.items()
               if name.startswith("arm_geom_") and self.model.geom_bodyid[i] != 0]
        self.fingers = {i for name, i in names.items() if name.endswith(("_pad", "_stem"))}
        robot = arm + [names["palm"], *sorted(self.fingers)]
        static = [i for name, i in names.items() if name == "floor" or name.startswith("platform")]
        self.cube_ids = list(world.blockgeoms)
        self.pairs = [(a, b) for a in robot for b in static + self.cube_ids]
        self.pairs += [(a, b) for a in self.cube_ids for b in static]
        self.pairs += [(a, b) for a in self.cube_ids for b in self.cube_ids if a != b]
        self.generated = TemporaryDirectory(prefix="pyur_acados_")
        self.solver = self.build_solver(Path(self.generated.name))

    def build_solver(self, directory):
        try:
            import casadi as ca
            from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
        except ImportError as error:
            raise RuntimeError("The acados runner needs casadi and acados_template in its Python environment") from error

        model = AcadosModel()
        model.name = "pyur_velocity"
        model.x = ca.SX.sym("q", N_JOINTS)
        model.u = ca.SX.sym("velocity", N_JOINTS)
        model.disc_dyn_expr = model.x + self.dt * model.u

        ocp = AcadosOcp()
        ocp.model = model
        ocp.solver_options.N_horizon = 1
        ocp.solver_options.tf = self.dt
        ocp.solver_options.integrator_type = "DISCRETE"
        ocp.solver_options.nlp_solver_type = "SQP_RTI"
        ocp.solver_options.qp_solver = "FULL_CONDENSING_HPIPM"

        identity = np.eye(N_JOINTS)
        zero = np.zeros(N_JOINTS)
        ocp.cost.cost_type = "LINEAR_LS"
        ocp.cost.Vx = np.zeros_like(identity)
        ocp.cost.Vu = identity
        ocp.cost.W = 0.015 * identity
        ocp.cost.yref = zero
        ocp.cost.cost_type_e = "LINEAR_LS"
        ocp.cost.Vx_e = identity
        ocp.cost.W_e = np.diag([1.0, 1.0, 1.0, 0.15, 0.15, 0.15])
        ocp.cost.yref_e = zero

        ocp.constraints.x0 = zero
        ocp.constraints.idxbu = np.arange(N_JOINTS)
        ocp.constraints.lbu = np.full(N_JOINTS, -self.world.cfg.velocity_limit)
        ocp.constraints.ubu = -ocp.constraints.lbu
        count = len(self.pairs)
        ocp.constraints.C_e = np.zeros((count, N_JOINTS))
        ocp.constraints.lg_e = np.full(count, -INACTIVE_BOUND)
        ocp.constraints.ug_e = np.full(count, INACTIVE_BOUND)
        # Match the experimental character of the old soft collision penalty.
        ocp.constraints.idxsg_e = np.arange(count)
        ocp.cost.zl_e = np.full(count, 100.0)
        ocp.cost.zu_e = np.full(count, 100.0)
        ocp.cost.Zl_e = np.full(count, 1000.0)
        ocp.cost.Zu_e = np.full(count, 1000.0)

        ocp.code_gen_options.code_export_directory = str(directory / "solver")
        return AcadosOcpSolver(ocp, verbose=False)

    def set_mission_context(self, block, destination):
        self.selected_block = self.cube_ids[block] if block is not None else None
        self.destination_geom = (
            self.model.geom(f"platform{destination[1:destination.index('c')]}").id
            if destination is not None else None
        )

    def clearance_constraints(self, q, held):
        rows = np.zeros((len(self.pairs), N_JOINTS))
        lower = np.full(len(self.pairs), -INACTIVE_BOUND)
        points = np.zeros(6)
        jac_a = np.zeros((3, self.model.nv))
        jac_b = np.zeros_like(jac_a)
        distance_ns = jacobian_ns = distance_calls = jacobian_calls = 0
        for i, (a, b) in enumerate(self.pairs):
            carrying_pair = a in self.cube_ids
            if carrying_pair:
                if a != held or b == self.destination_geom:
                    continue
            elif (held is not None and b == held) or (a in self.fingers and b == self.selected_block):
                continue

            started = perf_counter_ns()
            distance = mj.mj_geomDistance(self.model, self.data, a, b, DISTANCE_CUTOFF, points)
            distance_ns += perf_counter_ns() - started
            distance_calls += 1
            if distance >= DISTANCE_CUTOFF:
                continue
            direction = points[3:] - points[:3]
            norm = np.linalg.norm(direction)
            if norm < 1e-10:
                continue
            # The segment reverses direction when the signed distance is negative.
            direction *= (-1 if distance < 0 else 1) / norm
            body_a = self.tool_body if carrying_pair else int(self.model.geom_bodyid[a])
            body_b = int(self.model.geom_bodyid[b])
            started = perf_counter_ns()
            mj.mj_jac(self.model, self.data, jac_a, None, points[:3], body_a)
            mj.mj_jac(self.model, self.data, jac_b, None, points[3:], body_b)
            jacobian_ns += perf_counter_ns() - started
            jacobian_calls += 2
            gradient = direction @ (jac_b[:, :N_JOINTS] - jac_a[:, :N_JOINTS])
            rows[i] = gradient
            # Avoid increasing an existing infringement of the clearance margin.
            lower[i] = gradient @ q + min(0.0, CLEARANCE - distance)
        self.last_timing.update(
            mujoco_geom_distance_ms=distance_ns / 1e6,
            geom_distance_calls=distance_calls,
            mujoco_contact_jacobian_ms=jacobian_ns / 1e6,
            contact_jacobian_calls=jacobian_calls,
        )
        return rows, lower

    def solve(self, target, grip, held=None):
        self.last_timing = {}
        w = self.world
        q = w.data.qpos[:N_JOINTS].copy()
        self.data.qpos[:] = w.data.qpos
        self.data.qpos[N_JOINTS:N_JOINTS + 2] = grip
        started = perf_counter_ns()
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        self.last_timing["mujoco_kinematics_ms"] = (perf_counter_ns() - started) / 1e6
        position, rotation = w.pose(self.data)
        position_jac = np.zeros((3, self.model.nv))
        rotation_jac = np.zeros_like(position_jac)
        started = perf_counter_ns()
        mj.mj_jacSite(self.model, self.data, position_jac, rotation_jac, w.tcp)
        self.last_timing["mujoco_tcp_jacobian_ms"] = (perf_counter_ns() - started) / 1e6
        started = perf_counter_ns()
        jacobian = np.vstack((position_jac, rotation_jac))[:, :N_JOINTS]
        angular_error = Rotation.from_matrix(w.orientation @ rotation.T).as_rotvec()
        desired_velocity = np.r_[limit_norm(4.0 * (target - position), 0.08),
                                 limit_norm(4.0 * angular_error, 0.35)]

        self.last_timing["tracking_reference_ms"] = (perf_counter_ns() - started) / 1e6
        started = perf_counter_ns()
        held_geom = self.cube_ids[held] if held is not None else None
        rows, lower = self.clearance_constraints(q, held_geom)
        self.last_timing["clearance_total_ms"] = (perf_counter_ns() - started) / 1e6

        started = perf_counter_ns()
        solver = self.solver
        solver.constraints_set(0, "lbx", q)
        solver.constraints_set(0, "ubx", q)
        solver.constraints_set(0, "lbu", np.maximum(-w.cfg.velocity_limit, w.last_u - w.cfg.slew))
        solver.constraints_set(0, "ubu", np.minimum(w.cfg.velocity_limit, w.last_u + w.cfg.slew))
        terminal_map = jacobian / self.dt
        solver.cost_set(0, "yref", w.last_u)
        solver.cost_set(1, "Vx", terminal_map, api="new")
        solver.cost_set(1, "yref", desired_velocity + terminal_map @ q)
        solver.constraints_set(1, "C", rows, api="new")
        solver.constraints_set(1, "lg", lower)
        solver.set(0, "x", q)
        solver.set(0, "u", w.last_u)
        solver.set(1, "x", q + self.dt * w.last_u)

        self.last_timing["acados_setup_ms"] = (perf_counter_ns() - started) / 1e6
        started = perf_counter_ns()
        status = solver.solve()
        self.last_timing["acados_solve_ms"] = (perf_counter_ns() - started) / 1e6
        started = perf_counter_ns()
        if status != 0:
            raise RuntimeError(f"acados velocity MPC failed with status {status}")
        command = solver.get(0, "u")
        if not np.all(np.isfinite(command)):
            raise RuntimeError("acados returned a nonfinite velocity")
        # Respect the exact limits in the TCP bridge despite numerical tolerance.
        command = np.clip(command, np.maximum(-w.cfg.velocity_limit, w.last_u - w.cfg.slew),
                          np.minimum(w.cfg.velocity_limit, w.last_u + w.cfg.slew))
        self.last_timing["acados_output_ms"] = (perf_counter_ns() - started) / 1e6
        return command
