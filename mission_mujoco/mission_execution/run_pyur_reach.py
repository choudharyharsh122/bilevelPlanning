#!/usr/bin/env python3
"""Run the existing PyUR mission client with the acados velocity predictor."""

from pathlib import Path

import mission_runner
from velocity_mpc import AcadosVelocityMPC


def main():
    def make_controller(approach, two_block, five_block):
        mujoco, numpy, world, _ = mission_runner.make_controller(approach, two_block, five_block)
        return mujoco, numpy, world, AcadosVelocityMPC(world)

    mission_runner.main(controller_factory=make_controller, description=__doc__,
                        timing_directory=Path(__file__).resolve().parent / "timing")


if __name__ == "__main__":
    main()
