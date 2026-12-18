#!/usr/bin/env bash
source /opt/ros/noetic/setup.bash
unset ROS_HOSTNAME
# Localhost setup.
export ROS_IP=127.0.0.1
export ROS_MASTER_URI=http://127.0.0.1:11311

# For separate computers, replace the localhost exports above with:
# export ROS_IP=100.86.119.7
# export ROS_MASTER_URI=http://100.66.96.63:11311
