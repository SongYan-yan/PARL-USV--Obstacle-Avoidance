# PARL-USV Obstacle Avoidance

ROS1 obstacle avoidance for an unmanned surface vehicle using U-PARL motion
prediction and RRT*. This repository contains exactly four runtime scenarios:

- one fixed obstacle;
- two fixed obstacles;
- multiple fixed obstacles;
- unknown obstacles detected online by LiDAR.

The fixed scenarios read obstacle positions from
`src/usv_control/config/fixed_obstacles.yaml`. The unknown scenario ignores
those obstacle entries and builds a local map from `/lslidar_point_cloud`.

## Environment

- Ubuntu 20.04
- ROS Noetic
- Python 3.8
- MAVROS and the ROS message packages declared in `package.xml`

Install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Build the workspace:

```bash
source /opt/ros/noetic/setup.bash
cd ~/bz
catkin_make
source devel/setup.bash
```

## Run

All launch files default to dry-run mode and do not command the vehicle.

```bash
roslaunch usv_control fixed_one_obstacle.launch
roslaunch usv_control fixed_two_obstacles.launch
roslaunch usv_control fixed_multiple_obstacles.launch
roslaunch usv_control unknown_obstacles.launch
```

To use FAST-LIO odometry, append `localization_source:=fastlio`. Bag recording
is disabled by default and can be enabled with `record_bag:=true`.

Real actuation requires both safety flags:

```bash
roslaunch usv_control fixed_one_obstacle.launch \
  dry_run:=false enable_actuation:=true
```

Before enabling actuation, verify the LiDAR transform, MAVROS topics, RC output
channels, PWM domain, hull radius, safety margin, goal and obstacle coordinates.

## Scenario coordinates

Fixed obstacle coordinates are relative to the averaged initial boat pose:
`+x` points forward and `+y` points left. Each obstacle radius is its physical
radius; hull and safety inflation are applied by the planner.
