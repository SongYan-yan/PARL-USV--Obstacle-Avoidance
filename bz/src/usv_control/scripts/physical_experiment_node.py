#!/usr/bin/env python3
"""U-PARL and RRT* obstacle avoidance for fixed or unknown obstacles.

Actuation is disabled unless both dry_run=false and enable_actuation=true are
supplied.
"""

import csv
import json
import math
import os
import threading
import time
from datetime import datetime

import numpy as np
import rospy
import yaml
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import RCOut, State
from mavros_msgs.srv import SetMavFrame
from nav_msgs.msg import Path
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from experiment_planners import (
    ObstacleField,
    RRTStarPlanner,
    geometric_rollout,
    path_command,
    select_predicted_command,
    wrap_angle,
)
from grid_map import LocalGridMap
from parl_predictor import PARLShortPredictor
from physics_model import PhysicsModel
from pwm_mapper import PWMMapper
from utils import quaternion_to_yaw, transform_lidar_to_world


VALID_MAP_MODES = ("known", "unknown")
METHOD = "u_parl_rrt_star"


class PhysicalExperimentNode:
    def __init__(self):
        rospy.init_node("physical_avoidance_experiment")
        self.lock = threading.RLock()
        # RRT* can consume more than one local-planner period.  Timer callbacks
        # must never overlap and race on current_path/current_prediction.
        self.plan_lock = threading.Lock()
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.package_dir = os.path.abspath(os.path.join(self.script_dir, ".."))

        self.map_mode = rospy.get_param("~map_mode")
        self.method = str(rospy.get_param("~method", METHOD))
        if self.map_mode not in VALID_MAP_MODES:
            raise ValueError("invalid map_mode: %s" % self.map_mode)
        if self.method != METHOD:
            raise ValueError("only %s is supported" % METHOD)

        self.dry_run = bool(rospy.get_param("~dry_run", True))
        self.enable_actuation = bool(rospy.get_param("~enable_actuation", False))
        self.actuation_enabled = (not self.dry_run) and self.enable_actuation
        self.run_id = str(rospy.get_param("~run_id", "run01"))
        self.scenario = str(rospy.get_param("~scenario", "single_buoy"))
        self.fixed_frame = str(rospy.get_param("~fixed_frame", "map"))
        self.obstacle_coordinate_mode = str(
            rospy.get_param("~obstacle_coordinate_mode", "absolute")
        ).lower()
        if self.obstacle_coordinate_mode not in ("absolute", "start_relative"):
            raise ValueError("obstacle_coordinate_mode must be absolute or start_relative")
        self.initial_pose_samples = max(
            1, int(rospy.get_param("~initial_pose_samples", 20))
        )
        self.pose_topic = str(rospy.get_param("~pose_topic", "/mavros/local_position/pose"))
        self.velocity_topic = str(rospy.get_param(
            "~velocity_topic", "/mavros/local_position/velocity_body"
        ))
        self.cloud_topic = str(rospy.get_param("~cloud_topic", "/lslidar_point_cloud"))
        self.goal_topic = str(rospy.get_param("~goal_topic", "/usv/navigation_goal"))

        self.ship_radius = float(rospy.get_param("~ship_radius", 0.5))
        self.buoy_radius = float(rospy.get_param("~buoy_radius", 0.5))
        self.safety_margin = float(rospy.get_param("~safety_margin", 0.0))
        self.point_inflation = self.ship_radius + self.safety_margin
        self.cruise_speed = float(rospy.get_param("~cruise_speed", 0.6))
        self.avoidance_speed = max(
            self.cruise_speed, float(rospy.get_param("~avoidance_speed", 1.0))
        )
        self.velocity_command_gain = float(
            rospy.get_param("~velocity_command_gain", 1.60)
        )
        self.velocity_command_max = max(
            self.avoidance_speed,
            float(rospy.get_param("~velocity_command_max", 1.0)),
        )
        self.turn_speed_compensation_gain = max(
            0.0, float(rospy.get_param("~turn_speed_compensation_gain", 0.0))
        )
        self.actuation_velocity_max = max(
            self.velocity_command_max,
            float(rospy.get_param("~actuation_velocity_max", 1.30)),
        )
        self.max_turn_rate = float(rospy.get_param("~max_turn_rate", 0.25))
        self.max_turn_curvature = max(
            0.0, float(rospy.get_param("~max_turn_curvature", 0.35))
        )
        self.parl_pwm_min = int(rospy.get_param("~parl_pwm_min", 1575))
        self.parl_pwm_max = int(rospy.get_param("~parl_pwm_max", 1700))
        self.parl_pwm_guard_min = int(rospy.get_param("~parl_pwm_guard_min", 1578))
        self.parl_pwm_guard_max = int(rospy.get_param("~parl_pwm_guard_max", 1685))
        self.parl_enter_cycles = max(1, int(rospy.get_param("~parl_enter_cycles", 10)))
        if self.parl_pwm_min >= self.parl_pwm_max:
            raise ValueError("parl_pwm_min must be below parl_pwm_max")
        if not (self.parl_pwm_min <= self.parl_pwm_guard_min <
                self.parl_pwm_guard_max <= self.parl_pwm_max):
            raise ValueError("PARL PWM guard must be inside the hard PWM domain")
        self.turn_angle_gain = float(rospy.get_param("~turn_angle_gain", 0.55))
        self.max_velocity_angle = float(
            rospy.get_param("~max_velocity_angle", 0.10)
        )
        self.goal_tolerance = float(rospy.get_param("~goal_tolerance", 0.50))
        self.goal_speed_tolerance = float(rospy.get_param("~goal_speed_tolerance", 0.25))
        self.goal_confirm_cycles = max(1, int(rospy.get_param("~goal_confirm_cycles", 5)))
        self.control_hz = float(rospy.get_param("~control_hz", 20.0))
        self.plan_hz = float(rospy.get_param("~plan_hz", 5.0))
        self.replan_distance = float(rospy.get_param("~replan_distance", 0.5))
        self.replan_cross_track = float(rospy.get_param("~replan_cross_track", 0.65))
        self.goal_slowdown_distance = float(rospy.get_param("~goal_slowdown_distance", 4.0))
        self.lidar_timeout = float(rospy.get_param("~lidar_timeout", 1.0))
        self.pose_timeout = float(rospy.get_param("~pose_timeout", 0.5))
        self.prediction_steps = int(rospy.get_param("~prediction_steps", 30))
        self.prediction_dt = float(rospy.get_param("~prediction_dt", 0.1))
        self.emergency_clearance = float(rospy.get_param("~emergency_clearance", 0.0))
        self.safe_command_timeout = max(
            0.0, float(rospy.get_param("~safe_command_timeout", 0.40))
        )
        self.parl_uncertainty_enabled = bool(
            rospy.get_param("~parl_uncertainty_enabled", True)
        )
        self.physics_fallback_uncertainty = max(
            0.0, float(rospy.get_param("~physics_fallback_uncertainty", 0.20))
        )
        # Keep the global path inside the same fixed safety tube used while
        # PARL is waiting for valid history and the physics model is active.
        self.rrt_safety_margin = max(
            0.0, float(rospy.get_param(
                "~rrt_safety_margin", 0.45
            ))
        )
        uncertainty_profile = rospy.get_param("~parl_uncertainty_profile", [])
        self.parl_uncertainty_profile = np.asarray(uncertainty_profile, dtype=float)
        if len(self.parl_uncertainty_profile) not in (0, self.prediction_steps):
            raise ValueError("parl_uncertainty_profile must contain prediction_steps values")
        if len(self.parl_uncertainty_profile) and (
                not np.all(np.isfinite(self.parl_uncertainty_profile)) or
                np.any(self.parl_uncertainty_profile < 0.0)):
            raise ValueError("parl_uncertainty_profile contains invalid values")
        self.parl_use_rc_output_history = bool(
            rospy.get_param("~parl_use_rc_output_history", True)
        )
        self.rc_output_max_age = float(rospy.get_param("~rc_output_max_age", 0.5))
        self.rc_left_channel = int(rospy.get_param("~rc_left_channel", 0))
        self.rc_right_channel = int(rospy.get_param("~rc_right_channel", 1))
        if min(self.rc_left_channel, self.rc_right_channel) < 0:
            raise ValueError("RC output channel indexes must be non-negative")

        self.laser_offset_x = float(rospy.get_param("~laser_offset_x", 0.05))
        self.laser_offset_y = float(rospy.get_param("~laser_offset_y", 0.0))
        self.laser_offset_yaw = float(rospy.get_param("~laser_offset_yaw", -1.5708))
        self.lidar_z_min = float(rospy.get_param("~lidar_z_min", -0.5))
        self.lidar_z_max = float(rospy.get_param("~lidar_z_max", 3.0))
        self.lidar_self_mask_radius = float(rospy.get_param(
            "~lidar_self_mask_radius", 0.8
        ))
        self.lidar_min_range = float(rospy.get_param("~lidar_min_range", 0.8))
        self.lidar_max_range = float(rospy.get_param("~lidar_max_range", 20.0))
        self.lidar_front_fov_deg = float(rospy.get_param("~lidar_front_fov_deg", 180.0))
        self.lidar_voxel_size = float(rospy.get_param("~lidar_voxel_size", 0.15))
        self.lidar_max_points = int(rospy.get_param("~lidar_max_points", 4000))

        default_goal = rospy.get_param("~default_goal", [-15.0, 0.0])
        self.goal = np.asarray(default_goal[:2], dtype=float)
        self.known_circles = self._load_known_obstacles()

        self.grid_map = LocalGridMap(
            width=float(rospy.get_param("~map_width", 30.0)),
            height=float(rospy.get_param("~map_height", 30.0)),
            resolution=float(rospy.get_param("~map_resolution", 0.15)),
            history_frames=int(rospy.get_param("~map_history_frames", 8)),
            obstacle_threshold=int(rospy.get_param("~map_obstacle_threshold", 2)),
        )
        # Generate several independent RRT* paths on each global replan and
        # select the best one.  This removes the deterministic left/right
        # bias of a single fixed seed without prescribing a passing side.
        legacy_seed = int(rospy.get_param("~rrt_seed", 42))
        raw_seeds = rospy.get_param("~rrt_candidate_seeds", [7, 73])
        if not isinstance(raw_seeds, (list, tuple)) or not raw_seeds:
            raw_seeds = [legacy_seed]
        self.rrt_candidate_seeds = [int(seed) for seed in raw_seeds]
        self.rrt_candidate_time_budget = max(
            0.01, float(rospy.get_param("~rrt_candidate_time_budget", 0.12))
        )
        self.rrt_total_time_budget = max(
            self.rrt_candidate_time_budget,
            float(rospy.get_param("~rrt_total_time_budget", 0.25)),
        )
        self.rrt_score_length_weight = float(
            rospy.get_param("~rrt_score_length_weight", 1.0)
        )
        self.rrt_score_heading_weight = float(
            rospy.get_param("~rrt_score_heading_weight", 1.2)
        )
        self.rrt_score_curvature_weight = float(
            rospy.get_param("~rrt_score_curvature_weight", 0.8)
        )
        self.rrt_score_clearance_weight = float(
            rospy.get_param("~rrt_score_clearance_weight", 4.0)
        )
        self.rrt_min_clearance = max(
            0.0, float(rospy.get_param("~rrt_min_clearance", 0.05))
        )
        rrt_kwargs = dict(
            step_size=float(rospy.get_param("~rrt_step_size", 0.8)),
            goal_bias=float(rospy.get_param("~rrt_goal_bias", 0.2)),
            max_iterations=int(rospy.get_param("~rrt_max_iterations", 1200)),
            goal_tolerance=float(rospy.get_param("~rrt_goal_tolerance", 0.9)),
            sample_margin=float(rospy.get_param("~rrt_sample_margin", 5.0)),
            neighbor_radius=float(rospy.get_param("~rrt_neighbor_radius", 2.5)),
            planning_time_budget=self.rrt_candidate_time_budget,
        )
        self.rrt_candidates = [
            (seed, RRTStarPlanner(seed=seed, **rrt_kwargs))
            for seed in self.rrt_candidate_seeds
        ]
        self.physics = PhysicsModel(
            mass=[9.82, 17.39],
            inertia=2.93,
            linear_damping=[4.61, 7.39, 2.53],
            quadratic_damping=[11.00, 33.63, 5.68],
        )
        self.pwm_mapper = PWMMapper()
        self.parl = PARLShortPredictor(
            model_path=os.path.join(
                self.package_dir, "models", "best_concat_model_10_60_seed42.pth"
            ),
            norm_path=os.path.join(
                self.package_dir, "models", "baseline_normalizer_10_60.pkl"
            ),
            pred_steps=self.prediction_steps,
            dt=self.prediction_dt,
        )

        self.pose = None
        self.state = None
        self.body_velocity = np.zeros(3)
        self.last_pose_stamp = rospy.Time(0)
        self.last_cloud_stamp = rospy.Time(0)
        self.mavros_state = None
        self.lidar_points = np.empty((0, 2))
        self.current_path = None
        self.current_prediction = None
        self.current_command = (0.0, 0.0)
        self.last_safe_command = None
        self.last_safe_command_time = 0.0
        self.last_plan_position = None
        self.last_plan_time = 0.0
        self.last_rrt_diagnostics = {}
        self.last_map_signature = None
        self.replan_count = 0
        self.plan_failure_count = 0
        self.completed = False
        self.goal_captured = False
        self.goal_confirm_count = 0
        self.start_origin_applied = self.obstacle_coordinate_mode == "absolute"
        self.initial_pose_buffer = []
        self.initial_origin = None
        self.shutdown_written = False
        self.start_ros_time = None
        self.start_wall_time = time.time()
        self.last_history_time = 0.0
        self.pending_predictions = []
        self.rows = []
        self.prediction_errors = []
        self.rc_out_left = 0
        self.rc_out_right = 0
        self.rc_out_ready = False
        self.last_rc_out_time = 0.0
        self.control_phase = "STARTUP"
        self.valid_rc_streak = 0
        self.current_exec_command = (0.0, 0.0)
        self.predictor_mode = "not_applicable" if self.parl is None else "waiting_history"

        self.result_dir = self._create_result_dir()
        self.csv_path = os.path.join(self.result_dir, "samples.csv")
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_fields = [
            "time", "x", "y", "yaw", "u", "v", "r", "goal_distance",
            "min_clearance", "cmd_v", "cmd_w", "exec_v", "exec_angle",
            "control_phase", "valid_rc_streak", "planning_time_ms",
            "replan_count", "path_length", "prediction_error",
            "predictor_mode", "parl_history_count", "rc_left_pwm", "rc_right_pwm",
            "map_mode", "method", "scenario", "run_id", "dry_run",
        ]
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=self.csv_fields)
        self.csv_writer.writeheader()

        self.command_pub = rospy.Publisher(
            "/usv_experiment/command", TwistStamped, queue_size=1
        )
        self.mavros_command_pub = rospy.Publisher(
            "/mavros/setpoint_velocity/cmd_vel", TwistStamped, queue_size=1
        )
        self.path_pub = rospy.Publisher("/usv_experiment/path", Path, queue_size=1, latch=True)
        self.prediction_pub = rospy.Publisher(
            "/usv_experiment/predicted_trajectory", Path, queue_size=1
        )
        self.marker_pub = rospy.Publisher(
            "/usv_experiment/obstacles", MarkerArray, queue_size=1, latch=True
        )
        self.status_pub = rospy.Publisher(
            "/usv_experiment/status", String, queue_size=1, latch=True
        )
        self.planner_diagnostics_pub = rospy.Publisher(
            "/usv_experiment/planner_diagnostics", String, queue_size=1, latch=True
        )

        rospy.Subscriber(self.pose_topic, PoseStamped, self._pose_callback, queue_size=10)
        rospy.Subscriber(self.velocity_topic, TwistStamped, self._velocity_callback, queue_size=10)
        rospy.Subscriber(self.cloud_topic, PointCloud2, self._cloud_callback, queue_size=1)
        rospy.Subscriber(self.goal_topic, PoseStamped, self._goal_callback, queue_size=1)
        rospy.Subscriber("/mavros/state", State, self._mavros_callback, queue_size=5)
        rospy.Subscriber("/mavros/rc/out", RCOut, self._rc_out_callback, queue_size=5)

        if self.actuation_enabled:
            self._configure_live_actuation()
            rospy.logwarn("LIVE ACTUATION ENABLED: operator remains responsible for ARM/OFFBOARD")
        else:
            rospy.logwarn("DRY RUN: no command will be sent to MAVROS")

        rospy.Timer(rospy.Duration(1.0 / self.plan_hz), self._plan_timer)
        rospy.Timer(rospy.Duration(1.0 / self.control_hz), self._control_timer)
        rospy.on_shutdown(self._on_shutdown)
        self._write_metadata("running")
        rospy.loginfo(
            "Experiment ready: map=%s method=%s scenario=%s output=%s",
            self.map_mode, self.method, self.scenario, self.result_dir,
        )

    def _load_known_obstacles(self):
        path = rospy.get_param(
            "~obstacle_config",
            os.path.join(self.package_dir, "config", "fixed_obstacles.yaml"),
        )
        with open(path, "r") as stream:
            data = yaml.safe_load(stream) or {}
        scenario = data.get("scenarios", {}).get(self.scenario)
        if scenario is None:
            raise ValueError("scenario %s not found in %s" % (self.scenario, path))
        goal = np.asarray(scenario.get("goal", self.goal)[:2], dtype=float)
        if goal.shape != (2,) or not np.all(np.isfinite(goal)):
            raise ValueError("scenario %s has an invalid goal" % self.scenario)
        self.goal = goal
        if self.map_mode == "unknown":
            return np.empty((0, 3))
        circles = []
        names = set()
        for item in scenario.get("obstacles", []):
            name = str(item.get("name", "obstacle_%d" % (len(circles) + 1)))
            if name in names:
                raise ValueError("scenario %s has duplicate obstacle %s" % (
                    self.scenario, name
                ))
            names.add(name)
            x = float(item["x"])
            y = float(item["y"])
            radius = float(item.get("radius", self.buoy_radius))
            if not np.all(np.isfinite([x, y, radius])) or radius <= 0.0:
                raise ValueError("scenario %s has invalid obstacle %s" % (
                    self.scenario, name
                ))
            inflated_radius = radius + self.ship_radius + self.safety_margin
            if np.linalg.norm(goal - np.array([x, y])) <= inflated_radius:
                raise ValueError("goal is inside the safety area of %s" % name)
            circles.append([x, y, inflated_radius])
        return np.asarray(circles, dtype=float).reshape((-1, 3))

    def _create_result_dir(self):
        root = os.path.expanduser(rospy.get_param(
            "~results_root", os.path.join(self.package_dir, "..", "..", "results")
        ))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        directory = os.path.join(
            root, "%s_%s_%s_%s_%s" % (
                stamp, self.map_mode, self.method, self.scenario, self.run_id
            ),
        )
        os.makedirs(directory, exist_ok=True)
        return directory

    def _configure_live_actuation(self):
        service_name = "/mavros/setpoint_velocity/mav_frame"
        rospy.wait_for_service(service_name, timeout=5.0)
        response = rospy.ServiceProxy(service_name, SetMavFrame)(mav_frame=1)
        if not response.success:
            raise RuntimeError("MAVROS rejected LOCAL_NED velocity frame")

    def _mavros_callback(self, message):
        self.mavros_state = message

    def _rc_out_callback(self, message):
        if len(message.channels) <= max(self.rc_left_channel, self.rc_right_channel):
            return
        self.rc_out_left = int(message.channels[self.rc_left_channel])
        self.rc_out_right = int(message.channels[self.rc_right_channel])
        self.rc_out_ready = True
        self.last_rc_out_time = time.monotonic()

    def _velocity_callback(self, message):
        # PARL was trained with body-frame u/v from velocity_body.
        self.body_velocity[:] = [
            message.twist.linear.x,
            message.twist.linear.y,
            message.twist.angular.z,
        ]

    def _pose_callback(self, message):
        yaw = quaternion_to_yaw(message.pose.orientation)
        x = message.pose.position.x
        y = message.pose.position.y
        with self.lock:
            self.pose = np.array([x, y, yaw], dtype=float)
            self.state = np.array([
                x, y, yaw, self.body_velocity[0], self.body_velocity[1],
                self.body_velocity[2],
            ], dtype=float)
            self.last_pose_stamp = rospy.Time.now()
            if self.start_ros_time is None:
                self.start_ros_time = rospy.Time.now()
            if not self.start_origin_applied:
                self.initial_pose_buffer.append((x, y, yaw))
                if len(self.initial_pose_buffer) >= self.initial_pose_samples:
                    samples = np.asarray(self.initial_pose_buffer, dtype=float)
                    origin = np.mean(samples[:, :2], axis=0)
                    origin_yaw = math.atan2(
                        float(np.mean(np.sin(samples[:, 2]))),
                        float(np.mean(np.cos(samples[:, 2]))),
                    )
                    c0 = math.cos(origin_yaw)
                    s0 = math.sin(origin_yaw)
                    rotation = np.array([[c0, -s0], [s0, c0]], dtype=float)
                    if len(self.known_circles):
                        self.known_circles[:, :2] = (
                            origin + self.known_circles[:, :2].dot(rotation.T)
                        )
                    self.goal = origin + rotation.dot(self.goal)
                    self.initial_origin = np.array([
                        origin[0], origin[1], origin_yaw
                    ], dtype=float)
                    self.start_origin_applied = True
                    self.current_path = None
                    rospy.loginfo(
                        "Applied body-relative origin from %d poses: "
                        "x=%.3f y=%.3f yaw=%.3f; goal=(%.3f, %.3f)",
                        len(self.initial_pose_buffer), origin[0], origin[1], origin_yaw,
                        self.goal[0], self.goal[1],
                    )
            self._update_prediction_errors()

    def _goal_callback(self, message):
        with self.lock:
            self.goal = np.array([
                message.pose.position.x, message.pose.position.y
            ], dtype=float)
            self.current_path = None
            self.completed = False
            self.goal_captured = False
            self.goal_confirm_count = 0
        rospy.loginfo("New experiment goal: %.2f, %.2f", self.goal[0], self.goal[1])

    def _cloud_callback(self, message):
        if rospy.is_shutdown() or self.pose is None:
            return
        try:
            xyz = np.asarray([
                [point[0], point[1], point[2]]
                for point in point_cloud2.read_points(
                    message, field_names=("x", "y", "z"), skip_nans=True
                )
            ], dtype=float)
            if not xyz.size:
                xyz = np.empty((0, 3))
            cos_offset = math.cos(self.laser_offset_yaw)
            sin_offset = math.sin(self.laser_offset_yaw)
            body_xy = np.empty((len(xyz), 2), dtype=float)
            if len(xyz):
                body_xy[:, 0] = (
                    xyz[:, 0] * cos_offset - xyz[:, 1] * sin_offset +
                    self.laser_offset_x
                )
                body_xy[:, 1] = (
                    xyz[:, 0] * sin_offset + xyz[:, 1] * cos_offset +
                    self.laser_offset_y
                )
            ranges = np.linalg.norm(body_xy, axis=1) if len(xyz) else np.array([])
            half_fov = math.radians(np.clip(self.lidar_front_fov_deg, 0.0, 360.0) / 2.0)
            bearings = np.abs(np.arctan2(body_xy[:, 1], body_xy[:, 0])) if len(xyz) else np.array([])
            mask = (
                (ranges >= self.lidar_min_range) &
                (ranges <= self.lidar_max_range) &
                (ranges >= self.lidar_self_mask_radius) &
                (bearings <= half_fov) &
                (xyz[:, 2] >= self.lidar_z_min) &
                (xyz[:, 2] <= self.lidar_z_max)
            ) if len(xyz) else np.zeros(0, dtype=bool)
            filtered = xyz[mask, :2]
            filtered_body = body_xy[mask]

            if len(filtered) and self.lidar_voxel_size > 0.0:
                voxel_keys = np.floor(
                    filtered_body / self.lidar_voxel_size
                ).astype(np.int64)
                _, keep = np.unique(voxel_keys, axis=0, return_index=True)
                keep.sort()
                filtered = filtered[keep]
                filtered_body = filtered_body[keep]

            if self.lidar_max_points > 0 and len(filtered) > self.lidar_max_points:
                nearest = np.argpartition(
                    np.linalg.norm(filtered_body, axis=1), self.lidar_max_points - 1
                )[:self.lidar_max_points]
                filtered = filtered[nearest]
            pose = self.pose.copy()
            world = transform_lidar_to_world(
                filtered, pose[0], pose[1], pose[2],
                self.laser_offset_x, self.laser_offset_y, self.laser_offset_yaw,
            ) if len(filtered) else np.empty((0, 2))
            self.grid_map.update(world, pose[0], pose[1], pose[2])
            with self.lock:
                self.lidar_points = self.grid_map.get_obstacles_in_world(
                    pose[0], pose[1], pose[2]
                )
                self.last_cloud_stamp = rospy.Time.now()
        except Exception as error:
            rospy.logwarn_throttle(2.0, "lidar processing failed: %s", error)

    def _field(self):
        points = self.lidar_points if self.map_mode == "unknown" else []
        return ObstacleField(
            circles=self.known_circles,
            points=points,
            point_inflation=self.point_inflation,
        )

    def _rrt_field(self, field):
        """Inflate the global map by the physics-fallback safety tube.

        Local prediction still evaluates the original physical field and
        subtracts its predictor-specific uncertainty.  Inflating only the
        RRT* copy prevents the global path from using a corridor that the
        local robust checker will immediately reject.
        """
        circles = field.circles.copy()
        if len(circles):
            circles[:, 2] += self.rrt_safety_margin
        return ObstacleField(
            circles=circles,
            points=field.points,
            point_inflation=field.point_inflation + self.rrt_safety_margin,
        )

    @staticmethod
    def _pwm_to_thrust(pwm):
        pwm_points = np.array([1575, 1600, 1625, 1650, 1675, 1700], dtype=float)
        thrust_points = np.array([2, 4, 6, 8, 10, 12], dtype=float)
        return float(np.interp(np.clip(pwm, 1575, 1700), pwm_points, thrust_points))

    def _thrust_sequences(self, speed, turn):
        # The mapper's fitted yaw sign predates the MAVROS/PX4 convention used
        # by this node.  The live bag shows positive cmd_w produces right PWM
        # above left PWM and positive yaw rate, so invert only the predictor
        # input here.  Execution remains owned by PX4.
        # PWMMapper was fitted from desired physical body speed/yaw rate to
        # measured PWM.  Do not feed it the larger MAVROS setpoint required by
        # the PX4 velocity loop; that execution calibration is separate.
        pwm_left, pwm_right = self.pwm_mapper.speed_to_pwm(speed, -turn)
        left = np.full(self.prediction_steps, self._pwm_to_thrust(pwm_left))
        right = np.full(self.prediction_steps, self._pwm_to_thrust(pwm_right))
        return left, right

    def _candidate_in_parl_domain(self, speed, turn):
        """Check turning radius and raw PWM before the mapper clips it."""
        if speed <= 1e-3:
            return abs(turn) <= 1e-3
        if abs(turn) > min(
                self.max_turn_rate, self.max_turn_curvature * speed) + 1e-9:
            return False
        pwm_left, pwm_right = self.pwm_mapper.speed_to_pwm_unclipped(
            speed, -turn
        )
        return (
            self.parl_pwm_min <= pwm_left <= self.parl_pwm_max and
            self.parl_pwm_min <= pwm_right <= self.parl_pwm_max
        )

    def _history_thrusts(self, speed, turn):
        """Return fresh measured thrusts, or None until real history exists."""
        hard_valid = self._rc_in_domain(self.parl_pwm_min, self.parl_pwm_max)
        guard_valid = self._rc_in_domain(self.parl_pwm_guard_min, self.parl_pwm_guard_max)
        valid = hard_valid if self.control_phase == "PARL_CRUISE" else guard_valid
        if valid and self.control_phase != "GOAL_STOP":
            return (
                self._pwm_to_thrust(self.rc_out_left),
                self._pwm_to_thrust(self.rc_out_right),
            )
        return None

    def _rc_in_domain(self, lower, upper):
        return (
            self.parl_use_rc_output_history and self.rc_out_ready and
            time.monotonic() - self.last_rc_out_time <= self.rc_output_max_age and
            lower <= self.rc_out_left <= upper and
            lower <= self.rc_out_right <= upper
        )

    def _reset_parl_startup(self, reason):
        if self.parl is not None:
            self.parl.reset_history()
        self.control_phase = "STARTUP"
        self.valid_rc_streak = 0
        self.predictor_mode = "physics_" + reason

    def _physics_rollout(self, speed, turn):
        left, right = self._thrust_sequences(speed, turn)
        eta = self.state[:3].copy()
        nu = self.state[3:].copy()
        trajectory = []
        for index in range(self.prediction_steps):
            tau = self.physics.propulsion_forces(left[index], right[index])
            eta, nu = self.physics.update(eta, nu, tau, self.prediction_dt)
            trajectory.append(np.concatenate((eta.copy(), nu.copy())))
        return np.asarray(trajectory)

    def _parl_rollout(self, speed, turn):
        left, right = self._thrust_sequences(speed, turn)
        if self.control_phase != "PARL_CRUISE":
            self.predictor_mode = "physics_" + self.control_phase.lower()
            return self._physics_rollout(speed, turn)
        if not self.parl.history_initialized:
            self.predictor_mode = "physics_waiting_history"
            return self._physics_rollout(speed, turn)
        if not self._candidate_in_parl_domain(speed, turn):
            self.predictor_mode = "physics_candidate_domain"
            return self._physics_rollout(speed, turn)
        if not self.parl.thrust_domain_valid(left, right):
            self.predictor_mode = "physics_candidate_domain"
            return self._physics_rollout(speed, turn)
        try:
            prediction = self.parl.predict(self.state.copy(), left, right)
            self.predictor_mode = "parl"
            return prediction
        except Exception as error:
            self.predictor_mode = "physics_parl_error"
            rospy.logwarn_throttle(2.0, "PARL fallback to physics: %s", error)
            return self._physics_rollout(speed, turn)

    def _parl_uncertainty(self, count):
        """Conservative position-error tube for deterministic PARL output.

        The current network predicts residual means only, so this is a
        calibrated safety tube, not a learned probability interval.
        """
        if not self.parl_uncertainty_enabled:
            return np.zeros(count, dtype=float)
        if len(self.parl_uncertainty_profile):
            if count == len(self.parl_uncertainty_profile):
                return self.parl_uncertainty_profile.copy()
            return np.interp(
                np.linspace(0.0, 1.0, count),
                np.linspace(0.0, 1.0, len(self.parl_uncertainty_profile)),
                self.parl_uncertainty_profile,
            )
        return np.zeros(count, dtype=float)

    def _prediction_uncertainty(self, count, predictor_mode=None):
        """Return the safety tube for the predictor that actually ran."""
        mode = self.predictor_mode if predictor_mode is None else predictor_mode
        if mode == "parl":
            return self._parl_uncertainty(count)
        return np.full(count, self.physics_fallback_uncertainty, dtype=float)

    def _candidate_uncertainty(self, _speed, _turn, trajectory):
        """Called immediately after each rollout, before its mode can change."""
        mode = self.predictor_mode
        return self._prediction_uncertainty(len(trajectory), mode), mode

    def _robust_prediction_clearance(self, prediction, field, method=None):
        margins = (
            self._prediction_uncertainty(len(prediction))
            if method == "u_parl_rrt_star" else np.zeros(len(prediction), dtype=float)
        )
        return float(np.min(field.clearance(prediction[:, :2]) - margins))

    @staticmethod
    def _sample_path(path, sample_step=0.15):
        """Densely sample a polyline for clearance scoring and safety checks."""
        path = np.asarray(path, dtype=float)
        samples = [path[0]]
        for start, end in zip(path[:-1], path[1:]):
            length = float(np.linalg.norm(end - start))
            count = max(2, int(math.ceil(length / sample_step)) + 1)
            samples.extend(np.linspace(start, end, count)[1:])
        return np.asarray(samples)

    def _score_rrt_path(self, path, initial_yaw, field):
        """Return total cost and interpretable terms for one safe RRT* path."""
        path = np.asarray(path, dtype=float)
        segments = np.diff(path, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        valid = lengths > 1e-8
        path_length = float(np.sum(lengths))
        headings = np.arctan2(segments[valid, 1], segments[valid, 0])
        initial_heading_change = (
            abs(wrap_angle(float(headings[0]) - float(initial_yaw)))
            if len(headings) else 0.0
        )
        total_curvature = float(np.sum([
            abs(wrap_angle(float(headings[index] - headings[index - 1])))
            for index in range(1, len(headings))
        ]))
        min_clearance = field.minimum_clearance(self._sample_path(path))
        clearance_penalty = (
            0.0 if not np.isfinite(min_clearance)
            else 1.0 / max(min_clearance, 0.10)
        )
        cost = (
            self.rrt_score_length_weight * path_length +
            self.rrt_score_heading_weight * initial_heading_change +
            self.rrt_score_curvature_weight * total_curvature +
            self.rrt_score_clearance_weight * clearance_penalty
        )
        return {
            "cost": float(cost),
            "length": path_length,
            "initial_heading_change": initial_heading_change,
            "total_curvature": total_curvature,
            "min_clearance": float(min_clearance),
        }

    def _plan_rrt_candidates(self, start, goal, initial_yaw, field):
        """Plan independent RRT* candidates and choose the lowest safe cost."""
        started = time.monotonic()
        candidates = []
        for seed, planner in self.rrt_candidates:
            if (candidates and
                    time.monotonic() - started >= self.rrt_total_time_budget):
                break
            path, elapsed, iterations = planner.plan(start, goal, field)
            if path is None or not self._path_safe(path, field):
                candidates.append({
                    "seed": seed, "valid": False,
                    "planning_time": float(elapsed), "iterations": int(iterations),
                })
                continue
            terms = self._score_rrt_path(path, initial_yaw, field)
            if terms["min_clearance"] < self.rrt_min_clearance:
                candidates.append(dict(
                    terms, seed=seed, valid=False,
                    reject_reason="insufficient_clearance",
                    planning_time=float(elapsed), iterations=int(iterations),
                ))
                continue
            candidates.append(dict(
                terms, seed=seed, valid=True, path=path,
                planning_time=float(elapsed), iterations=int(iterations),
            ))

        valid = [candidate for candidate in candidates if candidate["valid"]]
        total_elapsed = time.monotonic() - started
        if not valid:
            diagnostics = {
                "selected_seed": None,
                "candidate_count": len(candidates),
                "valid_candidate_count": 0,
                "total_planning_time": total_elapsed,
                "candidates": candidates,
            }
            return None, total_elapsed, diagnostics

        selected = min(valid, key=lambda candidate: candidate["cost"])
        diagnostics = {
            "selected_seed": selected["seed"],
            "selected_cost": selected["cost"],
            "selected_length": selected["length"],
            "selected_min_clearance": selected["min_clearance"],
            "selected_initial_heading_change": selected["initial_heading_change"],
            "selected_total_curvature": selected["total_curvature"],
            "candidate_count": len(candidates),
            "valid_candidate_count": len(valid),
            "total_planning_time": total_elapsed,
            "candidates": [
                {key: value for key, value in candidate.items() if key != "path"}
                for candidate in candidates
            ],
        }
        return selected["path"], total_elapsed, diagnostics

    def _plan_timer(self, event):
        if not self.plan_lock.acquire(False):
            rospy.logwarn_throttle(
                2.0, "local planner cycle skipped: previous cycle still running"
            )
            return
        try:
            self._plan_cycle(event)
        finally:
            self.plan_lock.release()

    def _plan_cycle(self, _event):
        with self.lock:
            if self.state is None or self.completed:
                return
            if not self.start_origin_applied:
                self._set_command(0.0, 0.0, "waiting_for_initial_pose")
                return
            if self.map_mode != "known" and not self._lidar_fresh():
                self._set_command(0.0, 0.0, "waiting_for_lidar")
                return
            field = self._field()
            state = self.state.copy()
            goal = self.goal.copy()

        goal_distance = float(np.linalg.norm(goal - state[:2]))
        speed_norm = float(np.linalg.norm(state[3:5]))
        if not self.goal_captured and goal_distance <= self.goal_tolerance:
            self.goal_captured = True
            self.control_phase = "GOAL_STOP"
            self.valid_rc_streak = 0
            if self.parl is not None:
                self.parl.reset_history()
            self.goal_confirm_count = 0
            self.current_path = None
            self.current_prediction = None
            rospy.loginfo(
                "Goal region captured at %.3f m; stopping before settlement",
                goal_distance,
            )
        if self.goal_captured:
            if speed_norm <= self.goal_speed_tolerance:
                self.goal_confirm_count += 1
            else:
                self.goal_confirm_count = 0
            if self.goal_confirm_count >= self.goal_confirm_cycles:
                self.completed = True
                self._set_command(0.0, 0.0, "goal_reached")
                self._write_metadata("completed")
                rospy.loginfo("Experiment goal region reached and settled")
            else:
                self._set_command(0.0, 0.0, "goal_captured_stopping")
                self._record(0.0, field)
            return

        started = time.monotonic()
        if self.method == "apf":
            speed, turn, path = self.apf.command(
                state, goal, field, self.cruise_speed
            )
            planning_time = time.monotonic() - started
            prediction = geometric_rollout(
                state, speed, turn, self.prediction_steps, self.prediction_dt
            )
        else:
            rrt_field = self._rrt_field(field)
            cross_track = self._path_distance(state[:2], self.current_path)
            needs_replan = (
                self.current_path is None or
                self.last_plan_position is None or
                cross_track > self.replan_cross_track or
                not self._path_safe(self.current_path, rrt_field)
            )
            planning_time = 0.0
            if needs_replan:
                path, planning_time, diagnostics = self._plan_rrt_candidates(
                    state[:2], goal, state[2], rrt_field
                )
                self.replan_count += 1
                self.last_plan_position = state[:2].copy()
                self.last_plan_time = planning_time
                self.last_rrt_diagnostics = diagnostics
                diagnostics_text = json.dumps(
                    diagnostics, ensure_ascii=False, sort_keys=True
                )
                self._safe_publish(
                    self.planner_diagnostics_pub, String(data=diagnostics_text)
                )
                rospy.loginfo("RRT* candidate selection: %s", diagnostics_text)
                if path is None:
                    self.plan_failure_count += 1
                    self.current_path = None
                    self._set_command(0.0, 0.0, "rrt_no_path")
                    self._record(planning_time, field)
                    return
                self.current_path = path
            path = self.current_path
            # A detour path (more than the direct start/goal segment) uses
            # the higher avoidance speed limit; a direct path stays at the
            # normal cruise limit. PARL still rejects unsafe high-speed
            # candidates using the predicted robust clearance.
            path_speed_limit = (
                self.avoidance_speed if len(path) > 2 else self.cruise_speed
            )
            speed, turn = path_command(
                state, path, path_speed_limit, self.max_turn_rate
            )
            if goal_distance < self.goal_slowdown_distance:
                speed *= max(0.20, goal_distance / self.goal_slowdown_distance)
            prediction = geometric_rollout(
                state, speed, turn, self.prediction_steps, self.prediction_dt
            )
            if self.method in ("rrt_physics", "parl_rrt_star", "u_parl_rrt_star"):
                rollout = (
                    self._physics_rollout if self.method == "rrt_physics"
                    else self._parl_rollout
                )
                # The deployed PARL model was trained on forward-moving data:
                # u=0.46..1.31 m/s and both PWM channels in 1575..1700.  For
                # known-map PARL runs, do not offer the low-speed candidates
                # that repeatedly drove one PX4 output below that domain.
                if (self.map_mode == "known" and
                        self.method in ("parl_rrt_star", "u_parl_rrt_star")):
                    normal_speed_candidates = [0.70, 0.75, 0.80]
                    recovery_speed_candidates = [0.70, 0.75, 0.80]
                else:
                    normal_speed_candidates = [0.30, 0.45, 0.60, 0.80]
                    recovery_speed_candidates = [0.15, 0.22, 0.30, 0.45, 0.60, 0.80]
                selected = select_predicted_command(
                    speed, turn, field, rollout, self.max_turn_rate,
                    uncertainty_margin=(self._candidate_uncertainty
                                        if self.method == "u_parl_rrt_star" else None),
                    speed_candidates=normal_speed_candidates,
                    reference_path=path,
                    goal=goal,
                )
                command_reason = "planned"
                if selected is None:
                    # The vessel cannot rotate in place.  Retry with relaxed
                    # path-tracking gates while retaining the same 3-second
                    # rollout, obstacle and uncertainty checks.  Only stop if
                    # even this forward-turning recovery has no safe result.
                    selected = select_predicted_command(
                        speed, turn, field, rollout, self.max_turn_rate,
                        uncertainty_margin=(self._candidate_uncertainty
                                            if self.method == "u_parl_rrt_star" else None),
                        speed_candidates=recovery_speed_candidates,
                        reference_path=path,
                        goal=goal,
                        recovery_mode=True,
                    )
                    command_reason = "planned_path_recovery"
                if selected is None:
                    reused = self._validated_last_safe_command(field, rollout)
                    if reused is None:
                        self._set_command(0.0, 0.0, "prediction_no_safe_command")
                        self.current_prediction = prediction
                        self._record(planning_time, field)
                        return
                    speed, turn, prediction, selected_predictor_mode = reused
                    command_reason = "planned_safe_hold"
                else:
                    (
                        _, speed, turn, prediction, _clearance, _raw_clearance,
                        selected_predictor_mode,
                    ) = selected
                if selected_predictor_mode is not None:
                    self.predictor_mode = selected_predictor_mode

        predicted_clearance = self._robust_prediction_clearance(
            prediction, field, self.method
        )
        if predicted_clearance <= self.emergency_clearance:
            self._set_command(0.0, 0.0, "predicted_collision")
        elif field.minimum_clearance(state[:2].reshape(1, 2)) <= self.emergency_clearance:
            self._set_command(0.0, 0.0, "emergency_clearance")
        else:
            self._set_command(speed, turn, command_reason if self.method in (
                "rrt_physics", "parl_rrt_star", "u_parl_rrt_star"
            ) else "planned")
            if (self.method in ("rrt_physics", "parl_rrt_star", "u_parl_rrt_star") and
                    command_reason != "planned_safe_hold" and speed > 1e-3 and
                    self._candidate_in_parl_domain(speed, turn)):
                self.last_safe_command = (float(speed), float(turn))
                self.last_safe_command_time = time.monotonic()
        self.current_path = path
        self.current_prediction = prediction
        self._queue_prediction(prediction)
        self._publish_visualization(field)
        self._record(planning_time, field)

    def _validated_last_safe_command(self, field, rollout):
        """Reuse a recent command only after predicting it from current state."""
        if self.last_safe_command is None:
            return None
        if time.monotonic() - self.last_safe_command_time > self.safe_command_timeout:
            return None
        speed, turn = self.last_safe_command
        if not self._candidate_in_parl_domain(speed, turn):
            return None
        prediction = rollout(speed, turn)
        if prediction is None or len(prediction) == 0:
            return None
        predictor_mode = self.predictor_mode
        if self._robust_prediction_clearance(
                prediction, field, self.method) <= self.emergency_clearance:
            return None
        return speed, turn, prediction, predictor_mode

    def _path_safe(self, path, field):
        if path is None or len(path) < 2:
            return False
        return all(field.segment_safe(path[index], path[index + 1])
                   for index in range(len(path) - 1))

    @staticmethod
    def _path_distance(position, path):
        if path is None or len(path) == 0:
            return np.inf
        path = np.asarray(path, dtype=float)
        position = np.asarray(position, dtype=float)
        if len(path) == 1:
            return float(np.linalg.norm(position - path[0]))
        starts = path[:-1]
        segments = path[1:] - starts
        lengths_squared = np.sum(segments * segments, axis=1)
        ratios = np.divide(
            np.sum((position - starts) * segments, axis=1),
            lengths_squared,
            out=np.zeros_like(lengths_squared),
            where=lengths_squared > 1e-12,
        )
        projections = starts + np.clip(ratios, 0.0, 1.0)[:, None] * segments
        return float(np.min(np.linalg.norm(projections - position, axis=1)))

    def _pose_fresh(self):
        return (rospy.Time.now() - self.last_pose_stamp).to_sec() <= self.pose_timeout

    def _lidar_fresh(self):
        return (rospy.Time.now() - self.last_cloud_stamp).to_sec() <= self.lidar_timeout

    def _set_command(self, speed, turn, status):
        speed = float(np.clip(speed, 0.0, self.velocity_command_max))
        turn = float(np.clip(turn, -self.max_turn_rate, self.max_turn_rate))
        # Forward-only differential thrust cannot produce an in-place yaw rate.
        if speed <= 1e-3:
            speed, turn = 0.0, 0.0
        self.current_command = (speed, turn)
        self._safe_publish(self.status_pub, String(data=status))

    @staticmethod
    def _safe_publish(publisher, message):
        if rospy.is_shutdown():
            return False
        try:
            publisher.publish(message)
            return True
        except rospy.ROSException:
            return False

    def _control_timer(self, _event):
        if rospy.is_shutdown():
            return
        speed, turn = self.current_command
        safe = self._pose_fresh()
        if self.map_mode != "known":
            safe = safe and self._lidar_fresh()
        if not safe or self.completed:
            speed, turn = 0.0, 0.0

        command_speed, angle = self._encode_rover_velocity(speed, turn)
        self.current_exec_command = (command_speed, angle)

        diagnostic = TwistStamped()
        diagnostic.header.stamp = rospy.Time.now()
        diagnostic.header.frame_id = "base_link"
        diagnostic.twist.linear.x = speed
        diagnostic.twist.angular.z = turn
        self._safe_publish(self.command_pub, diagnostic)

        if self.parl is not None and self.state is not None:
            now = time.monotonic()
            if now - self.last_history_time >= self.prediction_dt:
                if self.control_phase == "PARL_CRUISE" and not self._rc_in_domain(
                        self.parl_pwm_min, self.parl_pwm_max):
                    self._reset_parl_startup("rc_domain_exit")
                thrusts = self._history_thrusts(speed, turn)
                if thrusts is not None:
                    self.parl.update_history(self.state, thrusts[0], thrusts[1])
                    self.valid_rc_streak += 1
                    if (self.control_phase == "STARTUP" and
                            self.valid_rc_streak >= self.parl_enter_cycles and
                            self.parl.history_initialized):
                        self.control_phase = "PARL_CRUISE"
                        self.predictor_mode = "parl_ready"
                        rospy.loginfo("PARL_CRUISE entered with %d valid RC samples",
                                      self.valid_rc_streak)
                elif self.control_phase == "STARTUP":
                    self._reset_parl_startup("waiting_guard")
                self.last_history_time = now

        if not self.actuation_enabled:
            return
        armed_offboard = (
            self.mavros_state is not None and
            self.mavros_state.armed and
            self.mavros_state.mode == "OFFBOARD"
        )
        if not armed_offboard:
            speed, turn = 0.0, 0.0
        command_speed, angle = self._encode_rover_velocity(speed, turn)
        self.current_exec_command = (command_speed, angle)
        output = TwistStamped()
        output.header.stamp = rospy.Time.now()
        output.twist.linear.x = -command_speed * math.sin(angle)
        output.twist.linear.y = command_speed * math.cos(angle)
        self._safe_publish(self.mavros_command_pub, output)


    def _encode_rover_velocity(self, speed, turn):
        """Encode planner v/w for this PX4 Rover LOCAL_NED interface.

        Rover consumes LOCAL_NED x/y as right/forward body-like components;
        this is intentionally not a second yaw rotation. The same convention
        MAVROS frame service is set to 1 for the deployed rover interface.
        """
        # Keep the executed translational speed identical to the speed used by
        # RRT tracking and the PARL rollout.  A gain here would make PARL
        # predict a different actuator command from the one sent to MAVROS.
        command_speed = self._execution_command_speed(speed, turn)
        angle = (
            math.atan2(self.turn_angle_gain * turn, max(speed, 0.05))
            if speed > 0.05 else 0.0
        )
        return command_speed, float(np.clip(
            angle, -self.max_velocity_angle, self.max_velocity_angle
        ))

    def _execution_command_speed(self, speed, turn):
        """Map planned physical speed to the calibrated PX4 velocity setpoint."""
        speed = float(np.clip(speed, 0.0, self.velocity_command_max))
        if speed <= 1e-3 or self.max_turn_rate <= 1e-6:
            return speed
        turn_fraction = min(1.0, abs(float(turn)) / self.max_turn_rate)
        compensated = speed * self.velocity_command_gain * (
            1.0 + self.turn_speed_compensation_gain * turn_fraction
        )
        return float(np.clip(compensated, 0.0, self.actuation_velocity_max))

    def _queue_prediction(self, trajectory):
        now = rospy.Time.now().to_sec()
        for index, point in enumerate(trajectory):
            self.pending_predictions.append((
                now + (index + 1) * self.prediction_dt,
                np.asarray(point[:2], dtype=float),
            ))
        cutoff = now - 0.5
        self.pending_predictions = [
            item for item in self.pending_predictions if item[0] >= cutoff
        ]

    def _update_prediction_errors(self):
        if self.pose is None:
            return
        now = rospy.Time.now().to_sec()
        due = [item for item in self.pending_predictions if item[0] <= now]
        self.pending_predictions = [item for item in self.pending_predictions if item[0] > now]
        if due:
            closest = min(due, key=lambda item: abs(item[0] - now))
            self.prediction_errors.append(float(np.linalg.norm(self.pose[:2] - closest[1])))

    def _path_message(self, points):
        message = Path()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = self.fixed_frame
        if points is None:
            return message
        for point in points:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(point[0])
            pose.pose.position.y = float(point[1])
            pose.pose.orientation.w = 1.0
            message.poses.append(pose)
        return message

    def _publish_visualization(self, field):
        if rospy.is_shutdown():
            return
        self._safe_publish(self.path_pub, self._path_message(self.current_path))
        self._safe_publish(self.prediction_pub, self._path_message(self.current_prediction))
        markers = MarkerArray()
        for index, circle in enumerate(field.circles):
            marker = Marker()
            marker.header.frame_id = self.fixed_frame
            marker.header.stamp = rospy.Time.now()
            marker.ns = "known_obstacles"
            marker.id = index
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.pose.position.x = float(circle[0])
            marker.pose.position.y = float(circle[1])
            marker.pose.orientation.w = 1.0
            physical_radius = max(0.01, circle[2] - self.ship_radius - self.safety_margin)
            marker.scale.x = marker.scale.y = 2.0 * physical_radius
            marker.scale.z = 0.4
            marker.color.r = 0.9
            marker.color.g = 0.2
            marker.color.b = 0.1
            marker.color.a = 0.8
            markers.markers.append(marker)
        self._safe_publish(self.marker_pub, markers)

    def _record(self, planning_time, field):
        if self.state is None:
            return
        now = rospy.Time.now()
        elapsed = (
            (now - self.start_ros_time).to_sec() if self.start_ros_time is not None else 0.0
        )
        path_length = 0.0
        if self.current_path is not None and len(self.current_path) > 1:
            path_length = float(np.sum(np.linalg.norm(
                np.diff(self.current_path, axis=0), axis=1
            )))
        prediction_error = (
            self.prediction_errors[-1] if self.prediction_errors else float("nan")
        )
        row = {
            "time": elapsed,
            "x": self.state[0],
            "y": self.state[1],
            "yaw": self.state[2],
            "u": self.state[3],
            "v": self.state[4],
            "r": self.state[5],
            "goal_distance": float(np.linalg.norm(self.goal - self.state[:2])),
            "min_clearance": field.minimum_clearance(self.state[:2].reshape(1, 2)),
            "cmd_v": self.current_command[0],
            "cmd_w": self.current_command[1],
            "exec_v": self.current_exec_command[0],
            "exec_angle": self.current_exec_command[1],
            "control_phase": self.control_phase,
            "valid_rc_streak": self.valid_rc_streak,
            "planning_time_ms": planning_time * 1000.0,
            "replan_count": self.replan_count,
            "path_length": path_length,
            "prediction_error": prediction_error,
            "predictor_mode": self.predictor_mode,
            "parl_history_count": (
                self.parl.history_count if self.parl is not None else 0
            ),
            "rc_left_pwm": self.rc_out_left,
            "rc_right_pwm": self.rc_out_right,
            "map_mode": self.map_mode,
            "method": self.method,
            "scenario": self.scenario,
            "run_id": self.run_id,
            "dry_run": self.dry_run,
        }
        # Shutdown callbacks and rospy timers run on different threads. Keep
        # the final file write atomic with respect to closing the CSV file.
        with self.lock:
            if self.shutdown_written or self.csv_file.closed:
                return
            self.rows.append(row.copy())
            self.csv_writer.writerow(row)
            self.csv_file.flush()

    def _write_metadata(self, status):
        metadata = {
            "status": status,
            "map_mode": self.map_mode,
            "method": self.method,
            "scenario": self.scenario,
            "run_id": self.run_id,
            "dry_run": self.dry_run,
            "actuation_enabled": self.actuation_enabled,
            "ship_radius_m": self.ship_radius,
            "buoy_radius_m": self.buoy_radius,
            "safety_margin_m": self.safety_margin,
            "goal": self.goal.tolist(),
            "obstacle_coordinate_mode": self.obstacle_coordinate_mode,
            "start_origin_applied": self.start_origin_applied,
            "initial_pose_samples": self.initial_pose_samples,
            "initial_origin": (
                self.initial_origin.tolist() if self.initial_origin is not None else None
            ),
            "goal_tolerance_m": self.goal_tolerance,
            "goal_speed_tolerance_mps": self.goal_speed_tolerance,
            "goal_confirm_cycles": self.goal_confirm_cycles,
            "goal_captured": self.goal_captured,
            "cruise_speed_mps": self.cruise_speed,
            "avoidance_speed_mps": self.avoidance_speed,
            "velocity_command_gain": self.velocity_command_gain,
            "velocity_command_max_mps": self.velocity_command_max,
            "max_turn_rate_radps": self.max_turn_rate,
            "max_turn_curvature_rad_per_m": self.max_turn_curvature,
            "parl_pwm_domain": [self.parl_pwm_min, self.parl_pwm_max],
            "parl_pwm_guard_domain": [self.parl_pwm_guard_min, self.parl_pwm_guard_max],
            "parl_enter_cycles": self.parl_enter_cycles,
            "control_phase": self.control_phase,
            "valid_rc_streak": self.valid_rc_streak,
            "velocity_topic": self.velocity_topic,
            "turn_angle_gain": self.turn_angle_gain,
            "max_velocity_angle_rad": self.max_velocity_angle,
            "parl_use_rc_output_history": self.parl_use_rc_output_history,
            "rc_output_max_age_s": self.rc_output_max_age,
            "parl_uncertainty_enabled": self.parl_uncertainty_enabled,
            "parl_uncertainty_profile_m": self.parl_uncertainty_profile.tolist(),
            "physics_fallback_uncertainty_m": self.physics_fallback_uncertainty,
            "rrt_safety_margin_m": self.rrt_safety_margin,
            "rrt_min_clearance_m": self.rrt_min_clearance,
            "safe_command_timeout_s": self.safe_command_timeout,
            "rrt_candidate_seeds": self.rrt_candidate_seeds,
            "rrt_candidate_time_budget_s": self.rrt_candidate_time_budget,
            "rrt_total_time_budget_s": self.rrt_total_time_budget,
            "rrt_score_weights": {
                "length": self.rrt_score_length_weight,
                "initial_heading_change": self.rrt_score_heading_weight,
                "total_curvature": self.rrt_score_curvature_weight,
                "inverse_clearance": self.rrt_score_clearance_weight,
            },
            "last_rrt_diagnostics": self.last_rrt_diagnostics,
            "local_planner_hz": self.plan_hz,
            "control_hz": self.control_hz,
            "turn_speed_compensation_gain": self.turn_speed_compensation_gain,
            "actuation_velocity_max_mps": self.actuation_velocity_max,
            "replan_count": self.replan_count,
            "plan_failure_count": self.plan_failure_count,
            "result_dir": self.result_dir,
        }
        with open(os.path.join(self.result_dir, "metadata.json"), "w") as stream:
            json.dump(metadata, stream, indent=2, ensure_ascii=False)

    def _on_shutdown(self):
        try:
            with self.lock:
                if self.shutdown_written:
                    return
                self.shutdown_written = True
                if self.actuation_enabled:
                    stop = TwistStamped()
                    stop.header.stamp = rospy.Time.now()
                    stop.header.frame_id = self.fixed_frame
                    stop.twist.linear.x = 0.0
                    stop.twist.linear.y = 0.0
                    try:
                        self.mavros_command_pub.publish(stop)
                    except rospy.ROSException:
                        pass
                self.current_command = (0.0, 0.0)
                self.csv_file.flush()
                self.csv_file.close()
            self._write_metadata("completed" if self.completed else "stopped")
            self._generate_figures()
        except Exception as error:
            rospy.logerr("result finalization failed: %s", error)

    def _generate_figures(self):
        if not self.rows:
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        time_values = np.asarray([row["time"] for row in self.rows])
        x = np.asarray([row["x"] for row in self.rows])
        y = np.asarray([row["y"] for row in self.rows])
        clearance = np.asarray([row["min_clearance"] for row in self.rows])
        cmd_v = np.asarray([row["cmd_v"] for row in self.rows])
        cmd_w = np.asarray([row["cmd_w"] for row in self.rows])
        planning = np.asarray([row["planning_time_ms"] for row in self.rows])

        figure, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes[0, 0].plot(x, y, "b-", label="actual trajectory")
        axes[0, 0].scatter([self.goal[0]], [self.goal[1]], marker="*", s=150, label="goal")
        for circle in self.known_circles:
            physical = max(0.01, circle[2] - self.ship_radius - self.safety_margin)
            axes[0, 0].add_patch(plt.Circle(circle[:2], physical, color="r", alpha=0.35))
        axes[0, 0].axis("equal")
        axes[0, 0].set_title("USV trajectory")
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        axes[0, 1].plot(time_values, clearance)
        axes[0, 1].axhline(0.0, color="r", linestyle="--")
        axes[0, 1].set_title("Safety clearance")
        axes[0, 1].set_ylabel("clearance (m)")
        axes[0, 1].grid(True)

        axes[1, 0].plot(time_values, cmd_v, label="v")
        axes[1, 0].plot(time_values, cmd_w, label="w")
        axes[1, 0].set_title("Control command")
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        axes[1, 1].plot(time_values, planning)
        axes[1, 1].set_title("Planning time")
        axes[1, 1].set_ylabel("ms")
        axes[1, 1].grid(True)
        figure.suptitle("%s / %s / %s" % (
            self.map_mode, self.method, self.scenario
        ))
        figure.tight_layout()
        figure.savefig(os.path.join(self.result_dir, "experiment_summary.png"), dpi=200)
        figure.savefig(os.path.join(self.result_dir, "experiment_summary.pdf"))
        plt.close(figure)

        if self.prediction_errors:
            figure = plt.figure(figsize=(8, 4))
            plt.plot(self.prediction_errors)
            plt.xlabel("matched prediction sample")
            plt.ylabel("position error (m)")
            plt.title("Motion prediction error")
            plt.grid(True)
            figure.tight_layout()
            figure.savefig(os.path.join(self.result_dir, "prediction_error.png"), dpi=200)
            figure.savefig(os.path.join(self.result_dir, "prediction_error.pdf"))
            plt.close(figure)


if __name__ == "__main__":
    try:
        PhysicalExperimentNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    except Exception as exc:
        rospy.logfatal("physical experiment failed: %s", exc)
        raise
