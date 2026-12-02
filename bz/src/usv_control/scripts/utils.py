#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数集合
"""

import numpy as np
import yaml
import math
import rospy


def load_yaml_config(filepath):
    """加载YAML配置文件"""
    try:
        with open(filepath, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        rospy.logerr(f"加载配置文件失败: {filepath}, 错误: {e}")
        return None


def normalize_angle(angle):
    """将角度归一化到 [-pi, pi]"""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def quaternion_to_yaw(q):
    """
    从四元数提取偏航角 (弧度)
    q: geometry_msgs/Quaternion 或包含 w,x,y,z 的对象
    """
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def transform_lidar_to_world(lidar_points, robot_x, robot_y, robot_psi,
                             offset_x, offset_y, offset_yaw):
    """
    手动坐标变换: 激光雷达坐标系 → 世界坐标系
    
    变换链:
        激光雷达点 → (旋转offset_yaw + 平移offset) → 船体坐标系
        → (旋转robot_psi + 平移robot_pos) → 世界坐标系
    
    Args:
        lidar_points: (N, 2) 雷达坐标系下的点
        robot_x, robot_y, robot_psi: 船在世界坐标系下的位置和航向
        offset_x, offset_y, offset_yaw: 雷达相对船体的偏移
    
    Returns:
        world_points: (N, 2) 世界坐标系下的点
    """
    if len(lidar_points) == 0:
        return np.array([])
    
    pts = lidar_points[:, :2].copy()
    
    # 步骤1: 激光雷达 → 船体坐标系
    cos_yaw = np.cos(offset_yaw)
    sin_yaw = np.sin(offset_yaw)
    
    body_x = pts[:, 0] * cos_yaw - pts[:, 1] * sin_yaw + offset_x
    body_y = pts[:, 0] * sin_yaw + pts[:, 1] * cos_yaw + offset_y
    
    # 步骤2: 船体 → 世界坐标系
    cos_psi = np.cos(robot_psi)
    sin_psi = np.sin(robot_psi)
    
    world_x = body_x * cos_psi - body_y * sin_psi + robot_x
    world_y = body_x * sin_psi + body_y * cos_psi + robot_y
    
    return np.column_stack([world_x, world_y])


def speed_to_thrust(v, w, config):
    """
    速度 → 推力映射
    
    物理原理:
        总推力 ∝ 速度 (通过 base_speed/base_thrust 标定)
        推力差 ∝ 角速度 (通过 turn_gain 标定)
    
    Args:
        v: 前进速度 (m/s)
        w: 偏航角速度 (rad/s)
        config: 参数字典
    
    Returns:
        T_left, T_right: 左右推力 (N)
    """
    base_speed = config['mapping']['base_speed']
    base_thrust = config['mapping']['base_thrust']
    turn_gain = config['mapping']['turn_gain']
    
    # 总推力与速度成正比
    total_thrust = base_thrust * (v / base_speed)
    
    # 推力差与角速度成正比
    diff_thrust = w * turn_gain
    
    T_left = total_thrust - diff_thrust
    T_right = total_thrust + diff_thrust
    
    # 限制推力范围 (2N ~ 12N)
    T_left = np.clip(T_left, 2.0, 12.0)
    T_right = np.clip(T_right, 2.0, 12.0)
    
    return T_left, T_right


def compute_min_distance_to_obstacles(trajectory, obstacles):
    """
    计算轨迹与障碍物的最小距离
    
    Args:
        trajectory: (N, 6) 预测轨迹 [x, y, psi, u, v, r]
        obstacles: (M, 2) 世界坐标系下的障碍物点云
    
    Returns:
        min_dist: 最小距离 (m)
    """
    if len(obstacles) == 0:
        return 100.0
    
    positions = trajectory[:, :2]
    min_dist = np.inf
    
    for pos in positions:
        dists = np.linalg.norm(obstacles - pos, axis=1)
        min_local = np.min(dists)
        if min_local < min_dist:
            min_dist = min_local
            if min_dist < 0.01:
                return 0.0
    
    return min_dist


def get_front_obstacle_distance_body(obstacles_world, robot_x, robot_y, robot_psi, fov_deg=30):
    """
    计算船体坐标系下正前方障碍物的最小距离 (仅考虑前方±fov_deg范围内)
    
    Args:
        obstacles_world: (N, 2) 世界坐标系下的障碍物点云
        robot_x, robot_y, robot_psi: 船在世界坐标系下的位置和航向
        fov_deg: 视野半角 (度), 默认 ±30°
    
    Returns:
        min_dist: 正前方最小距离 (m), 若无障碍物返回100.0
    """
    if len(obstacles_world) == 0:
        return 100.0
    
    # 障碍物转换到船体坐标系
    dx = obstacles_world[:, 0] - robot_x
    dy = obstacles_world[:, 1] - robot_y
    
    cos_psi = np.cos(-robot_psi)
    sin_psi = np.sin(-robot_psi)
    body_x = dx * cos_psi - dy * sin_psi
    body_y = dx * sin_psi + dy * cos_psi
    
    # 只取前方 (body_x > 0) 且在视场范围内
    fov_rad = np.radians(fov_deg)
    angles = np.arctan2(body_y, body_x)
    mask = (body_x > 0.1) & (np.abs(angles) < fov_rad)
    
    if not np.any(mask):
        return 100.0
    
    distances = np.sqrt(body_x[mask]**2 + body_y[mask]**2)
    return np.min(distances)


def get_obstacle_direction_body(obstacles_world, robot_x, robot_y, robot_psi, fov_deg=60):
    """
    判断障碍物主要在船体坐标系的哪一侧 (仅考虑前方±fov_deg范围内)
    
    Returns:
        'left'   : 障碍物主要在左侧 → 优先右转
        'right'  : 障碍物主要在右侧 → 优先左转
        'center' : 障碍物在正前方
        'none'   : 无障碍物
    """
    if len(obstacles_world) == 0:
        return 'none'
    
    dx = obstacles_world[:, 0] - robot_x
    dy = obstacles_world[:, 1] - robot_y
    
    cos_psi = np.cos(-robot_psi)
    sin_psi = np.sin(-robot_psi)
    body_x = dx * cos_psi - dy * sin_psi
    body_y = dx * sin_psi + dy * cos_psi
    
    # 只取前方 (body_x > 0) 且在视场范围内
    fov_rad = np.radians(fov_deg)
    angles = np.arctan2(body_y, body_x)
    mask = (body_x > 0.1) & (np.abs(angles) < fov_rad)
    
    if not np.any(mask):
        return 'none'
    
    avg_y = np.mean(body_y[mask])
    
    if avg_y > 1.0:
        return 'left'
    elif avg_y < -1.0:
        return 'right'
    else:
        return 'center'
