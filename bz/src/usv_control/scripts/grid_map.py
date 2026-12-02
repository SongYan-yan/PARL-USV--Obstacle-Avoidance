#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""世界坐标系下的滑动窗口障碍物地图。"""

import numpy as np
import threading
from collections import deque


class LocalGridMap:
    def __init__(self, width=20.0, height=20.0, resolution=0.1,
                 history_frames=10, obstacle_threshold=2):
        """
        Args:
            width: 地图宽度 (米)
            height: 地图高度 (米)
            resolution: 栅格分辨率 (米)
            history_frames: 点云滑动窗口帧数
            obstacle_threshold: 同一世界体素至少被多少帧观测到
        """
        self.resolution = resolution
        self.width = width
        self.height = height
        self.history_frames = history_frames
        self.obstacle_threshold = obstacle_threshold

        # 每帧保存世界体素键；计数表示该体素被多少个历史帧观测到。
        self.frame_voxels = deque()
        self.voxel_counts = {}
        self.lock = threading.Lock()

    def update(self, points_world, robot_x, robot_y, robot_psi):
        """
        用一帧世界坐标点更新地图。即使点云为空也必须调用，以便旧帧老化。

        Args:
            points_world: (N, 2) 世界坐标系点云
            robot_x, robot_y, robot_psi: 此帧点云对应的船体位姿
        """
        points_world = np.asarray(points_world, dtype=float)
        if points_world.size == 0:
            points_world = np.empty((0, 2), dtype=float)
        else:
            points_world = points_world.reshape(-1, 2)

        frame_keys = set()
        if len(points_world) > 0:
            # 只保留当前船附近的前向局部区域，但体素键始终使用世界坐标。
            dx = points_world[:, 0] - robot_x
            dy = points_world[:, 1] - robot_y
            cos_psi = np.cos(-robot_psi)
            sin_psi = np.sin(-robot_psi)
            body_x = dx * cos_psi - dy * sin_psi
            body_y = dx * sin_psi + dy * cos_psi
            mask = (
                (body_x > 0.3) & (body_x < self.width / 2.0) &
                (np.abs(body_y) < self.height / 2.0)
            )
            local_world = points_world[mask]
            if len(local_world) > 0:
                voxel_indices = np.floor(
                    local_world / self.resolution
                ).astype(np.int64)
                frame_keys = {tuple(index) for index in voxel_indices}

        with self.lock:
            if len(self.frame_voxels) >= self.history_frames:
                old_keys = self.frame_voxels.popleft()
                for key in old_keys:
                    remaining = self.voxel_counts.get(key, 0) - 1
                    if remaining <= 0:
                        self.voxel_counts.pop(key, None)
                    else:
                        self.voxel_counts[key] = remaining

            self.frame_voxels.append(frame_keys)
            for key in frame_keys:
                self.voxel_counts[key] = self.voxel_counts.get(key, 0) + 1

    def get_obstacles_in_world(self, robot_x, robot_y, robot_psi):
        """
        提取占用栅格中超过阈值的格子，转回世界坐标
        Returns:
            (N, 2) 世界坐标系下的障碍物点云
        """
        with self.lock:
            occupied_keys = [
                key for key, count in self.voxel_counts.items()
                if count >= self.obstacle_threshold
            ]
            if not occupied_keys:
                return np.array([])
            indices = np.asarray(occupied_keys, dtype=float)

        points_world = (indices + 0.5) * self.resolution
        # 输出仍限制在船附近，避免把已经远离的历史点交给规划器。
        mask = (
            (np.abs(points_world[:, 0] - robot_x) < self.width / 2.0) &
            (np.abs(points_world[:, 1] - robot_y) < self.height / 2.0)
        )
        return points_world[mask]
