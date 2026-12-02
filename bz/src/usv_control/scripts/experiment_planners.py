#!/usr/bin/env python3
"""Planning primitives shared by the physical USV experiments."""

import math
import time
import numpy as np


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ObstacleField:
    """Circle obstacles and lidar points with a common clearance query."""

    def __init__(self, circles=None, points=None, point_inflation=0.8):
        self.circles = np.asarray(circles if circles is not None else [], dtype=float)
        self.points = np.asarray(points if points is not None else [], dtype=float)
        self.point_inflation = float(point_inflation)
        self.circles = self.circles.reshape((-1, 3)) if self.circles.size else np.empty((0, 3))
        self.points = self.points.reshape((-1, 2)) if self.points.size else np.empty((0, 2))

    def clearance(self, positions):
        positions = np.asarray(positions, dtype=float).reshape((-1, 2))
        result = np.full(len(positions), np.inf)
        if len(self.circles):
            delta = positions[:, None, :] - self.circles[None, :, :2]
            result = np.minimum(
                result,
                np.min(np.linalg.norm(delta, axis=2) - self.circles[None, :, 2], axis=1),
            )
        if len(self.points):
            delta = positions[:, None, :] - self.points[None, :, :]
            result = np.minimum(
                result,
                np.min(np.linalg.norm(delta, axis=2) - self.point_inflation, axis=1),
            )
        return result

    def point_safe(self, point):
        return bool(self.clearance(np.asarray(point).reshape(1, 2))[0] > 0.0)

    def segment_safe(self, start, end, sample_step=0.15):
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        length = float(np.linalg.norm(end - start))
        count = max(2, int(math.ceil(length / sample_step)) + 1)
        return bool(np.all(self.clearance(np.linspace(start, end, count)) > 0.0))

    def minimum_clearance(self, positions):
        values = self.clearance(positions)
        return float(np.min(values)) if len(values) else np.inf


class _RRTNode:
    def __init__(self, point, parent=-1, cost=0.0):
        self.point = np.asarray(point, dtype=float)
        self.parent = int(parent)
        self.cost = float(cost)


class RRTStarPlanner:
    """RRT* global planner shared by every physical experiment method."""

    def __init__(self, step_size=0.8, goal_bias=0.20, max_iterations=1200,
                 goal_tolerance=0.9, sample_margin=5.0, neighbor_radius=2.5,
                 planning_time_budget=0.45, seed=42):
        self.step_size = float(step_size)
        self.goal_bias = float(goal_bias)
        self.max_iterations = int(max_iterations)
        self.goal_tolerance = float(goal_tolerance)
        self.sample_margin = float(sample_margin)
        self.neighbor_radius = float(neighbor_radius)
        self.planning_time_budget = float(planning_time_budget)
        self.rng = np.random.RandomState(int(seed))

    def plan(self, start, goal, field):
        started = time.monotonic()
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        if field.segment_safe(start, goal):
            return np.vstack((start, goal)), time.monotonic() - started, 0
        low = np.minimum(start, goal) - self.sample_margin
        high = np.maximum(start, goal) + self.sample_margin
        nodes = [_RRTNode(start)]
        best_goal_parent = None
        best_goal_cost = np.inf
        iteration = 0
        for iteration in range(1, self.max_iterations + 1):
            if (self.planning_time_budget > 0.0 and
                    time.monotonic() - started >= self.planning_time_budget):
                break
            sample = goal if self.rng.rand() < self.goal_bias else self.rng.uniform(low, high)
            node_array = np.asarray([node.point for node in nodes])
            nearest = int(np.argmin(np.sum((node_array - sample) ** 2, axis=1)))
            direction = sample - nodes[nearest].point
            distance = float(np.linalg.norm(direction))
            if distance < 1e-8:
                continue
            new_point = nodes[nearest].point + direction / distance * min(
                distance, self.step_size
            )
            if not field.point_safe(new_point) or not field.segment_safe(
                    nodes[nearest].point, new_point):
                continue

            distances = np.linalg.norm(node_array - new_point, axis=1)
            near = np.flatnonzero(distances <= self.neighbor_radius).tolist()
            parent = nearest
            cost = nodes[nearest].cost + float(
                np.linalg.norm(new_point - nodes[nearest].point)
            )
            for index in near:
                candidate = nodes[index].cost + float(
                    np.linalg.norm(new_point - nodes[index].point)
                )
                if (candidate < cost and
                        field.segment_safe(nodes[index].point, new_point)):
                    parent, cost = index, candidate

            nodes.append(_RRTNode(new_point, parent, cost))
            new_index = len(nodes) - 1

            for index in near:
                candidate = cost + float(
                    np.linalg.norm(nodes[index].point - new_point)
                )
                if (candidate + 1e-9 < nodes[index].cost and
                        field.segment_safe(new_point, nodes[index].point)):
                    delta = candidate - nodes[index].cost
                    nodes[index].parent = new_index
                    nodes[index].cost = candidate
                    frontier = [index]
                    while frontier:
                        ancestor = frontier.pop()
                        for child, node in enumerate(nodes):
                            if node.parent == ancestor:
                                node.cost += delta
                                frontier.append(child)

            distance_to_goal = float(np.linalg.norm(new_point - goal))
            goal_cost = cost + distance_to_goal
            if (distance_to_goal <= self.goal_tolerance and
                    goal_cost < best_goal_cost and
                    field.segment_safe(new_point, goal)):
                best_goal_parent = new_index
                best_goal_cost = goal_cost

        if best_goal_parent is None:
            candidates = [
                index for index, node in enumerate(nodes)
                if field.segment_safe(node.point, goal)
            ]
            if not candidates:
                return None, time.monotonic() - started, iteration
            best_goal_parent = min(
                candidates,
                key=lambda index: nodes[index].cost +
                np.linalg.norm(nodes[index].point - goal),
            )
            best_goal_cost = nodes[best_goal_parent].cost + float(
                np.linalg.norm(nodes[best_goal_parent].point - goal)
            )

        nodes.append(_RRTNode(goal, best_goal_parent, best_goal_cost))
        path = []
        index = len(nodes) - 1
        while index >= 0:
            path.append(nodes[index].point)
            index = nodes[index].parent
        path.reverse()
        return self._shortcut(np.asarray(path), field), time.monotonic() - started, iteration

    @staticmethod
    def _shortcut(path, field):
        if len(path) <= 2:
            return path
        result = [path[0]]
        index = 0
        while index < len(path) - 1:
            candidate = len(path) - 1
            while candidate > index + 1:
                if field.segment_safe(path[index], path[candidate]):
                    break
                candidate -= 1
            result.append(path[candidate])
            index = candidate
        return np.asarray(result)


# Compatibility for older imports. The implementation is now RRT*.
RRTPlanner = RRTStarPlanner


def geometric_rollout(state, speed, turn_rate, steps, dt):
    state = np.asarray(state, dtype=float).copy()
    trajectory = []
    for _ in range(steps):
        state[2] = wrap_angle(state[2] + turn_rate * dt)
        state[0] += speed * math.cos(state[2]) * dt
        state[1] += speed * math.sin(state[2]) * dt
        state[3:] = [speed, 0.0, turn_rate]
        trajectory.append(state.copy())
    return np.asarray(trajectory)


def path_command(state, path, cruise_speed, max_turn_rate, lookahead=1.5):
    position = np.asarray(state[:2], dtype=float)
    path = np.asarray(path, dtype=float)
    nearest = int(np.argmin(np.linalg.norm(path - position, axis=1)))
    target = path[-1]
    for point in path[nearest:]:
        if np.linalg.norm(point - position) >= lookahead:
            target = point
            break
    desired = math.atan2(target[1] - position[1], target[0] - position[0])
    error = wrap_angle(desired - state[2])
    turn_rate = float(np.clip(0.8 * error, -max_turn_rate, max_turn_rate))
    speed = float(cruise_speed * max(0.35, 1.0 - abs(error) / math.pi))
    return speed, turn_rate


def select_predicted_command(nominal_speed, nominal_turn, field, rollout,
                             max_turn_rate, uncertainty_margin=None,
                             speed_candidates=None, reference_path=None,
                             goal=None, recovery_mode=False,
                             candidate_filter=None):
    """Evaluate nearby controls using the selected physics/PARL rollout.

    ``recovery_mode`` keeps collision and uncertainty rejection active, but
    relaxes the strict one-metre path-tracking gate.  It is used only after
    the normal selector has no feasible result.  A forward-only twin-thruster
    boat then keeps a safe turning arc instead of being asked to stop and
    rotate in place.
    """
    turns = np.unique(np.clip([
        nominal_turn, nominal_turn - 0.10, nominal_turn + 0.10,
        -max_turn_rate, -0.20, -0.10, 0.0, 0.10, 0.20, max_turn_rate,
    ], -max_turn_rate, max_turn_rate))
    if speed_candidates is None:
        speed_candidates = [0.30, 0.45, 0.60, 0.80]
    speeds = np.unique(np.clip(
        list(speed_candidates) + [nominal_speed], 0.0, 0.80
    ))
    best = None
    for speed in speeds:
        for turn in turns:
            # A forward-only twin-thruster boat cannot rotate in place.
            if speed <= 1e-3 and abs(turn) > 1e-3:
                continue
            if candidate_filter is not None and not candidate_filter(
                    float(speed), float(turn)):
                continue
            trajectory = rollout(float(speed), float(turn))
            if trajectory is None or len(trajectory) == 0:
                continue
            clearances = field.clearance(trajectory[:, :2])
            candidate_context = None
            if uncertainty_margin is not None:
                margin_value = (
                    uncertainty_margin(float(speed), float(turn), trajectory)
                    if callable(uncertainty_margin) else uncertainty_margin
                )
                # A callable may return (margin, context).  The context lets
                # the caller retain which predictor actually produced the
                # selected trajectory (PARL or a physics fallback).
                if isinstance(margin_value, tuple):
                    margin_value, candidate_context = margin_value
                margins = np.asarray(margin_value, dtype=float).reshape(-1)
                if len(margins) == 1:
                    margins = np.full(len(clearances), margins[0])
                elif len(margins) != len(clearances):
                    margins = np.interp(
                        np.linspace(0.0, 1.0, len(clearances)),
                        np.linspace(0.0, 1.0, len(margins)), margins,
                    )
                robust_clearances = clearances - margins
            else:
                robust_clearances = clearances
            clearance = float(np.min(robust_clearances))
            raw_clearance = float(np.min(clearances))
            tracking_penalty = 0.0
            terminal_heading_error = 0.0
            path_progress = 0.0
            if reference_path is not None and len(reference_path):
                path = np.asarray(reference_path, dtype=float).reshape((-1, 2))
                if len(path) >= 2:
                    segments = path[1:] - path[:-1]
                    segment_lengths = np.linalg.norm(segments, axis=1)
                    valid = segment_lengths > 1e-8
                    if not np.any(valid):
                        continue
                    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))

                    def project(point):
                        delta = point - path[:-1]
                        ratios = np.divide(
                            np.sum(delta * segments, axis=1),
                            segment_lengths ** 2,
                            out=np.zeros_like(segment_lengths),
                            where=valid,
                        )
                        ratios = np.clip(ratios, 0.0, 1.0)
                        projections = path[:-1] + ratios[:, None] * segments
                        distances = np.linalg.norm(projections - point, axis=1)
                        index = int(np.argmin(distances))
                        along = cumulative[index] + ratios[index] * segment_lengths[index]
                        heading = math.atan2(segments[index, 1], segments[index, 0])
                        return float(along), float(distances[index]), float(heading)

                    projected = [project(point) for point in trajectory[:, :2]]
                    path_progress = projected[-1][0] - projected[0][0]
                    tracking_penalty = float(np.mean([item[1] for item in projected]))
                    terminal_heading_error = abs(wrap_angle(
                        projected[-1][2] - trajectory[-1, 2]
                    ))
                    initial_heading_error = wrap_angle(
                        projected[0][2] - trajectory[0, 2]
                    )
                    if abs(initial_heading_error) > 0.35:
                        if abs(turn) < 0.05 or turn * initial_heading_error <= 0.0:
                            continue
                    if (not recovery_mode and
                            (path_progress < -0.05 or tracking_penalty > 1.0)):
                        continue
            goal_progress = 0.0
            if goal is not None:
                goal = np.asarray(goal, dtype=float)
                goal_progress = float(
                    np.linalg.norm(trajectory[0, :2] - goal) -
                    np.linalg.norm(trajectory[-1, :2] - goal)
                )
            score = (
                0.5 * min(clearance, 1.5) +
                2.0 * path_progress + 0.5 * goal_progress + 0.2 * speed -
                1.5 * tracking_penalty - 1.2 * terminal_heading_error -
                0.4 * abs(float(turn - nominal_turn))
            )
            if recovery_mode:
                # During recovery, favour making progress back toward the
                # path/goal while retaining forward motion.  Collision and
                # robust-clearance checks above are deliberately unchanged.
                score += 1.0 * goal_progress - 0.5 * tracking_penalty
            if clearance > 0.0 and (best is None or score > best[0]):
                best = (
                    score, float(speed), float(turn), trajectory,
                    clearance, raw_clearance, candidate_context,
                )
    return best
