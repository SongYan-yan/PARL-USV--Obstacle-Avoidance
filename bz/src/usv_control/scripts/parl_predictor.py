#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import numpy as np
import pickle
import os
import sys
import rospy

# ====== 添加当前目录到 Python 路径 ======
sys.path.append(os.path.dirname(__file__))

# ====== 从同目录下的三个文件中导入 ======
from physics_model import PhysicsModel
from train_residual_model import ConcatResidualPredictor
from motion_predictor import BaselineHybridNormalizer

import __main__
__main__.BaselineHybridNormalizer = BaselineHybridNormalizer

class PARLShortPredictor:
    def __init__(self, model_path, norm_path, pred_steps=20, seq_len=10, dt=0.1):
        self.pred_steps = pred_steps
        self.seq_len = seq_len
        self.dt = dt
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载归一化器
        rospy.loginfo(f"加载归一化器: {norm_path}")
        with open(norm_path, 'rb') as f:
            self.normalizer = pickle.load(f)
        
        # 加载模型
        rospy.loginfo(f"加载PARL模型: {model_path}")
        self.model = self._load_model(model_path)
        self.model.eval()
        self.model.to(self.device)
        
        self.history = None
        self.history_initialized = False
        
        # 物理模型
        self.physics = PhysicsModel(
            mass=[9.82, 17.39],
            inertia=2.93,
            # 必须与训练残差标签所使用的物理先验保持一致。
            linear_damping=[4.61, 7.39, 2.53],
            quadratic_damping=[11.00, 33.63, 5.68]
        )
        
        rospy.loginfo(f"PARL预测器初始化完成, 预测步数={pred_steps}")
    
    def _load_model(self, model_path):
        model = ConcatResidualPredictor(
            sequence_input_size=6,
            control_input_size=3,
            hidden_size=128,
            output_size=3,
            prediction_steps=60,
            num_layers=2,
            dropout=0.3
        )
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        return model
    
    def reset_history(self):
        self.history = None
        self.history_initialized = False

    def initialize_history(self, state, T_left, T_right):
        """Start history with one real sample; never synthesize past samples."""
        self.history = None
        self.history_initialized = False
        self.update_history(state, T_left, T_right)
    
    def update_history(self, state, T_left, T_right):
        u, v, r = state[3], state[4], state[5]
        N = (T_right - T_left) * 0.19
        feature = np.array([T_left, T_right, N, u, v, r])
        
        if self.history is None:
            self.history = feature.reshape(1, -1)
        else:
            self.history = np.vstack([self.history, feature])[-self.seq_len:]
        self.history_initialized = len(self.history) >= self.seq_len

    @property
    def history_count(self):
        return 0 if self.history is None else len(self.history)

    def thrust_domain_valid(self, T_left_seq, T_right_seq):
        left = np.asarray(T_left_seq, dtype=float)
        right = np.asarray(T_right_seq, dtype=float)
        return bool(
            np.all(np.isfinite(left)) and np.all(np.isfinite(right)) and
            np.all((left >= 2.0) & (left <= 12.0)) and
            np.all((right >= 2.0) & (right <= 12.0))
        )
    
    def predict(self, current_state, T_left_seq, T_right_seq):
        if not self.history_initialized:
            raise RuntimeError(
                "PARL requires %d real history samples; received %d" %
                (self.seq_len, self.history_count)
            )
        if not self.thrust_domain_valid(T_left_seq, T_right_seq):
            raise ValueError("candidate thrust is outside the PARL 2-12 N domain")
        if not self.thrust_domain_valid(self.history[:, 0], self.history[:, 1]):
            raise ValueError("history thrust is outside the PARL 2-12 N domain")
        
        hist_norm = self.normalizer.normalize_historical_features(self.history)
        
        control_seq = np.zeros((self.pred_steps, 3))
        for i in range(self.pred_steps):
            N = (T_right_seq[i] - T_left_seq[i]) * 0.19
            control_seq[i] = [T_left_seq[i], T_right_seq[i], N]
        ctrl_norm = self.normalizer.normalize_control_input(control_seq)
        
        hist_t = torch.FloatTensor(hist_norm).unsqueeze(0).to(self.device)
        ctrl_t = torch.FloatTensor(ctrl_norm).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            res_norm = self.model(hist_t, ctrl_t)
            res = res_norm.squeeze(0).cpu().numpy()
            res = self.normalizer.denormalize_residuals_to_original(res)
        if not np.all(np.isfinite(res)):
            raise ValueError("PARL produced non-finite residuals")
        
        residuals = res[:self.pred_steps]
        return self._physics_rollout(current_state, T_left_seq, T_right_seq, residuals)
    
    def _physics_rollout(self, current_state, T_left_seq, T_right_seq, residuals):
        """按论文流程融合：纯物理轨迹滚动后逐时刻叠加残差。

        AI修正不反馈到下一物理步，避免把逐时刻速度残差递归累积。
        """
        physics_states = []
        physics_state = current_state.copy()

        # 第一阶段：独立滚动完整的纯物理先验轨迹。
        for i in range(self.pred_steps):
            eta = physics_state[:3]
            nu = physics_state[3:6]
            tau = self.physics.propulsion_forces(T_left_seq[i], T_right_seq[i])
            eta_pred, nu_pred = self.physics.update(eta, nu, tau, self.dt)
            physics_state = np.concatenate([eta_pred, nu_pred])
            physics_states.append(physics_state.copy())

        # 第二阶段：对每个物理预测时刻加入对应残差并积分位姿。
        trajectory = []
        corrected_eta = current_state[:3].copy()
        for i, physics_state in enumerate(physics_states):
            physics_nu = physics_state[3:6]
            nu_corrected = physics_nu + residuals[i]

            psi = corrected_eta[2]
            R = np.array([
                [np.cos(psi), -np.sin(psi), 0],
                [np.sin(psi), np.cos(psi), 0],
                [0, 0, 1]
            ])
            eta_dot = R @ nu_corrected
            corrected_eta = corrected_eta + eta_dot * self.dt
            corrected_eta[2] = (
                corrected_eta[2] + np.pi
            ) % (2 * np.pi) - np.pi

            trajectory.append(np.concatenate([
                corrected_eta.copy(), nu_corrected
            ]))

        return np.array(trajectory)
