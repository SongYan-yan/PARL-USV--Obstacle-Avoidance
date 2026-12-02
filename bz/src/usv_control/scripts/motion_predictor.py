import numpy as np
import pickle
import os

class BaselineHybridNormalizer:
    def __init__(self, train_residual_mean=None, train_residual_std=None):
        self.T_min = 2.0
        self.T_max = 12.0
        self.T_range = self.T_max - self.T_min
        self.N_max = (self.T_max - self.T_min) * 0.19
        self.u_max = 1.3
        self.v_max = 0.45
        self.r_max = 0.45

        if train_residual_mean is not None and train_residual_std is not None:
            self.res_u_mean = train_residual_mean[0]
            self.res_v_mean = train_residual_mean[1]
            self.res_r_mean = train_residual_mean[2]
            self.res_u_std = max(train_residual_std[0], 1e-8)
            self.res_v_std = max(train_residual_std[1], 1e-8)
            self.res_r_std = max(train_residual_std[2], 1e-8)
        else:
            self.res_u_mean = 0.0
            self.res_v_mean = 0.0
            self.res_r_mean = 0.0
            self.res_u_std = 1.0
            self.res_v_std = 1.0
            self.res_r_std = 1.0

    def normalize_historical_features(self, historical_features):
        normalized = historical_features.copy()
        normalized[:, 0] = (historical_features[:, 0] - self.T_min) / self.T_range
        normalized[:, 1] = (historical_features[:, 1] - self.T_min) / self.T_range
        normalized[:, 2] = historical_features[:, 2] / self.N_max
        normalized[:, 3] = historical_features[:, 3] / self.u_max
        normalized[:, 4] = historical_features[:, 4] / self.v_max
        normalized[:, 5] = historical_features[:, 5] / self.r_max
        return np.clip(normalized, -1, 1)

    def normalize_control_input(self, control_input):
        normalized = control_input.copy()
        normalized[:, 0] = (control_input[:, 0] - self.T_min) / self.T_range
        normalized[:, 1] = (control_input[:, 1] - self.T_min) / self.T_range
        normalized[:, 2] = control_input[:, 2] / self.N_max
        normalized[:, :2] = np.clip(normalized[:, :2], 0.0, 1.0)
        normalized[:, 2] = np.clip(normalized[:, 2], -1.0, 1.0)
        return normalized

    def denormalize_residuals_to_original(self, normalized_residuals):
        denormalized = normalized_residuals.copy()
        denormalized[:, 0] = normalized_residuals[:, 0] * self.res_u_std + self.res_u_mean
        denormalized[:, 1] = normalized_residuals[:, 1] * self.res_v_std + self.res_v_mean
        denormalized[:, 2] = normalized_residuals[:, 2] * self.res_r_std + self.res_r_mean
        return denormalized
