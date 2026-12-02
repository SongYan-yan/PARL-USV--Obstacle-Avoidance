#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

class PWMMapper:
    def __init__(self, model_path='pwm_mapping.pkl'):
        # 不再加载pkl，直接使用拟合参数
        # ====== 拟合参数 (从你的数据) ======
        self.a1, self.b1, self.c1 = -117.6062, 447.0659, 1334.1925
        self.a2, self.b2, self.c2 = 136.2179, -78.2714, 1574.6345
        self.k = -256.1167
        
        # ====== PWM 范围 (统一截断到1575~1700) ======
        self.PWM_MIN = 1575
        self.PWM_MAX = 1700
        
        # 速度限制
        # The physical experiment permits up to 1.0 m/s during a detour.
        # The fitted output is still clipped to the calibrated PWM range.
        self.V_MAX_STRAIGHT = 1.00
        self.V_MAX_TURN = 1.00
    
    def _fit_straight(self, v):
        pwm1 = self.a1*v*v + self.b1*v + self.c1
        pwm2 = self.a2*v*v + self.b2*v + self.c2
        return pwm1, pwm2
    
    def _fit_turn(self, r):
        return self.k * r
    
    def speed_to_pwm_unclipped(self, v, w):
        """Return the calibrated PWM estimate before training-domain clipping."""
        if abs(w) > 0.05:
            v = min(v, self.V_MAX_TURN)
        else:
            v = min(v, self.V_MAX_STRAIGHT)
        v = max(v, 0.0)

        pwm1, pwm2 = self._fit_straight(v)
        pwm_diff = self._fit_turn(w)
        return pwm1 - pwm_diff, pwm2 + pwm_diff

    def speed_to_pwm(self, v, w):
        """
        速度指令 → PWM
        
        返回: pwm1, pwm2 (范围 1575~1700)
        """
        pwm1, pwm2 = self.speed_to_pwm_unclipped(v, w)
        
        # ====== 5. 统一截断到 1575~1700 ======
        pwm1 = np.clip(pwm1, self.PWM_MIN, self.PWM_MAX)
        pwm2 = np.clip(pwm2, self.PWM_MIN, self.PWM_MAX)
        
        return int(pwm1), int(pwm2)
