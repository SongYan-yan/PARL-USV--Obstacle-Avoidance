import numpy as np

class PhysicsModel:
    def __init__(self, mass, inertia, linear_damping, quadratic_damping=None):
        self.M = np.diag([mass[0], mass[1], inertia])
        self.D_linear = np.diag(linear_damping)
        if quadratic_damping is None:
            self.quadratic_damping = np.array([11.00, 33.63, 5.68])
        else:
            self.quadratic_damping = np.array(quadratic_damping)
        self.thruster_distance = 0.19
        self.thruster_angle = np.deg2rad(0)

    def compute_quadratic_damping_matrix(self, nu):
        u, v, r = nu
        return np.diag([
            self.quadratic_damping[0] * abs(u),
            self.quadratic_damping[1] * abs(v),
            self.quadratic_damping[2] * abs(r)
        ])

    def compute_total_damping_matrix(self, nu):
        return self.D_linear + self.compute_quadratic_damping_matrix(nu)

    def propulsion_forces(self, T_left, T_right):
        Fx = (T_left + T_right) * np.cos(self.thruster_angle)
        Fy = 0
        N = (T_right - T_left) * self.thruster_distance * np.cos(self.thruster_angle)
        return np.array([Fx, Fy, N])

    def coriolis_matrix(self, nu):
        u, v, r = nu
        m11, m22, m33 = np.diag(self.M)
        return np.array([
            [0, 0, -m11 * v],
            [0, 0, m11 * u],
            [m11 * v, -m11 * u, 0]
        ], dtype=float)

    def update(self, eta, nu, tau, dt):
        C = self.coriolis_matrix(nu)
        D = self.compute_total_damping_matrix(nu)
        nu_dot = np.linalg.inv(self.M) @ (tau - C @ nu - D @ nu)
        nu_new = nu + nu_dot * dt
        psi = eta[2]
        R = np.array([
            [np.cos(psi), -np.sin(psi), 0],
            [np.sin(psi), np.cos(psi), 0],
            [0, 0, 1]
        ])
        eta_dot = R @ nu_new
        eta_new = eta + eta_dot * dt
        eta_new[2] = (eta_new[2] + np.pi) % (2 * np.pi) - np.pi
        return eta_new, nu_new

    def compute_acceleration(self, nu, T_left, T_right):
        tau = self.propulsion_forces(T_left, T_right)
        C = self.coriolis_matrix(nu)
        D = self.compute_total_damping_matrix(nu)
        return np.linalg.inv(self.M) @ (tau - C @ nu - D @ nu)

    def simulate_trajectory(self, initial_eta, initial_nu, T_left_seq, T_right_seq, dt=0.1):
        n_steps = len(T_left_seq)
        eta_trajectory = np.zeros((n_steps, 3))
        nu_trajectory = np.zeros((n_steps, 3))
        eta_trajectory[0] = initial_eta
        nu_trajectory[0] = initial_nu
        for i in range(n_steps - 1):
            eta = eta_trajectory[i]
            nu = nu_trajectory[i]
            tau = self.propulsion_forces(T_left_seq[i], T_right_seq[i])
            eta_new, nu_new = self.update(eta, nu, tau, dt)
            eta_trajectory[i + 1] = eta_new
            nu_trajectory[i + 1] = nu_new
        return eta_trajectory, nu_trajectory
