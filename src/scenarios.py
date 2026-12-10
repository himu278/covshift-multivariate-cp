"""Synthetic designs for notebooks 03, 09 and 10 (S1 and S2 are those of notebook 03).

X in R^5. Training inputs X ~ N(0, 2^2 I). Shift [Gan & Liu 2025, Scenario Ic direction]:
test inputs X ~ N(c * (1, 1, -1, -1, 0), 2^2 I), so the true density ratio is log-linear and the
logistic ratio model is correctly specified. Variants added for notebook 10 are marked [implementation choice].
"""
import numpy as np

MU0 = np.array([1.0, 1.0, -1.0, -1.0, 0.0])
SD_X = 2.0


class Scenario:
    q = 2
    gaussian = True                     # Y = f(X) + T(X) W with W ~ N(0, I): delta bound available

    def draw_beta(self, rng):
        return rng.uniform(0, 1, size=(5, self.q))

    def draw_X(self, n, c, rng):
        return c * MU0 + SD_X * rng.normal(size=(n, 5))

    def oracle_ratio(self, c):
        m = c * MU0
        return lambda X: np.exp(X @ m / SD_X ** 2 - m @ m / (2 * SD_X ** 2))

    def W(self, n, rng):
        return rng.normal(size=(n, self.q))

    def draw_Y(self, X, beta, rng):
        return self.f(X, beta) + np.einsum('nij,nj->ni', self.T(X), self.W(len(X), rng))


class S1(Scenario):
    """Gan & Liu Scenario I: Y = X beta + eps, eps ~ N(0, I_2)."""

    def f(self, X, beta):
        return X @ beta

    def T(self, X):
        return np.broadcast_to(np.eye(2), (len(X), 2, 2)).copy()


class S2(Scenario):
    """Notebook 03, S2: Gan & Liu Scenario II mean; heteroskedastic, correlated noise."""

    def f(self, X, beta):
        mu1 = 1 / (1 + np.exp(-(X @ beta[:, 0])))
        b = beta[:, 1]
        mu2 = b[0] * X[:, 0] ** 2 + b[1] * X[:, 1] ** 2 + b[2] * X[:, 2] ** 2 + b[3] * X[:, 3] + b[4] * X[:, 4]
        return np.c_[mu1, mu2]

    def T(self, X):
        s1, s2 = 0.5 + 0.5 * np.abs(X[:, 0]), 0.5 + 0.5 * np.abs(X[:, 1])
        rho = 0.8 * np.tanh(X[:, 2] / 2)
        T = np.zeros((len(X), 2, 2))
        T[:, 0, 0], T[:, 1, 0], T[:, 1, 1] = s1, s2 * rho, s2 * np.sqrt(1 - rho ** 2)
        return T


class S2t(S2):
    """[implementation choice] S2 with heavy-tailed noise: W has independent Student-t(3) coordinates scaled to unit
    variance. The network's Gaussian likelihood is then misspecified (no delta bound)."""
    gaussian = False

    def W(self, n, rng):
        return rng.standard_t(3, size=(n, self.q)) / np.sqrt(3.0)


class S2quad(S2):
    """[implementation choice] S2 with a shift whose density ratio is NOT log-linear, so the logistic ratio model is
    misspecified: test inputs have X1 ~ N(c, (2 * (1 + c / 2))^2) (mean and scale shift in X1), the other
    coordinates as in training. The true ratio is log-quadratic in X1."""

    def draw_X(self, n, c, rng):
        X = SD_X * rng.normal(size=(n, 5))
        X[:, 0] = c + SD_X * (1 + c / 2) * rng.normal(size=n)
        return X

    def oracle_ratio(self, c):
        s1 = SD_X * (1 + c / 2)

        def r(X):
            x = X[:, 0]
            return (SD_X / s1) * np.exp(-(x - c) ** 2 / (2 * s1 ** 2) + x ** 2 / (2 * SD_X ** 2))
        return r


class S3(Scenario):
    """[implementation choice] three responses: S2 for the first two, mu3 = sin(beta_3^T X); the third noise
    coordinate has scale 0.5 + 0.5|X4| and correlation 0.5 tanh(X5 / 2) with the first."""
    q = 3

    def f(self, X, beta):
        return np.c_[S2().f(X, beta[:, :2]), np.sin(X @ beta[:, 2])]

    def T(self, X):
        T = np.zeros((len(X), 3, 3))
        T[:, :2, :2] = S2().T(X)
        s3 = 0.5 + 0.5 * np.abs(X[:, 3])
        r = 0.5 * np.tanh(X[:, 4] / 2)
        T[:, 2, 0], T[:, 2, 2] = s3 * r, s3 * np.sqrt(1 - r ** 2)
        return T


SCENARIOS = {'S1': S1(), 'S2': S2(), 'S2-t3': S2t(), 'S2-quad': S2quad(), 'S3': S3()}
