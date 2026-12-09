from __future__ import annotations

import math


class LagrangeMultiplier:
    def __init__(self, cost_limit: float, lr: float = 0.02, init: float = 0.0, max_value: float = 20.0,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
        self.cost_limit = cost_limit
        self.lr = lr
        self.max_value = max_value
        self.betas = betas
        self.eps = eps
        self.value = init
        self.m = 0.0
        self.v = 0.0
        self.t = 0

    def update(self, episode_cost: float) -> float:
        grad = -(episode_cost - self.cost_limit)
        b1, b2 = self.betas
        self.t += 1
        self.m = b1 * self.m + (1.0 - b1) * grad
        self.v = b2 * self.v + (1.0 - b2) * grad * grad
        m_hat = self.m / (1.0 - b1 ** self.t)
        v_hat = self.v / (1.0 - b2 ** self.t)
        self.value = min(self.max_value, max(0.0, self.value - self.lr * m_hat / (math.sqrt(v_hat) + self.eps)))
        return self.value

    def state_dict(self) -> dict:
        return {"value": self.value, "m": self.m, "v": self.v, "t": self.t}

    def load_state_dict(self, state: dict) -> None:
        self.value, self.m, self.v, self.t = state["value"], state["m"], state["v"], state["t"]
