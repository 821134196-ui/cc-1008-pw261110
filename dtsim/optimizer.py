"""Momentum SGD with a step-count-dependent learning-rate schedule.

lr_t = lr0 / (1 + decay * t) makes the trajectory sensitive to the *number*
of optimizer steps: an accidentally doubled step is not idempotent, so the
single-process reference check catches it.
"""


class MomentumSGD:
    def __init__(self, dim, lr0=0.2, momentum=0.9, decay=0.05):
        self.lr0 = float(lr0)
        self.momentum = float(momentum)
        self.decay = float(decay)
        self.vw = [0.0] * dim
        self.vb = 0.0
        self.steps = 0  # number of optimizer steps actually applied

    def step(self, model, gw, gb):
        """Apply exactly one optimizer step to `model` in place."""
        self.steps += 1
        lr = self.lr0 / (1.0 + self.decay * (self.steps - 1))
        for j in range(len(model.w)):
            self.vw[j] = self.momentum * self.vw[j] + gw[j]
            model.w[j] -= lr * self.vw[j]
        self.vb = self.momentum * self.vb + gb
        model.b -= lr * self.vb
