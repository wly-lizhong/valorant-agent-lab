"""Expert-count weighted updates; replay context never contributes a count."""
import math
import torch


class ExpertGradientAccumulator:
    def __init__(self, minimum_frames):
        if type(minimum_frames) is not int or not 1 <= minimum_frames <= 2048:
            raise ValueError('Expert accumulation threshold must be in 1..2048')
        self.minimum_frames = minimum_frames
        self.frames = self.chunks = 0
        self.loss_sum = 0.

    @property
    def ready(self):
        return self.frames >= self.minimum_frames

    def backward(self, mean_loss, expert_frames):
        if type(expert_frames) is not int or expert_frames <= 0:
            raise ValueError('Only positive actual expert counts may accumulate')
        value = float(mean_loss.detach())
        if not math.isfinite(value):
            raise ValueError('Nonfinite accumulated expert loss')
        (mean_loss * expert_frames).backward()
        self.frames += expert_frames
        self.chunks += 1
        self.loss_sum += value * expert_frames

    def normalize(self, parameters):
        if not self.frames:
            raise ValueError('Cannot normalize an empty update')
        with torch.no_grad():
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.div_(self.frames)
        return self.loss_sum / self.frames, self.frames, self.chunks

    def clear(self):
        self.frames = self.chunks = 0
        self.loss_sum = 0.
