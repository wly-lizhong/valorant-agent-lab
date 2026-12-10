"""Explicit single-owner CUDA capture of the existing frozen RGB encoder.

No JIT, fusion, arithmetic/precision change, history cache, or recurrent state.
Prepare before the game clock. Every call copies the actual current image and
returns an owned output. This stays opt-in until exact and gameplay gates pass.
"""
from contextlib import contextmanager
import threading
import time
import torch
from .policy import resize_rgb


class FrozenEncoderCudaGraph:
    @torch.inference_mode()
    def __init__(self, policy, example):
        if (example.device.type != 'cuda' or example.dtype != torch.uint8
                or example.ndim != 4 or example.shape[0:2] != (1, 3)):
            raise ValueError('One actual CUDA uint8 RGB image required')
        if policy.training or policy.vision.training or policy.visual_trainable:
            raise ValueError('Only the frozen evaluation encoder may be captured')
        if policy.input_channels not in ('RGB', 'BGR'):
            raise ValueError('Known original RGB preprocessing contract required')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Nested capture is forbidden')
        self.policy = policy
        self.original = policy.encode
        self._input_channels = policy.input_channels
        self._thread = threading.get_ident()
        self._device = example.device
        self._owner_stream = torch.cuda.current_stream(self._device).cuda_stream
        self._tensors = tuple(policy.vision.parameters()) + tuple(policy.vision.buffers())
        if any(t.device != self._device for t in self._tensors):
            raise ValueError('Encoder weights and image must share the same GPU')
        self._versions = self._weight_identity()
        self._shape = tuple(example.shape)
        self._stride = tuple(example.stride())
        # The original BGR advanced index materializes a CPU index tensor and
        # cannot be captured. Run the unchanged resize/index before the graph;
        # capture only vision kernels, never substitute a different transform.
        prepared = self._prepare_pixels(example)
        self.input = torch.empty_strided(prepared.shape, prepared.stride(),
                                        dtype=prepared.dtype, device=prepared.device)
        self.input.copy_(prepared)
        self._installed = False
        began = time.perf_counter()
        memory_before = torch.cuda.memory_allocated(self._device)
        self._capture_stream = torch.cuda.Stream(device=self._device)
        self._capture_stream.wait_stream(torch.cuda.current_stream(self._device))
        with torch.cuda.stream(self._capture_stream):
            for _ in range(3):
                self.policy.vision(self.input)
        torch.cuda.current_stream(self._device).wait_stream(self._capture_stream)
        torch.cuda.synchronize(self._device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self._capture_stream):
            self.output = self.policy.vision(self.input)
        torch.cuda.current_stream(self._device).wait_stream(self._capture_stream)
        torch.cuda.synchronize(self._device)
        self.preparation_seconds = time.perf_counter() - began
        self.allocated_bytes = torch.cuda.memory_allocated(self._device) - memory_before
        self._check_owner()

    def _weight_identity(self):
        return tuple((t.data_ptr(), t._version, t.dtype, tuple(t.shape), tuple(t.stride()))
                     for t in self._tensors)

    def _prepare_pixels(self, frames):
        pixels = resize_rgb(frames)
        if self._input_channels == 'BGR':
            pixels = pixels[:, [2, 1, 0]]
        return pixels

    def _check_owner(self):
        if (threading.get_ident() != self._thread
                or torch.cuda.current_stream(self._device).cuda_stream != self._owner_stream):
            raise RuntimeError('Encoder graph has one inference thread and stream owner')
        if self.policy.training or self.policy.vision.training or self.policy.visual_trainable:
            raise RuntimeError('Training cannot use this captured inference graph')
        if self.policy.input_channels != self._input_channels:
            raise RuntimeError('Original preprocessing contract changed after capture')
        current = tuple(self.policy.vision.parameters()) + tuple(self.policy.vision.buffers())
        if (len(current) != len(self._tensors) or any(a is not b for a,b in zip(current,self._tensors))
                or self._weight_identity() != self._versions):
            raise RuntimeError('Frozen encoder weights changed after capture')

    @torch.inference_mode()
    def encode(self, frames):
        self._check_owner()
        if (frames.dtype != torch.uint8 or frames.device != self._device
                or tuple(frames.shape) != self._shape or tuple(frames.stride()) != self._stride):
            raise ValueError('Captured RGB shape, stride, dtype and device are fixed')
        self.input.copy_(self._prepare_pixels(frames))
        self.graph.replay()
        # The following inference may overwrite the private graph output. A
        # current-frame detector must own its result, even across another call.
        return self.output.clone()

    @contextmanager
    def installed(self):
        self._check_owner()
        if self._installed or self.policy.encode != self.original:
            raise RuntimeError('Encoder method already belongs to another owner')
        had_instance = 'encode' in vars(self.policy)
        old = vars(self.policy).get('encode')
        bound = self.encode
        self.policy.encode = bound
        self._installed = True
        try:
            yield self
        finally:
            if self.policy.encode != bound:
                raise RuntimeError('Encoder method ownership changed during inference')
            if had_instance:
                self.policy.encode = old
            else:
                delattr(self.policy, 'encode')
            self._installed = False

    def metadata(self):
        return dict(schema='frozen-encoder-cuda-graph-v1',
            shape=self._shape, stride=self._stride,
            preparation_seconds=self.preparation_seconds,
            allocated_bytes=self.allocated_bytes, precision='unchanged',
            captured='original vision kernels; resize/BGR index unchanged outside capture; no JIT or fusion',
            recurrent_state_captured=False, each_output_owned=True,
            train_eligible=False)
