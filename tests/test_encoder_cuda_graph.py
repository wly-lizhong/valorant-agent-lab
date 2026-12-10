import pytest
import torch
from torch import nn
from valorant_lab.sequence.encoder_cuda_graph import FrozenEncoderCudaGraph
from valorant_lab.sequence.policy import resize_rgb


class SmallPolicy(nn.Module):
    def __init__(self, channels='RGB'):
        super().__init__()
        self.visual_trainable = False
        self.input_channels = channels
        self.vision = nn.Conv2d(3, 4, 3).eval()
        self.eval()

    def encode(self, x):
        x = resize_rgb(x)
        if self.input_channels == 'BGR':
            x = x[:, [2, 1, 0]]
        return self.vision(x)


def test_cpu_is_not_an_implicit_graph_fallback():
    with pytest.raises(ValueError, match='CUDA'):
        FrozenEncoderCudaGraph(SmallPolicy(), torch.zeros(1,3,16,16,dtype=torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU server required')
@pytest.mark.parametrize('channels', ['RGB', 'BGR'])
def test_current_images_own_outputs_restore_and_validate_frozen_contract(channels):
    p = SmallPolicy(channels).cuda()
    x = torch.arange(16*16*3, device='cuda').to(torch.uint8).reshape(1,16,16,3).permute(0,3,1,2)
    y = x.clone(); y.zero_()
    with torch.inference_mode():
        a, b = p.encode(x), p.encode(y)
        graph = FrozenEncoderCudaGraph(p, x)
        with pytest.raises(LookupError):
            with graph.installed():
                first = p.encode(x)
                second = p.encode(y)
                assert torch.equal(first, a) and torch.equal(second, b)
                assert first.data_ptr() != second.data_ptr()
                assert torch.equal(first, a), 'Next input must not overwrite prior features'
                with pytest.raises(ValueError):
                    p.encode(x.float())
                with pytest.raises(ValueError):
                    p.encode(x.contiguous())
                with pytest.raises(RuntimeError, match='another owner'):
                    with graph.installed():
                        pass
                raise LookupError('restore even on failure')
        assert 'encode' not in vars(p)
        assert torch.equal(p.encode(x), a)
        p.vision.weight.add_(1)
        with pytest.raises(RuntimeError, match='weights changed'):
            graph.encode(x)
