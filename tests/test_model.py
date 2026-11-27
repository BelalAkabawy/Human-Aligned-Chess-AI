import numpy as np
import torch
from chessai.model import HumanChessModel
from chessai.dataset import RECORD_DTYPE


def test_record_size_and_mask():
    assert RECORD_DTYPE.itemsize == 1764
    x = np.zeros((2, 4672), dtype=np.uint8)
    x[:, [0, 50, 4671]] = 1
    packed = np.packbits(x, axis=1, bitorder="little")
    assert np.array_equal(np.unpackbits(packed, axis=1, count=4672, bitorder="little"), x)


def test_forward_backprop_and_legal_mask():
    torch.manual_seed(0)
    model = HumanChessModel(4, blocks=1, use_time=True)
    boards = torch.randint(0, 2, (2, 18, 8, 8), dtype=torch.uint8)
    players = torch.tensor([0, 1])
    times = torch.randn((2, 4))
    legal = torch.zeros((2, 4672), dtype=torch.bool)
    legal[:, [0, 42, 777]] = True
    logits = model(boards, players, times, legal)
    assert logits.shape == (2, 4672)
    assert torch.all(logits[:, 9] < -1e8)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 42]))
    loss.backward()
    assert model.stem[0].weight.grad is not None
    assert model.context[0].weight.grad is not None
    assert model.player_embeddings.weight.grad is not None


def test_no_time_ablation():
    model = HumanChessModel(3, blocks=1, use_time=False)
    model.eval()
    b = torch.zeros((1, 18, 8, 8))
    p = torch.tensor([1])
    with torch.no_grad():
        a = model(b, p, torch.tensor([[600., 1., 5., 5.]]))
        z = model(b, p, torch.zeros((1, 4)))
    assert torch.allclose(a, z)
