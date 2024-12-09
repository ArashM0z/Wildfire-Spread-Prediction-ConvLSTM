import torch

from wildfire.model.convlstm import ConvLSTMCell, FireSpreadNet


def test_convlstm_cell_returns_correct_shapes():
    cell = ConvLSTMCell(channels=3, hidden=8, kernel=3)
    h0, c0 = cell.init_state(2, 8, 8)
    x = torch.randn(2, 3, 8, 8)
    h, c = cell(x, (h0, c0))
    assert h.shape == (2, 8, 8, 8)
    assert c.shape == (2, 8, 8, 8)


def test_firespreadnet_forward_returns_single_channel_mask():
    m = FireSpreadNet(in_channels=4, hidden=8, n_layers=2)
    x = torch.randn(3, 5, 4, 12, 12)
    out = m(x)
    assert out.shape == (3, 1, 12, 12)


def test_predict_proba_in_unit_interval():
    m = FireSpreadNet(in_channels=4, hidden=8, n_layers=1)
    x = torch.randn(2, 3, 4, 8, 8)
    p = m.predict_proba(x)
    assert (p >= 0).all() and (p <= 1).all()


def test_gradients_flow_through_convlstm():
    m = FireSpreadNet(in_channels=2, hidden=4, n_layers=1)
    x = torch.randn(1, 3, 2, 8, 8)
    out = m(x)
    out.pow(2).mean().backward()
    has = sum(int(p.grad is not None and p.grad.abs().sum() > 0)
              for p in m.parameters())
    assert has > 0
