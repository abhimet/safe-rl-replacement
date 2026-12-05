"""Safety-mask behavior of the preference loss."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'navigation_study'))
from preference_study import safe_preference_loss

def test_safe_preference_gradients():
    q = torch.tensor([[3., 1., 9., 2.], [5., 2., 1., 0.]], requires_grad=True)
    teacher = torch.tensor([[2., 1., 100., 0.], [1., 2., 3., 4.]], requires_grad=True)
    safe = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 0]], dtype=torch.bool)
    loss = safe_preference_loss(q, teacher, safe)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.all(q.grad[~safe] == 0)
    assert teacher.grad is None
    assert torch.all(q.grad[1] == 0)
    assert torch.allclose(loss, safe_preference_loss(q.detach() + 10, teacher, safe), atol=1e-5)


def test_all_unsafe_margin_uses_unproposed_actions_and_detaches_safe_reference():
    from preference_study import all_unsafe_margin_loss
    q = torch.tensor([[2., 1., 4., 3.], [3., 2., 1., 0.]], requires_grad=True)
    safe = torch.tensor([[True, True, False, False], [True, True, True, True]])
    loss = all_unsafe_margin_loss(q, safe)
    assert loss.item() == 3.0
    loss.backward()
    assert q.grad.tolist() == [[0., 0., 1., 0.], [0., 0., 0., 0.]]


def test_all_unsafe_margin_zero_when_satisfied_or_no_unsafe():
    from preference_study import all_unsafe_margin_loss
    q = torch.tensor([[3., 2., 1., 0.]], requires_grad=True)
    for safe in (torch.tensor([[True, True, False, False]]), torch.ones_like(q, dtype=torch.bool)):
        loss = all_unsafe_margin_loss(q, safe)
        assert loss.item() == 0.0
        loss.backward()
    assert torch.all(q.grad == 0)
