import pytest

torch = pytest.importorskip("torch")

from simview.state import SimViewBodyState


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.float64])
def test_contacts_from_mask(dtype):
    # Batch of 2, 3 candidate points. Non-zero entries become contact indices.
    mask = torch.tensor([[1, 0, 1], [0, 0, 0]]).to(dtype)
    assert SimViewBodyState._process_contacts(mask) == [[0, 2], []]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_contacts_from_indices(dtype):
    idx = torch.tensor([[0, 2], [1, 1]], dtype=dtype)
    assert SimViewBodyState._process_contacts(idx) == [[0, 2], [1, 1]]


def test_contacts_list_of_lists_passthrough():
    assert SimViewBodyState._process_contacts([[0, 2], []]) == [[0, 2], []]


def test_unknown_optional_attribute_raises():
    pos = torch.zeros(2, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
    with pytest.raises(ValueError, match="Unknown optional attribute"):
        SimViewBodyState("Box", pos, quat, {"not_a_real_attr": torch.zeros(2, 3)})


def test_single_batch_contacts_are_wrapped_per_batch():
    """The wire shape is per-batch, so a 1-D input must not come out flat."""
    assert SimViewBodyState._process_contacts(torch.tensor([1, 2, 3])) == [[1, 2, 3]]
    assert SimViewBodyState._process_contacts(torch.tensor([True, False, True])) == [
        [0, 2]
    ]
    assert SimViewBodyState._process_contacts([]) == []


def test_list_of_per_batch_contact_tensors_is_one_row_per_batch():
    """Each tensor is one batch's indices/mask, not a batch of its own."""
    per_batch = [torch.tensor([0, 2]), torch.tensor([1])]
    assert SimViewBodyState._process_contacts(per_batch) == [[0, 2], [1]]
    masks = [torch.tensor([True, False, True]), torch.tensor([False, False, False])]
    assert SimViewBodyState._process_contacts(masks) == [[0, 2], []]
    with pytest.raises(ValueError, match="one 1-D"):
        SimViewBodyState._process_contacts([torch.zeros(2, 3, dtype=torch.long)])
