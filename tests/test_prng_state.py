import pytest
from driftguard.synth.prng import DeterministicRNG

def test_checkpoint_restores_exact_sequence():
    rng=DeterministicRNG(2026)
    for _ in range(7): rng.next_u64()
    state=rng.getstate()
    expected=[rng.next_u64() for _ in range(20)]
    rng.setstate(state)
    assert [rng.next_u64() for _ in range(20)] == expected

def test_checkpoint_transfers_between_instances():
    source=DeterministicRNG(11)
    for _ in range(5): source.random()
    state=source.getstate()
    expected=[source.next_u64() for _ in range(10)]
    restored=DeterministicRNG(999)
    restored.setstate(state)
    assert [restored.next_u64() for _ in range(10)] == expected

@pytest.mark.parametrize("invalid",[0,-1,1 << 64,3.14,"123",None,True])
def test_invalid_checkpoint_rejected(invalid):
    with pytest.raises(ValueError):
        DeterministicRNG().setstate(invalid)

def test_invalid_checkpoint_preserves_state():
    rng=DeterministicRNG(42)
    state=rng.getstate()
    with pytest.raises(ValueError):
        rng.setstate(0)
    assert rng.getstate() == state
