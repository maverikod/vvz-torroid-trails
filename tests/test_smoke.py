def test_import():
    import toro_tail_experiment as tte
    assert hasattr(tte, "__all__")
