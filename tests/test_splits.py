from trading_platform.models.splits import WalkForwardSplitter


def test_walk_forward_splitter_uses_expanding_train_window() -> None:
    splitter = WalkForwardSplitter(n_splits=3, min_train_size=10, validation_size=4, step_size=4)
    splits = list(splitter.split(30))

    assert len(splits) == 3
    assert splits[0].train_index.tolist() == list(range(10))
    assert splits[0].validation_index.tolist() == list(range(10, 14))
    assert splits[1].train_index.tolist() == list(range(14))
    assert splits[1].validation_index.tolist() == list(range(14, 18))
    assert splits[2].fold == 2

