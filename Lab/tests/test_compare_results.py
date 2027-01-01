from compare_results import paired_comparison


def test_paired_comparison_uses_seed_matched_day7_differences():
    train = [
        {"seed": 1, "arm": "learner", "change": None, "exams": {"7": {"all": .8, "unseen": .6}}},
        {"seed": 2, "arm": "learner", "change": None, "exams": {"7": {"all": .7, "unseen": .5}}},
    ]
    aether = [
        {"seed": 1, "arm": "learner", "change": None, "exams": {"7": {"all": .6, "unseen": .4}}},
        {"seed": 2, "arm": "learner", "change": None, "exams": {"7": {"all": .8, "unseen": .6}}},
    ]
    result = paired_comparison(train, aether, "near")
    assert result["all"]["paired_seeds"] == 2
    assert abs(result["all"]["train_minus_aether"] - .05) < 1e-12
    assert result["all"]["train_wins"] == 1
    assert result["all"]["aether_wins"] == 1
