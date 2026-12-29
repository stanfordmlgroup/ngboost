"""set_params on one model must not change the base learner of another one."""

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

from ngboost import NGBClassifier, NGBRegressor, NGBSurvival
from ngboost.learners import default_tree_learner


@pytest.mark.parametrize("learner", [NGBRegressor, NGBClassifier, NGBSurvival])
def test_nested_set_params_does_not_change_other_models(learner):
    # All models with the default Base hold the same object (issue #481)
    default_depth = default_tree_learner.max_depth
    before, model = learner(), learner()

    model.set_params(Base__max_depth=default_depth + 4)

    assert model.Base.max_depth == default_depth + 4
    assert before.Base.max_depth == default_depth
    assert learner().Base.max_depth == default_depth
    assert default_tree_learner.max_depth == default_depth


def test_sequence_nested_set_params_does_not_change_other_models():
    tree = DecisionTreeRegressor(max_depth=1)
    bases = [tree, tree]
    model, other = NGBRegressor(Base=bases), NGBRegressor(Base=bases)

    model.set_params(Base__0__max_depth=5)

    assert [base.max_depth for base in model.Base] == [5, 1]
    assert [base.max_depth for base in other.Base] == [1, 1]
    assert tree.max_depth == 1


def test_grid_search_over_base_params_keeps_the_estimator():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    model = NGBRegressor(n_estimators=2, verbose=False)
    search = GridSearchCV(model, {"Base__max_depth": [1, 2]}, cv=2).fit(X, X[:, 0])

    assert (
        search.best_estimator_.Base.max_depth == search.best_params_["Base__max_depth"]
    )
    assert model.Base.max_depth == default_tree_learner.max_depth == 3
