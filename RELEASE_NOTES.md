# RELEASE NOTES

## Unreleased

<!-- Each PR adds one line to a section below. Add a "### Breaking changes" section for PRs with the `breaking` label. At release time, change this heading to the version number and start a new "Unreleased" section above it. See CONTRIBUTING.md. -->

### Breaking changes

* `partial_fit` on a fitted model now keeps the initial parameters of the model. Before, each call fit them again to the new data but kept the old trees, so the predictions changed even with `n_estimators=0`. The results of repeated `partial_fit` calls change, and the model no longer moves at once to a new target level. If the level of your target changes over time, use `fit` on recent data. The results of `fit` do not change (PR #456)
* `fit` now records the number and the names of the columns of `X` in `n_features_in_` and `feature_names_in_`, and `fit` with a validation set, `partial_fit`, `score` and the predict methods raise a `ValueError` for other columns. Before, columns in another order gave wrong predictions and extra columns were ignored, both without an error. Pass the same columns in the same order as in `fit`. As in scikit-learn, you get a warning if only one of `fit` and predict has column names, and column names that mix strings and other types raise a `TypeError`. Models saved with an older version are not checked until you fit them again (issue #483, PR #504)

### New features

* `predict`, `pred_dist` and `predict_proba` are about twice as fast with the default tree base learners, and faster still for a few rows. ngboost now checks `X` once for each call, and not once for each tree. The predictions do not change. There is no speedup for `X` with NaN, sparse `X`, other base learners or the `staged_` methods (PR #462)

### Bug fixes

* `fit` now uses `sample_weight` when it fits the starting distribution. Before, it ignored the weights, so rows with zero weight still changed the predictions. `Normal`, `NormalFixedVar`, `NormalFixedMean`, `LogNormal`, `Exponential`, `HalfNormal`, `Laplace`, `Poisson`, `Weibull`, `MultivariateNormal`, `Bernoulli` and `k_categorical` use the weights in full. The other distributions, and custom distributions whose `fit` has no `sample_weight` argument, leave out the rows with zero weight but ignore the other weights. Results change for fits with weights that are not all equal (issue #435, PR #451)
* `NGBSurvival.fit` now accepts a list for the times `T`, which failed with an `AttributeError`. If the event indicators `E` and `T` have different lengths, it now raises a `ValueError`. Before, an `E` of length 1 was applied to all the rows without an error (PR #458)

### Documentation and CI

* Raise the minimum versions of the development tools to black 26.10.1, pytest 9.0.3 and pylint 4.0.9, which have security fixes. Contributors run `make install` again. The installed ngboost package does not change (PR #477)
* CI now runs the SHAP tests on Python 3.12 and later. Before, it always skipped them, because `shap` was not in the development dependencies. Contributors run `make install` again (issue #491, PR #495)

## Version 0.7.1

Bug fixes for `Gamma`, `NormalFixedMean`, censored survival scores and `max_iter=0`. Results change for `NormalFixedMean` fits, and a little for some censored survival fits.

### Bug fixes

* Fix the `Gamma` log-score gradient for the shape parameter when `beta * Y` is near 1e-10 or smaller. A constant of 1e-10 inside a logarithm made the gradient too small, for example 46.9 in place of 56.1 at `alpha=2`, `beta=1` and `Y=1e-12`. Fits on other targets do not change. `Gamma` no longer has the internal `eps` attribute (PR #460)
* `max_iter=0` now gives the initial distribution, before any boosting iteration, in `pred_dist`, `predict` and `predict_proba`, and an empty list in `staged_pred_dist`, `staged_predict` and `staged_predict_proba`. Before, `max_iter=0` used all the trees (PR #457)
* Fix the censored `LogScore` of `Exponential` and `LogNormal` far in the right tail. It used `log(1 - cdf + eps)`, so for a censored time far in the tail it stopped at about 23 for `Exponential` and 11.5 for `LogNormal`. The score now uses `logsf`, and the `LogNormal` gradient no longer adds `1e-5` to the survival function. `LogNormal` survival fits change a little (PR #459)
* Fix the starting scale of `NormalFixedMean`. `fit` measured the standard deviation around the sample mean and not around 0, and then used it as if it were its logarithm. For the targets `[-2, -1, 1, 2]`, the starting scale was 4.86 in place of 1.58. The results of `NormalFixedMean` fits change (PR #465)

## Version 0.7.0

Removes `load_ngboost_model`, which could run code from an untrusted model file, and stops support for pickle as a file format. Also fixes staged predictions for list and DataFrame inputs and NaN values in `feature_importances_`.

### Breaking changes

* Remove `load_ngboost_model`. It loaded a file with `joblib.load`, which runs any code that the file holds, so a model file from another person could run code on your computer. To load a model saved with scikit-learn < 1.3, use ngboost 0.6.2 (issue #466, PR #467)
* Stop support for pickle as a file format. ngboost no longer converts the state of older pickles: the `uncensor` flag and `_basedist` of models saved with ngboost 0.5.x, and classifiers saved without `classes_`. Such files can fail to load. Use skops to save models, as the user guide shows. To load an old pickle, use the ngboost version that saved it (issue #466, PR #467)

### Bug fixes

* Fix `staged_pred_dist`, `staged_predict` and `staged_predict_proba` for a list or a pandas DataFrame `X`. They failed with an `AttributeError` or a `KeyError`, because they did not check `X` as `predict` does (PR #455)
* Fix `feature_importances_`, which returned NaN for a distribution parameter whose trees never split. It now returns zero importances for that parameter (issue #453, PR #454)

### Documentation and CI

* Fix the tuning guide and `examples/multivariate_normal.py`, which predicted with `max_iter=ngb.best_val_loss_itr` and so used one tree fewer than the model with the lowest validation loss. `best_val_loss_itr` is a 0-based index: use `max_iter=ngb.best_val_loss_itr + 1` in your own code. The docstrings of `fit` and `partial_fit` now say this (PR #471)
* Release tags now have the version that is on PyPI. The release PR no longer adds `dev` to the version in `pyproject.toml`, so a build from a tag gives that release and not a development version (issue #474, PR #475)
* The saving page of the user guide now uses skops only. It loads a file with a fixed list of trusted types, and does not trust every type that the file asks for (issue #466, PR #467)

## Version 0.6.2

A `NegativeBinomial` distribution, fixes for `T`, `Cauchy`, `LogitNormal`, `NGBClassifier` and saving models that use SymPy factory distributions, and a fix for `load_ngboost_model` with scikit-learn 1.10.

### New features

* Add the `NegativeBinomial` distribution for overdispersed counts, built with the SymPy factory. Its parameters are the mean `mu` and the dispersion `n`, and its variance is `mu + mu**2 / n` (issue #281, PR #446)
* `make_distribution` accepts expressions as values of `scipy_kwarg_map`, for distributions that scipy parameterizes differently, such as `p = n / (n + mu)` for `scipy.stats.nbinom` (PR #446)

### Bug fixes

* Fix `T`, whose default fits failed after a few dozen iterations, because df grew until `exp` overflowed. The error was `ValueError: The fit diverged` in 0.6.1 and `ValueError: Input y contains NaN` before. df is now capped at `T.max_df` (1000), and `TLogScore` uses the exact Fisher information instead of a 100-draw Monte Carlo estimate, so `T` fits are about three times as fast and reproducible with `random_state`. The docstrings of the T classes no longer call loc and scale the mean and standard deviation (issue #275, PR #443)
* Fix saving models that use a distribution made with the SymPy factory (`Beta`, `BetaBernoulli`, `BetaBinomial`, `BetaBinomialEstN`, `LogitNormal` or a user's own) with pickle, joblib and skops. The generated classes reported `ngboost.distns.sympy_utils` as their module, so saving failed with a `PicklingError`. `make_distribution` and `make_sympy_log_score` now set the module of a class to the module that creates it, and take a new `module` argument (PR #445)
* Fix `sample(m)` of the SymPy factory distributions that use a scipy class, such as `Beta`. It failed for more than one row, and now returns one draw for each row in each of the `m` samples, as the other distributions do (PR #446)
* Fix `NGBClassifier(Dist=BetaBernoulli)`, which raised `ValueError` on binary labels because the classifier counted the classes as `n_params + 1`. Classification distributions now have an `n_classes` attribute, which `k_categorical` and the SymPy factory set and which defaults to `n_params + 1` for other subclasses (PR #448)
* Fix `LogitNormal.mean()`, and so `predict()`, which averaged 1000 random draws and gave a different value on each call. It is now computed by quadrature, is the same on every call, and is accurate to about 1e-14. The `make_distribution` docstring now warns that a regression distribution with neither `scipy_dist_cls` nor `mean_fn` gets the same random mean (PR #449)
* Fix the starting (marginal) fit of `Cauchy` and `CauchyFixedVar`, which used 3 degrees of freedom instead of 1. `TFixedDf.fit` and `TFixedDfFixedVar.fit` now use the `fixed_df` of the class they are called on, so subclasses with their own `fixed_df` also start from the right fit. The starting fit of `TFixedDfFixedVar` and `CauchyFixedVar` now also holds the scale at 1, as the model does (PR #450)
* Fix `load_ngboost_model` with scikit-learn 1.10, which raised `TypeError` because the tree node array has new fields (`left_cat_bitset`, `split_kind`) in a different order and `Tree` takes a new `n_categories` argument. The node array is now rebuilt in the layout of the installed scikit-learn, and the tree is rebuilt with the arguments of its own `__reduce__` (PR #472)

### Documentation and CI

* Add `AGENTS.md`, which gives AI coding agents the steps to review, merge and write PRs and to prepare a release. `CLAUDE.md` loads it in Claude Code (PR #470)
* The distribution tables of the user guide now list every distribution in `ngboost.distns`, with the keys of `params`, the scores and a reference for each, and notes on fixed parameters and on names that differ from `scipy.stats` (PR #447)

## Version 0.6.1

Bug fixes for scikit-learn integration, distribution attribute handling, and prediction indexing. Several distribution attributes are deprecated with `FutureWarning` to fix naming inconsistencies before a future breaking release.

### Bug fixes

* Fix `clone` and `GridSearchCV` for `NGBSurvival`. `NGBSurvival`, and `NGBRegressor` with a distribution that has only censored scores such as `LogNormal`, now store `Dist` as passed. `set_params(Dist=...)` and `set_params(Score=...)` now take effect at the next `fit` for every model, and `NGBSurvival.score(X, T, E)` takes the event indicators, which `GridSearchCV` passes to it when metadata routing is on (issue #270, PR #432)
* Stop the overflow warnings from trial steps that the line search rejects, such as `overflow encountered in exp` in `Normal`. They came most often from `natural_gradient=False` on a target with large units. Fitted models do not change (issue #352, PR #434)
* `fit` now raises a `ValueError` that says the fit diverged when the gradient has non-finite values, in place of the base learner's `Input y contains NaN` error (PR #434)
* Raise `AttributeError` for an attribute that a distribution does not have. Before, the distributions built on `scipy.stats` returned `None`, so a typo such as `dist.s` failed silently. Predicted distributions can now be pickled and deep-copied (issue #168, PR #433)
* Fix `len(dist)` and slicing such as `dist[0:2]` for `NormalFixedVar` and `NormalFixedMean` predictions, which raised an error because these classes did not store their parameters. New tests check `len` and slicing for every distribution in `ngboost.distns` (PR #441)
* Fix integer indexing such as `dist[0]` for `Bernoulli`, `k_categorical` and `MultivariateNormal` predictions, which raised an error because their constructors needed two-dimensional params. `dist[i]` is now the distribution of row i without the row axis, as for the other distributions (PR #442)
* Allow scikit-learn 1.7 and later on Python < 3.14. Before, ngboost needed scikit-learn < 1.7 there, so it could not be installed together with packages such as SHAP that need a newer version (issue #463, PR #464)

### New features

* `MultivariateNormal` `params` now gives the covariance matrices under the key `cov`, the name that `scipy.stats.multivariate_normal` uses. The old key `scale` is deprecated: `params['scale']` and `params.get('scale')` still return the covariance, but give a `FutureWarning`. Everywhere else in ngboost `scale` is a standard deviation, so users read the covariance as one. `scale` is no longer in `params.keys()` (issue #168, PR #438)
* Add `mu` and `sigma` to `LogNormal`, the mean and standard deviation of log(Y). `LogNormal.loc` and `LogNormal.scale` are deprecated and give a `FutureWarning`. `LogNormal.scale` was sigma, but `params['scale']` is exp(mu) as in `scipy.stats.lognorm`, and users mixed the two up. `params` does not change (issue #168, PR #433)
* The `var` attribute of `Normal`, `NormalFixedVar`, `NormalFixedMean`, `T`, `TFixedDf`, `TFixedDfFixedVar`, `Cauchy` and `CauchyFixedVar` is deprecated and gives a `FutureWarning`. It hides the `var()` method of `scipy.stats`, so `dist.var()` raises `TypeError` on these classes, while it works on the other distributions. In a future release, `var` will be that method. Use `dist.scale ** 2` for the current values, which works on every version. For the Normal classes these values are the variance. For the T and Cauchy classes they are the squared scale, not the variance (issue #168, PR #439)
* Add `df` to the `params` of `T`, `TFixedDf` and `TFixedDfFixedVar`, so that `scipy.stats.t(**dist.params)` rebuilds the predicted distribution. Before, `params` held only `loc` and `scale`. The `params` of `Cauchy` and `CauchyFixedVar` still hold only `loc` and `scale`, so that `scipy.stats.cauchy(**dist.params)` works as before (issue #168, PR #440)

### Documentation and CI

* Add a section on overflow warnings and diverging fits to the tuning page of the user guide (PR #434)
* Add SHAP integration tests for `NGBRegressor` and `NGBClassifier` with the `Explainer` and `TreeExplainer` APIs (PR #464)
* Fix the `xfail` marker on `test_dists_runs_on_examples_logscore` to target only the `T` distribution case, not all distributions (PR #437)
* Add `CONTRIBUTING.md`, which tells contributors how to write a release note and what counts as a breaking change, and a PR template. The release notes now have an `Unreleased` section that each PR adds to (PR #468)

## Version 0.6.0

### Breaking changes

* Drop support for Python 3.9, which reached end-of-life in October 2025. The minimum supported version is now Python 3.10
* `NGBoost.score` now returns the negative of the average scoring rule (the mean log-likelihood for `LogScore`), so that higher is better as scikit-learn expects. Previously, `GridSearchCV` and `cross_val_score` without an explicit `scoring` argument selected the worst model (issue #418, PR #423)
* Base learners are now seeded from the model `random_state`, so fits are reproducible and independent of `n_jobs`. Output for the default base learner shifts relative to 0.5.x (PR #417)

### New features

* Add optional `n_jobs` parameter to fit base learners in parallel with threads (PR #416)
* Support a distinct base learner for each distribution parameter, including scikit-learn nested parameters and feature importances for all-tree configurations (issue #338, PR #411)
* Add `validation_fraction` and `early_stopping_rounds` to `NGBClassifier` and `NGBSurvival` for API parity with `NGBRegressor` (issue #402, PR #407)
* Report fitted status to scikit-learn's `check_is_fitted` via `__sklearn_is_fitted__`, fixing `NotFittedError` in `Pipeline.predict` on sklearn >= 1.8 (PR #429)
* Set scikit-learn classifier metadata on `NGBClassifier` so that scikit-learn correctly identifies it as a classifier (PR #413)
* Handle array-like sample weights positionally and validate them at fit time; weights with wrong length, shape, NaN, or inf now raise `ValueError` (PR #425)
* Document saving and loading models with `skops` and test the round trip (PR #427)

### Bug fixes

* Fix the `CRPScore` metric of `Normal`, `NormalFixedMean`, and `LogNormal`, which was off by a factor of the predicted scale. Fits using `CRPScore` with these distributions now produce correct natural gradients (issue #421, PR #424)
* Fix the scale gradient of the `Laplace` `CRPScore`, which dropped a `0.75 * scale` term (PR #419)
* Fix censored scores and gradients for `Exponential` and `LogNormal`, which swapped censored and observed rows and had sign and extra-term errors (PR #420)
* Fix the log-scale Fisher information of `TFixedDf` and `Cauchy`, which was off by a factor of `4 * var` (PR #422)
* Reset validation iteration metadata on refit so that re-calling `fit` on the same model behaves identically to fitting a fresh one (PR #426)
* Keep `random_state` as given and seed a fresh generator in `fit`, so that `get_params` returns the original value and clones behave identically (PR #417)
* Replace the deprecated `friedman_mse` criterion with `squared_error` for the default tree learner (issue #408, PR #409)

### Documentation and CI

* Build the user guide with Jupyter Book 2 in GitHub Actions and deploy on push to master (PR #428)
* Remove the old prebuilt docs site generated by jupyter-book 0.x in 2020 (PR #430)
* Run user guide notebooks during the docs build with `--execute`, replacing removed `load_boston` calls with `load_diabetes` (PR #431)
* Mark observed rows as events in the survival examples (PR #436)
* Run the test matrix once per commit and cancel stale PR runs via concurrency groups (PR #444)
* Fix scikit-learn wheel resolution on Python 3.14 (PR #414)

## Version 0.5.10

* Add `load_ngboost_model` compatibility loader for models saved with scikit-learn < 1.3 and loaded under newer scikit-learn versions (issue #389)
* Backfill `missing_go_to_left` during load and restore trees to standard sklearn `Tree` instances after deserialization
* Add targeted regression tests for old-style tree-node pickles and helper-level tests for `Y_from_censored` and compatibility loading paths in `tests/test_helpers.py`

## Version 0.5.9

* Add SymPy-powered distribution factory support for defining LogScore and NGBoost distributions from symbolic expressions or `sympy.stats` distributions
* Add new built-in distributions via the factory, including Beta, Beta-Bernoulli, Beta-Binomial, and Logit-Normal
* Add support for Python 3.14 and update CI matrix to test Python 3.14
* Bump development version to `0.5.9dev`

## Version 0.5.8

* Fix numpy2 natural gradient compatibility

## Version 0.5.7

* Support for Python 3.13
* Update to dev dependencies

## Version 0.5.6

* Add support for Weibull and HalfNormal Distributions

## Version 0.5.5

* Upgrade sklearn > 1.6

## Version 0.5.4

* Update to partial fit to respect validation data

## Version 0.5.3

* Allow NAN as input
* Poetry update

## Version 0.5.2

* Support for Numpy 2.0
* Value error fix
* Linting updates

## Version 0.5.1

* Adds support for NormalFixedMean distribution
* Updates to makefile for easier publishing

## Version 0.5.0

* Drops support for python 3.7 and 3.8
* Now supports Python 3.11 and 3.12
* Fixed issue with np.bool
* Optimized memory usage in pred-dist
* Removed declared pandas dependency
* Significant improvements to run times on tests during development
* Minor enhancements to github actions

## Version 0.4.2

* Fix deprecated numpy type alias. This was causing a warning with NumPy >=1.20 and an error with NumPy >=1.24
* Remove pandas as a declared dependency

## Version 0.4.1

### Added `partial_fit` method for incremental learning

NGBoost now includes a new `partial_fit` method that allows for incremental learning. This method appends new base models to the existing ones, which can be useful when new data becomes available over time or when the data is too large to fit in memory all at once.

The `partial_fit` method takes similar parameters to the `fit` method, including predictors `X`, outcomes `Y`, and validation sets `X_val` and `Y_val`. It also supports custom weights for the training and validation sets, as well as early stopping and custom loss monitoring.

Please note that the `partial_fit` method is not yet fully tested and may not work as expected in all cases. Use it with caution and thoroughly test its behavior in your specific use case before relying on it in production.

## Version 0.4.0

* Added support for the gamma distribution
* Added sklearn support to `set_params`
* Fixed off-by-one issue for max trees
* Upgraded version of `black` formatter to 22.8.0
