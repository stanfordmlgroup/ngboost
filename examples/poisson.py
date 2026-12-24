import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson as dist
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from ngboost import NGBRegressor
from ngboost.distns import Poisson

if __name__ == "__main__":

    SEED = 12345
    rng = np.random.RandomState(SEED)

    """
    This example generates synthetic count data. The first two features change
    the rate of the counts, and the other three are noise. Counts from a rate
    like this follow a Poisson distribution.
    """

    n_samples = 1000
    feature_names = [f"feature {i}" for i in range(5)]
    X = rng.normal(size=(n_samples, len(feature_names)))
    log_rate = 1.0 + 0.5 * X[:, 0] - 0.3 * X[:, 1]
    Y = rng.poisson(np.exp(log_rate))

    mean = np.mean(Y)
    variance = np.var(Y)

    print("Mean count: {:.4f}".format(mean))
    print("Variance of counts: {:.4f}".format(variance))

    k = np.arange(Y.max() + 1)

    plt.plot(
        k,
        dist.pmf(k, mean) * len(Y),
        "bo",
        markersize=9,
        label="expected counts",
    )
    plt.bar(k, np.bincount(Y), alpha=0.6, label="actual counts")
    plt.title("Naive Poisson Dist Using the Mean")
    plt.legend(loc="upper right")
    plt.show()

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=SEED
    )

    # baseline not using predictor data
    avg_count = np.mean(Y_train)
    y_dist = dist(avg_count)
    naive_NLL = -y_dist.logpmf(Y_test).mean()

    print(
        "Mean squared error using only the mean: {:.4f}".format(
            mean_squared_error(np.repeat(avg_count, len(Y_test)), Y_test)
        )
    )
    print(
        "Poisson negative log likelihood without using predictor variables: "
        "{:.4f}".format(naive_NLL)
    )

    ngb = NGBRegressor(Dist=Poisson, random_state=SEED)

    ngb.fit(X_train, Y_train)

    Y_preds = ngb.predict(X_test)
    Y_dists = ngb.pred_dist(X_test)

    # test Mean Squared Error
    test_MSE = mean_squared_error(Y_preds, Y_test)
    print("NGBoost MSE: {:.4f}".format(test_MSE))

    # test Negative Log Likelihood
    test_NLL = -Y_dists.logpmf(Y_test.flatten()).mean()
    print("NGBoost NLL: {:.4f}".format(test_NLL))

    # Feature importance for the rate (mu) trees
    feature_importance_mu = ngb.feature_importances_[0]
    order = np.argsort(feature_importance_mu)

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    fig.suptitle("Feature importance plot for distribution parameters", fontsize=17)
    ax.barh(
        [feature_names[i] for i in order],
        feature_importance_mu[order],
        color="skyblue",
    )
    ax.set_title("mu param")
    plt.show()

    print("Fitting NGBoost again after dropping unused features...")

    print("PREVIOUS MSE: {:.4f}".format(test_MSE))
    print("PREVIOUS NLL: {:.4f}".format(test_NLL))

    keep_features = [0, 1]

    ngb = NGBRegressor(Dist=Poisson, random_state=SEED)

    ngb.fit(X_train[:, keep_features], Y_train)

    Y_preds = ngb.predict(X_test[:, keep_features])
    Y_dists = ngb.pred_dist(X_test[:, keep_features])

    # test Mean Squared Error
    new_MSE = mean_squared_error(Y_preds, Y_test)
    print("NEW MSE AFTER DROPPING UNUSED FEATURES: {:.4f}".format(new_MSE))

    # test Negative Log Likelihood
    new_NLL = -Y_dists.logpmf(Y_test.flatten()).mean()
    print("NEW NLL AFTER DROPPING UNUSED FEATURES: {:.4f}".format(new_NLL))
