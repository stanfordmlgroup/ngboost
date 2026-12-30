import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson as dist
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from ngboost import NGBRegressor
from ngboost.distns import Poisson

if __name__ == "__main__":
    SEED = 12345
    rng = np.random.default_rng(SEED)

    # Synthetic count data with a Poisson distribution, so the example needs no download.
    n_samples = 500
    X = rng.normal(size=(n_samples, 3))
    rate = np.exp(0.5 + 0.6 * X[:, 0] - 0.3 * X[:, 1] + 0.2 * X[:, 2])
    Y = rng.poisson(rate)

    mean = np.mean(Y)
    variance = np.var(Y)
    print("Count mean: {:.4f}".format(mean))
    print("Count variance: {:.4f}".format(variance))

    k = np.arange(Y.max() + 1)
    plt.hist(Y, bins=k, density=True, alpha=0.5, label="actual counts")
    plt.plot(k, dist.pmf(k, mean), "bo", markersize=5, label="Poisson(mean)")
    plt.title("Naive Poisson distribution using the mean")
    plt.legend(loc="upper right")
    plt.show()

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=SEED
    )

    avg_count = np.mean(Y_train)
    y_dist = dist(avg_count)
    naive_NLL = -y_dist.logpmf(Y_test).mean()
    print(
        "Mean squared error using only the mean: {:.4f}".format(
            mean_squared_error(np.repeat(avg_count, len(Y_test)), Y_test)
        )
    )
    print(
        "Poisson negative log likelihood without predictors: {:.4f}".format(
            naive_NLL
        )
    )

    ngb = NGBRegressor(Dist=Poisson, verbose=False, random_state=SEED)
    ngb.fit(X_train, Y_train)
    Y_preds = ngb.predict(X_test)
    Y_dists = ngb.pred_dist(X_test)

    test_MSE = mean_squared_error(Y_preds, Y_test)
    print("NGBoost MSE: {:.4f}".format(test_MSE))
    test_NLL = -Y_dists.logpmf(Y_test.flatten()).mean()
    print("NGBoost NLL: {:.4f}".format(test_NLL))

    # Feature importance for the loc trees.
    feature_importance_mu = ngb.feature_importances_[0]
    feature_names = ["x0", "x1", "x2"]
    order = np.argsort(feature_importance_mu)
    plt.figure(figsize=(8, 4))
    plt.barh(np.array(feature_names)[order], feature_importance_mu[order])
    plt.title("Feature importance for the mu parameter")
    plt.xlabel("importance")
    plt.tight_layout()
    plt.show()
