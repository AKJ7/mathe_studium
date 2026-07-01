from sklearn.datasets import load_digits
from amg_manifold import AMGManifold
from sklearn.manifold import Isomap
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from matplotlib import offsetbox
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import ConfusionMatrixDisplay
import logging
from matplotlib import pyplot as plt
import numpy as np
from sklearn import metrics
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from time import time

logger = logging.getLogger(__name__)


def plot_data(X):
    fig, axs = plt.subplots(nrows=10, ncols=10, figsize=(10, 10))
    for idx, ax in enumerate(axs.flatten()):
        ax.imshow(X[idx].reshape((8, 8)), cmap=plt.cm.binary)
        ax.axis("off")
    _ = fig.suptitle("A selection from 64-dimensional digits dataset", fontsize=20)
    plt.show()


def plot_single_data(x: np.ndarray):
    plt.figure(1, figsize=(3, 3))
    plt.imshow(x, cmap=plt.cm.gray_r, interpolation="nearest")
    plt.show()


def bench_k_means(kmeans, name, data, labels):
    t0 = time()
    estimator = make_pipeline(StandardScaler(), kmeans).fit(data)
    fit_time = time() - t0
    results = [name, fit_time, estimator[-1].inertia_]
    clustering_metrics = [
        metrics.homogeneity_score,
        metrics.completeness_score,
        metrics.v_measure_score,
        metrics.adjusted_rand_score,
        metrics.adjusted_mutual_info_score,
    ]
    results += [m(labels, estimator[-1].labels_) for m in clustering_metrics]
    results += [
        metrics.silhouette_score(
            data,
            estimator[-1].labels_,
            metric="euclidean",
            sample_size=300,
        )
    ]
    formatter_result = (
        "{:9s}\t{:.3f}s\t{:.0f}\t{:.3f}\t{:.3f}\t{:.3f}\t{:.3f}\t{:.3f}\t{:.3f}"
    )
    formatter_result_title = (
        "{:15s}\t{:3s}\t{:9s}\t{:9s}\t{:9s}\t{:9s}\t{:9s}\t{:9s}\t{:9s}"
    )
    titles = "init\ttime\tinertia\thomo\tcompl\tv-meas\tARI\tAMI\tsilhouette"
    logger.info(formatter_result_title.format(*titles.split("\t")))
    logger.info(formatter_result.format(*results))


def plot_embedding(
    X, y, targets_names, title="(unknown)", n_neighbors=5, n_components=2
):
    _, ax = plt.subplots()
    X = MinMaxScaler().fit_transform(X)
    for digit in X.target_names:
        ax.scatter(
            *X[y == digit].T,
            marker=f"${digit}$",
            s=60,
            color=plt.cm.Dark2(digit),
            alpha=0.425,
            zorder=2,
        )
    shown_images = np.array([[1.0, 1.0]])  # just something big
    for i in range(X.shape[0]):
        dist = np.sum((X[i] - shown_images) ** 2, 1)
        if np.min(dist) < 4e-3:
            continue
        shown_images = np.concatenate([shown_images, [X[i]]], axis=0)
        current_image = (X[i].reshape((8, 8)),)
        imagebox = offsetbox.AnnotationBbox(
            offsetbox.OffsetImage(current_image, cmap=plt.cm.gray_r), X[i]
        )
        imagebox.set(zorder=1)
        ax.add_artist(imagebox)
    ax.set_title(title)
    ax.axis("off")


def run_pca(data):
    reduced_data = PCA(n_components=2).fit_transform(data)
    return reduced_data


def run_isomap(data):
    reduced_data = Isomap(n_neighbors=15, n_components=2).fit_transform(data)
    return reduced_data


def run_amg(data):
    reduced_data = AMGManifold(n_neighbors=15, n_components=2).fit_transform(data)
    return reduced_data


def run_classification(reduced_data, n_digits, name: str):
    kmeans = KMeans(init="k-means++", n_clusters=n_digits, n_init=4)
    kmeans.fit(reduced_data)
    h = 0.02
    x_min, x_max = reduced_data[:, 0].min() - 1, reduced_data[:, 0].max() + 1
    y_min, y_max = reduced_data[:, 1].min() - 1, reduced_data[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    Z = kmeans.predict(np.c_[xx.ravel(), yy.ravel()])

    Z = Z.reshape(xx.shape)
    plt.figure(1)
    plt.clf()
    plt.imshow(
        Z,
        interpolation="nearest",
        extent=(xx.min(), xx.max(), yy.min(), yy.max()),
        cmap=plt.cm.Paired,
        aspect="auto",
        origin="lower",
    )
    plt.colorbar()
    plt.plot(reduced_data[:, 0], reduced_data[:, 1], "k.", markersize=2)
    centroids = kmeans.cluster_centers_
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker="x",
        s=169,
        linewidths=3,
        color="w",
        zorder=10,
    )
    plt.title(
        f"K-means clustering on the digits dataset ({name}-reduced data)\n"
        "Centroids are marked with white cross"
    )
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.xticks(())
    plt.yticks(())
    plt.show()
    return kmeans


def run():
    X, y = load_digits(return_X_y=True, n_class=10)
    (n_samples, n_features), n_digits = X.shape, np.unique(y).size
    logger.info(f"Data shape: {X.shape}, {n_digits=}, {n_features=}, {n_digits=}")

    # Plots
    # plot_data(X)
    # plot_single_data(X[-1].reshape((8, 8)))

    # # # PCA Test
    # reduced_data = run_pca(X)
    # k_means = run_classification(reduced_data, n_digits, "PCA")
    # bench_k_means(k_means, "K-means on PCA", data=X, labels=y)
    #
    # # # IsoMap Test
    # reduced_data = run_isomap(X)
    # k_means = run_classification(reduced_data, n_digits, "IsoMap")
    # bench_k_means(k_means, "K-means on IsoMap", data=X, labels=y)

    # AMG Test
    reduced_data = run_amg(X)
    logger.info(f"Data shape: {reduced_data.shape}, {n_digits=}, {n_features=}")
    k_means = run_classification(reduced_data, n_digits, "AMG")
    bench_k_means(k_means, "K-means on AMG", data=X, labels=y)
    # logger.info(f"{reduced_data=}")

    # plot_embedding(X,y, title="Isomap")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info(f"Starting process")
    run()
    logger.info(f"Terminating Process")
