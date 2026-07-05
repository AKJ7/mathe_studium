import warnings
from numbers import Integral, Real

from sklearn.neighbors import NearestNeighbors, kneighbors_graph, radius_neighbors_graph
from sklearn.base import (
    BaseEstimator,
    TransformerMixin,
    ClassNamePrefixFeaturesOutMixin,
    _fit_context,
)
from sklearn.utils import check_random_state, check_symmetric
from sklearn.utils.validation import FLOAT_DTYPES, validate_data
from sklearn.utils._param_validation import Interval, StrOptions, validate_params
from sklearn.utils.graph import _fix_connected_components
from sklearn.utils.fixes import _ensure_sparse_index_int32
from sklearn.metrics.pairwise import _VALID_METRICS
from scipy.sparse.csgraph import connected_components, shortest_path, laplacian
from scipy.sparse import issparse, diags
from sklearn.manifold import SpectralEmbedding, spectral_embedding
import numpy as np
from scipy.sparse.linalg import lobpcg
from scipy.linalg import eigh
import pyamg
import logging

logger = logging.getLogger(__name__)

# TODO: Use diffusion maps
# TODO: Use Bootstrap AMG


def _amg_manifold(
    X,
    n_neighbors,
    n_components,
    eigen_solver,
    tol,
    max_iter,
    method,
    random_state,
    n_jobs,
    normed=True,
    max_coarse=20,
):
    # Symmetrise
    A = X.maximum(X.T)
    check_symmetric(A, raise_warning=True)

    # Compute Laplacian
    L = laplacian(A, normed=normed)

    # embedding = spectral_embedding(
    #     adjacency=A,
    #     n_components=n_components,
    #     # eigen_solver="amg",
    #     random_state=random_state,
    # )
    # return embedding, None

    # AMG Aggregation
    ml = pyamg.smoothed_aggregation_solver(
        L, max_coarse=max_coarse, symmetry="symmetric"
    )

    for i, level in enumerate(ml.levels):
        logger.info(
            f"Level: {i}, {level.A.shape}"
        )  # , {level.P.shape}, {level.R.shape}")

    # Solve on coarsest level
    Ac = ml.levels[-2].A.toarray()
    vals, vecs = eigh(Ac)
    vals = vals[: n_components + 1]
    vecs = vecs[:, : n_components + 1]

    # Prolongate
    for level in reversed(range(len(ml.levels) - 2)):
        P = ml.levels[level].P
        logger.info(f"Shape: {vecs.shape}")
        vecs = P @ vecs  # Prolongate Eigenvalue
        vecs /= np.linalg.norm(vecs, axis=0)
        ml_level = pyamg.smoothed_aggregation_solver(
            ml.levels[level].A, max_coarse=max_coarse, symmetry="symmetric"
        )  # AMG preconditionaer for current level
        M = ml_level.aspreconditioner()
        vals, vecs = lobpcg(
            A=ml.levels[level].A, X=vecs, M=M, largest=False, maxiter=max_iter, tol=tol
        )
        logger.info(f"{vecs.shape=} {level=}")
    embedding = vecs[:, 1 : n_components + 1]
    return embedding, ml


class AMGManifold(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """
    Non-linear dimensionality reduction through Algebraic Multigrid
    """

    _parameter_constraints: dict = {
        "n_neighbors": [Interval(Integral, 1, None, closed="left")],
        "n_components": [Interval(Integral, 1, None, closed="left")],
        "eigen_solver": [StrOptions({"auto", "arpack", "dense"})],
        "tol": [Interval(Real, 0, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left"), None],
        "method": [StrOptions({"standard", "hessian", "modified", "ltsa", "auto"})],
        "neighbors_algorithm": [StrOptions({"auto", "brute", "kd_tree", "ball_tree"})],
        "random_state": ["random_state"],
        "n_jobs": [None, Integral],
        "p": [Interval(Real, 1, None, closed="left")],
        "metric": [StrOptions(set(_VALID_METRICS) | {"precomputed"}), callable],
        "metric_params": [dict, None],
    }

    def __init__(
        self,
        *,
        n_neighbors=5,
        radius=None,
        n_components=2,
        eigen_solver="auto",
        tol=0,
        max_iter=None,
        method="auto",
        neighbors_algorithm="auto",
        n_jobs=None,
        metric="minkowski",
        p=2,
        metric_params=None,
        random_state=None,
    ):
        self.n_neighbors = n_neighbors
        self.radius = radius
        self.n_components = n_components
        self.eigen_solver = eigen_solver
        self.tol = tol
        self.max_iter = max_iter
        self.method = method
        self.neighbors_algorithm = neighbors_algorithm
        self.n_jobs = n_jobs
        self.metric = metric
        self.p = p
        self.metric_params = metric_params
        self.random_state = random_state
        self.embedding_ = None

    @_fit_context(prefer_skip_nested_validation=False)
    def fit(self, X: np.ndarray, y=None):
        """
        Compute the embedding vectors for data X

        :param X: Trainings set
        :param y:
        :return:
        """
        self._fit_transform(X)
        return self

    @_fit_context(prefer_skip_nested_validation=False)
    def fit_transform(self, X):
        """
        Fit the model from data in X and transform X

        :param X:
        :return:
        """
        self._fit_transform(X)
        return self.embedding_

    def transform(self, X):
        """
        Transform X

        :param X:
        :return:
        """
        return self.embedding_

    def _fit_transform(self, X):
        if self.n_neighbors is not None and self.radius is not None:
            raise ValueError(
                "Both n_neighbors and radius are provided. Use"
                f" AMGManifold(radius={self.radius}, n_neighbors=None)"
                "if intended to use radius-based neighbors"
            )
        self.nbrs_ = NearestNeighbors(
            n_neighbors=self.n_neighbors,
            radius=self.radius,
            algorithm=self.neighbors_algorithm,
            metric=self.metric,
            p=self.p,
            metric_params=self.metric_params,
            n_jobs=self.n_jobs,
        )
        random_state = check_random_state(self.random_state)
        X = validate_data(self, X, dtype=float)
        self.nbrs_.fit(X)
        self.n_features_in_ = self.nbrs_.n_features_in_
        if hasattr(self.nbrs_, "feature_names_in_"):
            self.n_features_names_in_ = self.nbrs_.feature_names_in_
        if self.n_neighbors is not None:
            nbg = kneighbors_graph(
                self.nbrs_,
                self.n_neighbors,
                metric=self.metric,
                p=self.p,
                metric_params=self.metric_params,
                mode="distance",
                n_jobs=self.n_jobs,
            )
        else:
            nbg = radius_neighbors_graph(
                self.nbrs_,
                radius=self.radius,
                metric=self.metric,
                p=self.p,
                metric_params=self.metric_params,
                mode="distance",
                n_jobs=self.n_jobs,
            )
        # Compute the number of connected components, and connect the different components
        # to be able to compute a shortest path between all pairs of samples in the graph
        # of samples in the graph
        # Similar fix to cluster._agglomerative._fix_connectivity
        n_connected_components, labels = connected_components(nbg)
        if n_connected_components > 1:
            if self.metric == "precomputed" and issparse(X):
                raise RuntimeError(
                    "The number of connected components of the neighbors graph"
                    f" is {n_connected_components} > 1. The graph cannot be "
                    "completed with metric='precomputed', and Isomap cannot be"
                    "fitted. Increase the number of neighbors to avoid this "
                    "issue, or precompute the full distance matrix instead "
                    "of passing a sparse neighbors graph."
                )
            warnings.warn(
                (
                    "The number of connected components of the neighbors graph "
                    f"is {n_connected_components} > 1. Completing the graph to fit"
                    " Isomap might be slow. Increase the number of neighbors to "
                    "avoid this issue."
                ),
                stacklevel=2,
            )
            nbg = _fix_connected_components(
                X=self.nbrs_._fit_X,
                graph=nbg,
                n_components=n_connected_components,
                component_labels=labels,
                mode="distance",
                metric=self.nbrs_.effective_metric_,
                **self.nbrs_.effective_metric_params_,
            )
        _ensure_sparse_index_int32(nbg)
        X = kneighbors_graph(X, 20, mode="connectivity", n_jobs=self.n_jobs)

        self.embedding_, self.recontruction_error_ = _amg_manifold(
            X=nbg,
            n_neighbors=self.n_neighbors,
            n_components=self.n_components,
            eigen_solver=self.eigen_solver,
            tol=self.tol,
            max_iter=self.max_iter,
            method=self.method,
            random_state=random_state,
            n_jobs=self.n_jobs,
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        # tags.input_tags.parse = True
        return tags
