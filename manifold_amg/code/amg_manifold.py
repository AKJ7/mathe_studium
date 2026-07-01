import warnings
from numbers import Integral, Real
from sklearn.neighbors import NearestNeighbors, kneighbors_graph, radius_neighbors_graph
from sklearn.base  import (BaseEstimator, TransformerMixin, ClassNamePrefixFeaturesOutMixin)


class AMGManifold(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """
    Non-linear dimensionality reduction through Algebraic Multigrid
    """
    def __init__(self):
        pass
