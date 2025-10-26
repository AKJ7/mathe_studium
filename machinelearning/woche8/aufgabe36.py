import numpy
import typing
import pprint
import random
import sklearn

import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import seaborn as sns

sns.set_style('darkgrid')
np.random.seed(42)


def gauss_verteilung(x, erwartung, varianz):
    return (1. / np.sqrt(2 * np.pi * varianz)) * np.exp(-(x - erwartung)** 2 / (2 * varianz**2))

def gauss_verteilung_mutlivariante(x, d, mean, covarianz):
    x_m = x - mean
    return (1.0 / (np.sqrt((2 * np.pi) ** d) * np.linalg.det(covarianz))) * np.exp(- 0.5 * (np.transpose(x_m).dot(np.linalg.inv(covarianz)).dot(x_m)))


mean = np.array([0, 0, 0])
covarianz = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

def random_gauss_vector():
    return gauss_verteilung_mutlivariante(np.array([random.random() for _ in range(3)]), 3, mean, covarianz=covarianz)

def generate_daten_satz():
    return np.array([[random_gauss_vector() for _ in range(3)] for _ in range(20)])

def matrixMult(x):
    numb = x.shape[0]
    retVal = np.zeros([numb, numb])
    for i in range(numb):
        for j in range(numb):
            retVal[i, j] = x[i] * x[j]
    return retVal

def PCA(X, k):
    # S, V = np.linalg.eig(matrixMult(X))
    # S = np.fill_diagonal(np.zeros())
    # C_stern, W_stern =
    P, N = X.shape

    # X = USV
    S = np.zeros(N, P)
    V = np.zeros(P, P)
    U = np.zeros(N, N)

    for i in range(P):
        S[i], =  np.linalg.eig(matrixMult(X[i]))



PCA(generate_daten_satz(), 2)


# K1, K2 = generate_daten_satz(), generate_daten_satz()





# def generate_surface(mean, covarianz, d):
#     nb_of_x = 100
#     x1s = np.linspace(-5, 5, num=nb_of_x)
#     x2s = np.linspace(-5, 5, num=nb_of_x)
#     x1, x2 = np.meshgrid(x1s, x2s)
#     pdf = np.zeros([nb_of_x, nb_of_x])
#     for i in range(nb_of_x):
#         for j in range(nb_of_x):
#             pdf[i, j] = gaus_verteilung_mutlivariante(np.array([x1[i, j], x2[i, j]]), d, mean, covarianz)
#     return x1, x2, pdf
#
##subplot
# fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(8,4))
# d = 2  # number of dimensions
#
##Plot of independent Normals
# bivariate_mean = np.array([0., 0.]).astype(np.float)  # Mean
# bivariate_covariance = np.array([[1, 0], [0, 1]]).astype(np.float)  # Covariance
# x1, x2, p = generate_surface(
#     bivariate_mean, bivariate_covariance, d)
##Plot bivariate distribution
# con = ax1.contourf(x1, x2, p, 100, cmap=cm.YlGnBu)
# ax1.set_xlabel('$x_1$', fontsize=13)
# ax1.set_ylabel('$x_2$', fontsize=13)
# ax1.axis([-2.5, 2.5, -2.5, 2.5])
# ax1.set_aspect('equal')
# ax1.set_title('Independent variables', fontsize=12)
#
##Plot of correlated Normals
# bivariate_mean = np.array([0., 1.])  # Mean
# bivariate_covariance = np.array([[1., 0.8], [0.8, 1.]])  # Covariance
# x1, x2, p = generate_surface(
#     bivariate_mean, bivariate_covariance, d)
##Plot bivariate distribution
# con = ax2.contourf(x1, x2, p, 100, cmap=cm.YlGnBu)
# ax2.set_xlabel('$x_1$', fontsize=13)
# ax2.set_ylabel('$x_2$', fontsize=13)
# ax2.axis([-2.5, 2.5, -1.5, 3.5])
# ax2.set_aspect('equal')
# ax2.set_title('Correlated variables', fontsize=12)
#
## Add colorbar and title
# fig.subplots_adjust(right=0.8)
# cbar_ax = fig.add_axes([0.85, 0.15, 0.02, 0.7])
# cbar = fig.colorbar(con, cax=cbar_ax)
# cbar.ax.set_ylabel('$p(x_1, x_2)$', fontsize=13)
# plt.suptitle('Bivariate normal distributions', fontsize=13, y=0.95)
# plt.show()
#