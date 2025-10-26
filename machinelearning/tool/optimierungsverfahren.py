from typing import *
import numpy as np
from collections.abc import Iterable
import scipy.optimize as sopt


__all__ = [
    'AbbruchkriteriumMaximalIterationen',
    'AbbruchkriteriumNorm',
    'AbbruchKriteriumAufgabe',
    'GradientenVerfahren',
    'GradientenVerfahrenMitBacktracking',
    'GradientenVerfahrenSteepestDescent',
    'NewtonVerfahren',
    'NewtonVerfahren2'
]


class AbbruchkriteriumMaximalIterationen:
    def __init__(self, max_n: int):
        assert max_n > 0
        self.max = max_n
        self.counter = 0

    def __call__(self, value) -> bool:
        self.counter += 1
        return self.counter >= self.max


class AbbruchkriteriumNorm:
    def __init__(self, nabla_f, epsilon: float):
        self.nabla_f = nabla_f
        self.epsilon = epsilon

    def __call__(self, value) -> bool:
        if isinstance(value, Iterable):
            return np.sqrt(sum(np.square(value))) < self.epsilon
        else:
            return np.abs(value) < self.epsilon


class AbbruchKriteriumAufgabe:
    def __init__(self, nabla_f):
        self.__nabla_f = nabla_f

    def __call__(self, value) -> bool:
        return np.sqrt(sum(np.square(self.__nabla_f(*value)))) <= 0.5


class GradientenVerfahren:
    def __init__(self, nabla_f, schrittweite, startpunkt, abbruchkriterium):
        assert schrittweite > 0
        self._nabla_f = nabla_f
        self._schrittweite = schrittweite
        self._startpunkt = startpunkt
        self._abbruchkriterium = abbruchkriterium
        self._xk = self._startpunkt

    def __call__(self, func=None):
        while not self._abbruchkriterium(self._xk):
            if func is not None:
                func(self._xk)
            self._xk = self._xk - self._schrittweite * self._nabla_f(*self._xk)


class GradientenVerfahrenMitBacktracking(GradientenVerfahren):
    def __init__(self, f, nabla_f, daempfungsfaktor, schrittweite, startpunkt, abbruchkriterium):
        super(GradientenVerfahrenMitBacktracking, self).__init__(nabla_f, schrittweite, startpunkt, abbruchkriterium)
        self._f = f
        self._daempfungsfaktor = daempfungsfaktor

    def __call__(self, func=None):
        while not self._abbruchkriterium(self._xk):
            while self._f(*(np.array(self._xk - self._schrittweite * self._nabla_f(*self._xk)))) > (self._f(*self._xk) - (self._schrittweite * .5) * abs(sum(np.square(self._nabla_f(*self._xk))))):
                self._schrittweite = self._daempfungsfaktor * self._schrittweite
            if func is not None:
                func(self._xk)
            self._xk = self._xk - self._schrittweite * self._nabla_f(*self._xk)


class GradientenVerfahrenSteepestDescent(GradientenVerfahren):
    def __init__(self, f, nabla_f, schrittweite, startpunkt, abbruchkriterium):
        super(GradientenVerfahrenSteepestDescent, self).__init__(nabla_f, schrittweite, startpunkt, abbruchkriterium)
        self._f = f

    def __call__(self, func=None):
        while not self._abbruchkriterium(self._xk):
            if func is not None:
                func(self._xk)
            self._xk = self._xk - self._schrittweite * self._nabla_f(*self._xk)
            self._schrittweite = sopt.fmin(lambda x: self._f(*(self._xk - x*self._nabla_f(*self._xk))), 0, disp=False)


class NewtonVerfahren:
    def __init__(self, func: Callable, first_diff: Callable, x_0, abbruchkriterium):
        self.func = func
        self.first_diff = first_diff
        self.x = x_0
        self.abbruchkriterium = abbruchkriterium

    def __call__(self, cb):
        while not self.abbruchkriterium(self.x):
            self.x = self.x - self.func(self.x) / self.first_diff(self.x)
            cb(self.x)


class NewtonVerfahren2:
    def __init__(self, diff_1: Callable, diff_2: Callable, x_0, abbruchkriterium):
        self.diff_1 = diff_1
        self.diff_2 = diff_2
        self.x = x_0
        self.abbruchkriterium = abbruchkriterium

    def __call__(self, cb):
        n_iter = 0
        while not self.abbruchkriterium(self.x):
            if not isinstance(self.x, Iterable):
                self.x = self.x - self.diff_1(self.x) / self.diff_2(self.x)
            else:
                self.x = self.x - self.diff_1(self.x) @ np.linalg.inv(self.diff_2(self.x))
            n_iter = n_iter + 1
            print(n_iter)
            print(self.x)
