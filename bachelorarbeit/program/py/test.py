import matplotlib.pyplot as plt
import numpy as np


X = np.linspace(-100, 100)
f = lambda x: np.zeros(x.shape[0])

plt.plot(X, f(X))
plt.show()