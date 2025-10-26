import matplotlib as mpl
import numpy as np
import matplotlib.pyplot as plt


X = np.linspace(0, 50, 500)
Y = X
Y_1 = np.sqrt(X**2 + 15**2)
Y_2 = np.sqrt(X**2 - 15**2)

signal_processor = [19.09, 17.81]
telefon_chip = [20.45, 3.34]
interpreter_chip = [5.45, 5.56]
drucker_schalter = [5, 3.34]
fax_signal_chip = [2.72, 10.02]
verstaerker = [5.45, 6.68]
sprach_chip = [8.18, 11.13]
bus_controller_chip = [2.27, 6.68]
cpu = [21.81, 44.54]
speicherchips = [4.54, 44.54]
ea_controller = [4.54, 44.54, True]


counter = 1
for x in [signal_processor, telefon_chip, interpreter_chip,
          drucker_schalter, fax_signal_chip, verstaerker,
          sprach_chip, bus_controller_chip, cpu, speicherchips,
          ea_controller]:
    plt.scatter(x[0], x[1], color='black')
    if len(x) == 2:
        plt.text(x[0] + 1, x[1] + 1, f'K{counter}')
    else:
        plt.text(x[0] - 2, x[1] - 3, f'K{counter}')
    counter = counter + 1

plt.plot(X, Y)
plt.plot(X, Y_1)
plt.plot(X, Y_2)



plt.xlabel('Relativer Kostenanteil in %')
plt.ylabel('Nutzenanteil in %')
plt.savefig(f'design.png')
plt.show()

