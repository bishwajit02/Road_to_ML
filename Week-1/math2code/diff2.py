import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import math

omega = 2

initial_point = 10
e = math.exp(initial_point)
final_point = (initial_point**3) - e

def system(t, Y):
    x, v = Y
    dxdt = v
    dvdt = -(omega**2)*x
    return [dxdt, dvdt]

Y0 = [1, 0]

sol = solve_ivp(system, (initial_point, final_point), Y0, t_eval=np.linspace(initial_point, final_point, 1000))

plt.plot(sol.t, sol.y[0])
plt.xlabel("t")
plt.ylabel("x(t)")
plt.title("Harmonic Oscillator")
plt.grid()
plt.show()