import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def dydt(t, y):
    x = -3*(y**2)
    return x

t_span =(0, 5)
y0 = [1]
t_eval = np.linspace(0, 5, 200)

sol = solve_ivp(dydt, t_span, y0, t_eval=t_eval, method='RK45')

plt.plot(sol.t, sol.y[0])
plt.xlabel("t")
plt.ylabel("y(t)")
plt.title("Solution for dy/dt = -3y^2")
plt.grid()
plt.show()