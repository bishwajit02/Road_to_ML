import numpy as np
import matplotlib.pyplot as plt
def f(x):
    return x**2

def grad_f(x):
    return 2*x
lr = 0.1          # learning rate
x = 4.0           # initial guess
history = []

for _ in range(30):
    history.append(x)
    x = x - lr * grad_f(x)

    
x_vals = np.linspace(-5, 5, 400)
y_vals = f(x_vals)

plt.plot(x_vals, y_vals)
plt.scatter(history, f(np.array(history)))
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Gradient Descent on f(x) = x²")
plt.grid()
plt.show()
