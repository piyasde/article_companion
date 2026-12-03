import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Example: "The employee receives a monthly ..."
# We want the model to predict "salary".
# z is the trainable score for "salary"; the other two scores stay at 0.

z = 0.0
learning_rate = 0.7
steps = 22

def probability(z):
    return np.exp(z) / (np.exp(z) + 2)  # Softmax over [z, 0, 0]

def loss(z):
    return -np.log(probability(z))      # Cross-Entropy

def gradient(z):
    return probability(z) - 1           # d(loss)/dz

# Train by taking steps in the opposite direction of the gradient.
history = []
for step in range(steps + 1):
    history.append((step, z, probability(z), loss(z), gradient(z)))
    z -= learning_rate * gradient(z)

# Draw the loss and its gradient as functions of z.
x = np.linspace(-0.5, 5, 300)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
fig.subplots_adjust(top=0.75, bottom=0.17, wspace=0.32)

ax1.plot(x, loss(x), label="Cross-Entropy loss")
loss_point, = ax1.plot([], [], "o", markersize=10)
tangent, = ax1.plot([], [], "--", linewidth=2, label="Gradient = slope")
ax1.set(xlim=(-0.5, 5), ylim=(0, 1.65), xlabel="Salary score (z)",
        ylabel="Loss", title="Loss and its slope")
ax1.legend(loc="upper right", fontsize=9)
ax1.grid(alpha=0.2)

ax2.plot(x, gradient(x), label="Gradient dL/dz")
grad_point, = ax2.plot([], [], "o", markersize=10)
ax2.axhline(0, linestyle=":", linewidth=1)
ax2.set(xlim=(-0.5, 5), ylim=(-0.8, 0.08), xlabel="Salary score (z)",
        ylabel="Gradient", title="Direction of weight update")
ax2.grid(alpha=0.2)

fig.suptitle("Loss -> Gradient -> Optimization", fontsize=15)
info = fig.text(0.5, 0.84, "", ha="center", fontsize=10.5)

def animate(frame):
    step, z, p, L, g = history[frame]
    loss_point.set_data([z], [L])
    grad_point.set_data([z], [g])

    # Straight tangent line: its slope is the loss gradient at z.
    local_x = np.linspace(z - 0.40, z + 0.40, 20)
    tangent.set_data(local_x, L + g * (local_x - z))

    info.set_text(f"Step {step}   |   P(salary)={p:.1%}   |   Loss={L:.3f}   |   Gradient={g:+.3f}")
    return loss_point, grad_point, tangent, info

ani = FuncAnimation(fig, animate, frames=len(history), interval=300)
ani.save("loss_gradients_simulation.gif", writer=PillowWriter(fps=4))
animate(12)
fig.savefig("loss_gradients_preview.png", dpi=180, bbox_inches="tight")
plt.close(fig)

for row in [history[i] for i in (0, 1, 5, 10, 22)]:
    print(f"Step {row[0]:2d}: p={row[2]:.3f}, loss={row[3]:.3f}, grad={row[4]:+.3f}")
