## Simple Focal Loss. 
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# "The employee receives a monthly ..." -> next token: salary
GAMMA = 2
probabilities = np.linspace(0.10, 0.95, 30)
x = np.linspace(0.02, 0.999, 300)

# Cross-Entropy and Focal Loss for the correct token
ce_curve = -np.log(x)
focal_curve = -((1 - x) ** GAMMA) * np.log(x)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
fig.subplots_adjust(top=0.80, bottom=0.16, wspace=0.30)


def animate(i):
    p = probabilities[i]
    ce_loss = -np.log(p)
    focal_loss = -((1 - p) ** GAMMA) * np.log(p)

    ax1.clear()
    ax1.bar(["salary", "other"], [p, 1 - p])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Probability")
    ax1.set_title("Prediction")

    ax2.clear()
    ax2.plot(x, ce_curve, label="Cross-Entropy")
    ax2.plot(x, focal_curve, label=f"Focal Loss (gamma = {GAMMA})")
    ax2.scatter(p, ce_loss, s=75)
    ax2.scatter(p, focal_loss, s=75)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 5)
    ax2.set_xlabel("Probability of correct token")
    ax2.set_ylabel("Loss")
    ax2.set_title("Loss comparison")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "Focal Loss: focus less on easy predictions\n"
        f"p(salary) = {p:.0%}  |  CE = {ce_loss:.3f}  |  Focal = {focal_loss:.3f}",
        fontsize=12,
    )


animation = FuncAnimation(fig, animate, frames=len(probabilities), interval=250)
output_dir = Path(__file__).resolve().parent
animation.save(output_dir / "focal_loss_simpulation.gif", writer=PillowWriter(fps=4))

animate(0)  # Save the first frame as a PNG preview
fig.savefig(output_dir / "focal_loss_fixed_preview.png", dpi=150)
print("Created focal_loss_simpulation.gif")
# plt.show()
