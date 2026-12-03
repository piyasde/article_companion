import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path

# The expected next token is "salary"
words = ["salary", "payment", "bonus"]
weight = 3                           # Example - 3x penalty
probabilities = np.linspace(0.10, 0.95, 24)

# Regular CE and weighted CE over possible correct-token probabilities
x = np.linspace(0.05, 0.99, 200)
regular_curve = -np.log(x)
weighted_curve = -weight * np.log(x)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
fig.subplots_adjust(top=0.78, bottom=0.17, wspace=0.32)

bars = ax1.bar(words, [0.1, 0.45, 0.45])
ax1.set_ylim(0, 1.05)
ax1.set_ylabel("Predicted probability")
ax1.set_title("Next-token prediction")

ax2.plot(x, regular_curve, label="Normal CE (weight = 1)")
ax2.plot(x, weighted_curve, label="Weighted CE (weight = 3)")
normal_dot, = ax2.plot([], [], "o")
weighted_dot, = ax2.plot([], [], "o")
ax2.set_xlim(0.05, 1.0)
ax2.set_ylim(0, 9.5)
ax2.set_xlabel("Probability of correct token")
ax2.set_ylabel("Loss")
ax2.set_title("Penalty for the same prediction")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.25)

info = fig.text(0.5, 0.86, "", ha="center", fontsize=11)
fig.suptitle("Weighted Cross-Entropy - More penalty for important errors", fontsize=13)

def animate(frame):
    p = probabilities[frame]
    # Split the remaining probability equally between the other two tokens
    values = [p, (1-p)/2, (1-p)/2]
    for bar, value in zip(bars, values):
        bar.set_height(value)

    normal_loss = -np.log(p)
    important_loss = -weight * np.log(p)
    normal_dot.set_data([p], [normal_loss])
    weighted_dot.set_data([p], [important_loss])
    info.set_text(
        f"Salary: {p:.0%}  |  Normal loss: {normal_loss:.3f}"
        f"  |  Important example (w=3): {important_loss:.3f}"
    )
    return (*bars, normal_dot, weighted_dot, info)

animation = FuncAnimation(
    fig, animate, frames=len(probabilities), interval=250, repeat=True
)
gif_path = Path(__file__).with_name("weighted_cross_entropy.gif")
animation.save(gif_path, writer=PillowWriter(fps=4))

# Save a still image as a preview.
animate(10)
fig.savefig(Path(__file__).with_name("weighted_cross_entropy_preview.png"),
            dpi=160, bbox_inches="tight")
plt.close(fig)
print("Created:", gif_path)
