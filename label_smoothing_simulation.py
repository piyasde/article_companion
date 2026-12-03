import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Correct next token: "salary"
words = ["salary", "payment", "bonus"]
epsilon = 0.15
n = len(words)

# Hard target: [1, 0, 0]; smoothed target: [0.90, 0.05, 0.05]
hard_target = np.array([1.0, 0.0, 0.0])
smooth_target = (1 - epsilon) * hard_target + epsilon / n

# Simulate changing probability for "salary" (NOT a training loop)
p_salary = np.linspace(1/3, 0.98, 32)
p_salary = np.sort(np.r_[p_salary, smooth_target[0]])
curve_p = np.linspace(1/3, 0.99, 300)

def losses(p):
    predicted = np.array([p, (1-p)/2, (1-p)/2])
    normal = -np.log(predicted[0])
    smoothed = -np.sum(smooth_target * np.log(predicted))
    return normal, smoothed

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
fig.subplots_adjust(top=0.79, bottom=0.17, wspace=0.29)

pos = np.arange(n)
predicted_bars = ax1.bar(pos - 0.18, [1/3]*3, width=0.36, label="Predicted")
ax1.bar(pos + 0.18, smooth_target, width=0.36, label="Smoothed target")
ax1.set_xticks(pos, words)
ax1.set_ylim(0, 1.04)
ax1.set_ylabel("Probability")
ax1.set_title("Prediction vs training target")
ax1.legend(fontsize=8, loc="upper center")

normal_curve = [losses(p)[0] for p in curve_p]
smooth_curve = [losses(p)[1] for p in curve_p]
ax2.plot(curve_p, normal_curve, label="Ordinary CE")
ax2.plot(curve_p, smooth_curve, label="Label-smoothed CE")
ax2.axvline(smooth_target[0], linestyle=":", linewidth=1.2, label="Smoothed target: 90%")
normal_point, = ax2.plot([], [], "o")
smooth_point, = ax2.plot([], [], "o")
ax2.set_xlim(1/3, 1.0)
ax2.set_ylim(0, 1.3)
ax2.set_xlabel("Predicted probability of 'salary'")
ax2.set_ylabel("Cross-Entropy Loss")
ax2.set_title("How the penalty changes")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.25)

fig.suptitle("Label Smoothing - easing an overconfident target", fontsize=13)
info = fig.text(0.5, 0.865, "", ha="center", fontsize=10.5)

def animate(frame):
    p = p_salary[frame]
    predicted = np.array([p, (1-p)/2, (1-p)/2])
    for bar, value in zip(predicted_bars, predicted):
        bar.set_height(value)
    normal, smoothed = losses(p)
    normal_point.set_data([p], [normal])
    smooth_point.set_data([p], [smoothed])
    info.set_text(
        f"P(salary) = {p:.0%}   |   Ordinary CE = {normal:.3f}"
        f"   |   Smoothed CE = {smoothed:.3f}"
    )
    return (*predicted_bars, normal_point, smooth_point, info)

anim = FuncAnimation(fig, animate, frames=len(p_salary), interval=250, blit=False)
anim.save("label_smoothing_simulation.gif", writer=PillowWriter(fps=4))
animate(np.argmin(np.abs(p_salary-0.9)))
fig.savefig("label_smoothing_preview.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("Created label_smoothing_simulation.gif")
