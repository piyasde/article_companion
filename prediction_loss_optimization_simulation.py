import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Example: "The employee receives a monthly ..."
words = ["salary", "payment", "bonus"]
target = np.array([1.0, 0.0, 0.0])  # Correct token: salary
logits = np.zeros(3)                # Scores to be learned
learning_rate = 0.5
steps = 25


def softmax(scores):
    values = np.exp(scores - scores.max())
    return values / values.sum()


# Simulate training: Prediction -> Loss -> Optimization
history = []
for step in range(steps + 1):
    probabilities = softmax(logits)                  # 1. Prediction
    loss = -np.log(probabilities[0])                  # 2. Cross-Entropy
    history.append((step, probabilities.copy(), loss))
    logits -= learning_rate * (probabilities - target)  # 3. Gradient descent

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
fig.suptitle("Learning the next token: Prediction -> Loss -> Optimization", fontsize=12)


def draw(frame):
    step, p, loss = history[frame]
    ax1.clear()
    bars = ax1.bar(words, p)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Predicted probability")
    ax1.set_title("1. Prediction (Softmax)")
    for bar, value in zip(bars, p):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.03,
                 f"{value:.0%}", ha="center", fontsize=10)

    ax2.clear()
    ax2.plot([r[0] for r in history[:frame + 1]],
             [r[2] for r in history[:frame + 1]], marker="o", markersize=3)
    ax2.set_xlim(0, steps)
    ax2.set_ylim(0, 1.15)
    ax2.set_xlabel("Optimization updates")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.set_title("2. Loss = -log(P(salary))")
    ax2.grid(alpha=0.25)
    fig.texts[-1].set_text(  # Update explanation line below both charts
        f"Step {step}   |   Loss = {loss:.3f}   |   "
        "3. Optimize: scores -= 0.5 * (probabilities - target)"
    )


explanation = fig.text(0.5, 0.02, "", ha="center", fontsize=10)
fig.subplots_adjust(bottom=0.18, top=0.80, wspace=0.32)
animation = FuncAnimation(fig, draw, frames=len(history), interval=220,
                          repeat=True, blit=False)
animation.save("prediction_loss_optimization.gif",
               writer=PillowWriter(fps=5))
plt.close(fig)

for index in [0, 1, 5, 10, 25]:
    step, p, loss = history[index]
    print(f"Step {step:2d}: P(salary) = {p[0]:.1%}, loss = {loss:.3f}")
