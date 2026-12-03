## Visual Cross-Entropy. 
## Run: pip install numpy matplotlib pillow
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Correct next token is "salary".
probabilities = np.linspace(0.10, 0.95, 19)
losses = -np.log(probabilities)     # Cross-Entropy - L = -ln(p_correct). Here Nuumpy function np.log is used 

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
fig.subplots_adjust(top=0.80, bottom=0.18, wspace=0.32)
fig.suptitle('Cross-Entropy - Change of wrongness of Prediction', fontsize=15, weight='bold')

# Left: probability assigned to the expected token.
bars = ax1.bar(['salary\n(correct token)', 'other\ntokens'], [0.1, 0.9])
ax1.set_ylim(0, 1.05)
ax1.set_ylabel('Predicted probability')
ax1.set_title('Next-token prediction')
ax1.grid(axis='y', alpha=0.2)
ax1.set_axisbelow(True)

# Right: shape of the Cross-Entropy function.
x = np.linspace(0.02, 1.0, 400)
ax2.plot(x, -np.log(x), linewidth=2.5, label='Loss = -ln(p)')
point, = ax2.plot([], [], 'o', markersize=11)
ax2.set_xlim(0, 1.02)
ax2.set_ylim(0, 4.0)
ax2.set_xlabel('Probability of correct token (p)')
ax2.set_ylabel('Cross-Entropy loss')
ax2.set_title('Loss decreases as p increases')
ax2.grid(alpha=0.25)
ax2.legend(loc='upper right')

readout = fig.text(0.5, 0.06, '', ha='center', fontsize=12)
labels = [ax1.text(i, 0, '', ha='center', va='bottom', fontsize=11) for i in range(2)]

def update(frame):
    i = min(frame, len(probabilities) - 1)  # final-frame hold
    p, loss = probabilities[i], losses[i]
    for bar, value, label in zip(bars, [p, 1-p], labels):
        bar.set_height(value)
        label.set_position((bar.get_x() + bar.get_width()/2, value + .03))
        label.set_text(f'{value:.0%}')
    point.set_data([p], [loss])
    readout.set_text(f'P(salary) = {p:.0%}      Cross-Entropy = -ln({p:.2f}) = {loss:.3f}')
    return [*bars, point, readout, *labels]

animation = FuncAnimation(fig, update, frames=len(probabilities) + 5,
                          interval=250, blit=False, repeat=True)
animation.save('cross_entropy.gif', writer=PillowWriter(fps=4), dpi=110)
update(len(probabilities) - 1)
fig.savefig('cross_entropy.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("Done")


Function of Probability and Logarithm Score