# Project 7: Learning Rate Scheduling

Welcome to Project 7 of the **100 Projects in 100 Days** journey! In this project, we demonstrate the usage and benefits of a **Learning Rate Scheduler** in TensorFlow 2 to dynamically adapt the learning rate during neural network training for a non-linear regression task.

---

## 🎯 Goal
Compare two identical deep regression MLPs on a quadratic synthetic dataset ($y = x^2 - 3x + 2 + \text{noise}$):
1.  **Model A (Constant Learning Rate)**: Trained with a fixed learning rate of $0.05$.
2.  **Model B (Scheduled Learning Rate)**: Trained using Keras `LearningRateScheduler` callback. The learning rate starts at $0.05$ and decreases by $50\%$ every $20$ epochs.

We verify that scheduling the learning rate allows the optimizer to take large steps early on (fast initial convergence) and smaller steps later (fine-tuning without oscillating or bouncing out of the local minimum).

---

## 📖 Background & Mathematical Formulation

### The Learning Rate Dilemma
The learning rate ($\eta$) is the most critical hyperparameter in training neural networks:
*   **Too large**: The optimizer will overshoot the local minimum and oscillate, causing the loss to jump around or even diverge.
*   **Too small**: The optimizer takes tiny steps, making training extremely slow, or getting stuck in poor local minima/saddle points early on.

### The Solution: Learning Rate Scheduling
A learning rate schedule adjusts $\eta$ during training. A popular method is **Step Decay**, which drops the learning rate by a factor $d$ (e.g. $0.5$) every $S$ epochs:
$$\eta_{\text{epoch}} = \eta_0 \cdot d^{\lfloor \frac{1 + \text{epoch}}{S} \rfloor}$$

During the early epochs, a high learning rate helps the weights shift rapidly. As the model nears convergence, lowering the learning rate reduces weight step sizing, allowing the model to settle precisely into the lowest point of the loss basin.

---

## 🛠️ Implementation Details

*   **Model Structure**: Feedforward MLP ($1 \to 32 \to 32 \to 1$).
*   **Dataset**: 200 synthetic points $x \in [-2, 5]$ with $y = x^2 - 3x + 2 + \mathcal{N}(0, 0.25)$.
*   **Optimizer**: SGD (Stochastic Gradient Descent) with starting learning rate $0.05$.
*   **Loss**: Mean Squared Error (MSE).
*   **Epochs**: 100
*   **Batch Size**: 16

---

## ⚙️ Running the Project

To run this project, execute the Python script from the workspace directory:

```bash
# Navigate to the workspace and execute main.py
python 07_learning_rate_scheduling/main.py
```

### Dependencies
Only standard data tools and TensorFlow are required:
```bash
pip install tensorflow numpy matplotlib
```

---

## 📊 Results & Visualization

A dual-panel plot is saved as `lr_scheduling_results.png`:
1.  **Learning Rate Trajectory**: Visualizes the step-decay drops of the scheduled learning rate over 100 epochs compared to the constant baseline.
2.  **Loss Convergence Comparison**: Plots the training MSE loss curves for both models. A logarithmic scale is used to emphasize detail as the loss gets small.

### Generated Visualization
![Learning Rate Scheduling results comparison](lr_scheduling_results.png)
