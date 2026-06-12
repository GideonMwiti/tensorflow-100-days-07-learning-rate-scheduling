import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. Define the Step-Decay Learning Rate Function
def lr_step_decay(epoch, lr):
    # Initial learning rate: 0.05
    # Drop factor: 0.5 (decreases by 50%)
    # Drop frequency: every 20 epochs
    initial_lr = 0.05
    drop_rate = 0.5
    epochs_drop = 20.0
    return initial_lr * (drop_rate ** np.floor((1 + epoch) / epochs_drop))

# 2. Build the Neural Network Model
def build_regression_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    return model

def main():
    print("====================================================")
    print("Project 7: Learning Rate Scheduling")
    print("Goal: Compare Constant Learning Rate vs. Step-Decay Schedule")
    print("====================================================\n")

    # 3. Generate non-linear synthetic regression data: y = x^2 - 3x + 2 + noise
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # 200 samples in range [-2, 5]
    X = np.random.uniform(-2, 5, 200).astype(np.float32)
    noise = np.random.normal(0, 0.25, 200).astype(np.float32)
    Y = (X ** 2) - 3.0 * X + 2.0 + noise

    print(f"Generated {len(X)} synthetic points in range [-2.0, 5.0].")
    print("True function: y = x^2 - 3x + 2\n")

    # Instantiate two models
    model_constant = build_regression_model()
    model_scheduled = build_regression_model()

    # 4. Compile Models
    # Optimizer: SGD (highlights sensitivity to learning rates)
    optimizer_const = tf.keras.optimizers.SGD(learning_rate=0.05)
    optimizer_sched = tf.keras.optimizers.SGD(learning_rate=0.05)

    model_constant.compile(optimizer=optimizer_const, loss='mse')
    model_scheduled.compile(optimizer=optimizer_sched, loss='mse')

    # Custom callbacks to log progress
    class ProgressCallback(tf.keras.callbacks.Callback):
        def __init__(self, name):
            super().__init__()
            self.name = name
            
        def on_epoch_end(self, epoch, logs=None):
            epoch_num = epoch + 1
            if epoch_num % 25 == 0 or epoch_num == 1:
                lr = self.model.optimizer.learning_rate
                # Handle tracking tensor or float variable
                if hasattr(lr, 'numpy'):
                    lr_val = lr.numpy()
                else:
                    lr_val = lr
                print(f"[{self.name}] Epoch {epoch_num:3d}/100 - Loss (MSE): {logs['loss']:.4f} - LR: {lr_val:.5f}")

    # Custom list and callback to track learning rate across Keras versions
    lr_history = []
    class RecordLRCallback(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            lr = self.model.optimizer.learning_rate
            if hasattr(lr, 'numpy'):
                lr_val = float(lr.numpy())
            else:
                lr_val = float(lr)
            lr_history.append(lr_val)

    # Set up the learning rate scheduler callback
    lr_scheduler_callback = tf.keras.callbacks.LearningRateScheduler(lr_step_decay, verbose=0)

    # 5. Train Model with CONSTANT Learning Rate
    print("Training Model WITH CONSTANT LEARNING RATE (lr = 0.05)...")
    history_constant = model_constant.fit(
        X, Y,
        epochs=100,
        batch_size=16,
        verbose=0,
        callbacks=[ProgressCallback("Constant LR")]
    )
    print("")

    # 6. Train Model with SCHEDULED Learning Rate
    print("Training Model WITH SCHEDULED LEARNING RATE (decaying step)...")
    history_scheduled = model_scheduled.fit(
        X, Y,
        epochs=100,
        batch_size=16,
        verbose=0,
        callbacks=[ProgressCallback("Scheduled LR"), lr_scheduler_callback, RecordLRCallback()]
    )
    print("Training completed.\n")

    # Evaluate final models
    loss_const = model_constant.evaluate(X, Y, verbose=0)
    loss_sched = model_scheduled.evaluate(X, Y, verbose=0)
    print("--- Final Model Evaluation ---")
    print(f"Constant LR Model final MSE Loss:  {loss_const:.4f}")
    print(f"Scheduled LR Model final MSE Loss: {loss_sched:.4f}\n")

    # 7. Visualization
    print("Generating training comparison curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Learning Rate Decay Curve
    ax1.plot(lr_history, label='Scheduled LR (Decaying)', color='#1e8e3e', linewidth=2.5)
    ax1.axhline(y=0.05, label='Constant LR (0.05)', color='#d93025', linestyle='--', linewidth=1.5)
    ax1.set_title('Learning Rate Trajectory', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Learning Rate', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=11)

    # Plot 2: Training Loss Curves Comparison
    ax2.plot(history_constant.history['loss'], label='Constant LR (0.05)', color='#d93025', linewidth=2)
    ax2.plot(history_scheduled.history['loss'], label='Scheduled LR (Decay)', color='#1a73e8', linewidth=2.5)
    ax2.set_title('Loss Convergence Comparison', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss (MSE)', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=11)
    ax2.set_yscale('log')  # Log scale highlights detail when loss gets very small

    plt.tight_layout()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'lr_scheduling_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
