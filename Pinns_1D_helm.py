"""
Physics-Informed Neural Networks (PINNs) for 1D Helmholtz Equation

This module implements PINNs to solve the 1D Helmholtz equation with Dirichlet
boundary conditions.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple


# =============================================================================
# Configuration Constants
# =============================================================================

WAVE_NUMBERS = [2]  # Wave numbers to test
NETWORK_LAYERS = [50, 100, 100, 50]
ACTIVATION_FUNCTION = 'tanh'
LEARNING_RATE = 0.001
EPOCHS = 10000
NUM_POINTS = 100


# =============================================================================
# Model Architecture
# =============================================================================

def create_pinn_model(layers: List[int], activation: str) -> tf.keras.Model:
    """
    Create a feedforward neural network for 1D PINN problems.
    
    Args:
        layers: List of hidden layer sizes
        activation: Activation function name
        
    Returns:
        Keras Sequential model
    """
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(1,)),
        *[tf.keras.layers.Dense(layer, activation=activation) for layer in layers],
        tf.keras.layers.Dense(1, activation=None)
    ])
    return model


# =============================================================================
# Boundary Conditions
# =============================================================================

def apply_dirichlet_boundary_conditions(u: tf.Tensor, x: tf.Tensor) -> tf.Tensor:
    """
    Apply Dirichlet boundary conditions for the 1D Helmholtz problem.
    
    Boundary conditions:
        u(0) = 1
        du/dx(1) = 0 (Neumann)
    
    Args:
        u: Predicted solution values
        x: Spatial coordinates
        
    Returns:
        Sum of squared boundary condition errors
    """
    bc_left = u[0] - 1  # Dirichlet at x=0
    h = x[1] - x[0]
    bc_right = (u[-1] - u[-2]) / h  # Neumann at x=1
    
    return bc_left**2 + bc_right**2


# =============================================================================
# Loss Functions
# =============================================================================

def pinn_loss(model: tf.keras.Model, x: tf.Tensor, k: float) -> tf.Tensor:
    """
    Compute the Physics-Informed loss for the 1D Helmholtz equation.
    
    The loss combines:
        1. PDE residual: u_xx + k²u = 0
        2. Boundary condition violations
    
    Args:
        model: Neural network model
        x: Spatial coordinates tensor
        k: Wave number
        
    Returns:
        Total loss value
    """
    with tf.GradientTape() as tape1:
        tape1.watch(x)
        u = model(x)
        
        with tf.GradientTape() as tape2:
            tape2.watch(x)
            u = model(x)
        
        u_x = tape2.gradient(u, x)
    
    u_xx = tape1.gradient(u_x, x)
    
    # PDE residual
    pde_residual = u_xx + k**2 * u
    
    # Boundary conditions loss
    bc_loss = apply_dirichlet_boundary_conditions(u, x)
    
    return tf.reduce_mean(tf.square(pde_residual)) + bc_loss


# =============================================================================
# Analytical Solution
# =============================================================================

def analytical_solution_1d(x: np.ndarray, k: float) -> np.ndarray:
    """
    Compute the analytical solution for the 1D Helmholtz equation.
    
    Solution: u(x) = cos(kx) + tan(k)sin(kx)
    
    Args:
        x: Spatial coordinates
        k: Wave number
        
    Returns:
        Analytical solution values
    """
    return np.cos(k * x) + np.tan(k) * np.sin(k * x)


# =============================================================================
# Error Metrics
# =============================================================================

def compute_error_metrics(u_pred: np.ndarray, 
                          u_analytical: np.ndarray) -> Tuple[float, float]:
    """
    Compute MSE and MAE between predicted and analytical solutions.
    
    Args:
        u_pred: Predicted solution
        u_analytical: Analytical solution
        
    Returns:
        Tuple of (MSE, MAE)
    """
    u_pred_tf = tf.convert_to_tensor(u_pred, dtype=tf.float32)
    u_analytical_tf = tf.convert_to_tensor(u_analytical, dtype=tf.float32)
    
    mse = tf.reduce_mean(tf.square(u_pred_tf - u_analytical_tf)).numpy()
    mae = tf.reduce_mean(tf.abs(u_pred_tf - u_analytical_tf)).numpy()
    
    return mse, mae


# =============================================================================
# Visualization Functions
# =============================================================================

def plot_training_history(history: tf.keras.callbacks.History, k: float) -> None:
    """Plot training loss over epochs."""
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['loss'])
    plt.title(f'Model Training Loss for k={k}')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_solution_comparison(x: np.ndarray, u_pred: np.ndarray, 
                             u_analytical: np.ndarray, k: float) -> None:
    """
    Plot predicted vs analytical solution.
    
    Args:
        x: Spatial coordinates
        u_pred: Predicted solution
        u_analytical: Analytical solution
        k: Wave number
    """
    plt.figure(figsize=(10, 6))
    plt.plot(x, u_pred, label='Predicted Solution (PINN)')
    plt.plot(x, u_analytical, '--', label='Analytical Solution')
    plt.title(f'Comparison: PINN vs Analytical (k={k})')
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_residuals(x: np.ndarray, residuals: np.ndarray, k: float) -> None:
    """
    Plot residuals (predicted - analytical).
    
    Args:
        x: Spatial coordinates
        residuals: Difference between predicted and analytical
        k: Wave number
    """
    plt.figure(figsize=(10, 4))
    plt.plot(x, residuals, label='Residuals')
    plt.title(f'Residuals (Predicted - Analytical) for k={k}')
    plt.xlabel('x')
    plt.ylabel('Residual')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


# =============================================================================
# Main Execution
# =============================================================================

def train_and_evaluate(k: float) -> None:
    """
    Train a PINN model for a given wave number and evaluate results.
    
    Args:
        k: Wave number for the Helmholtz equation
    """
    print(f"\n{'='*60}")
    print(f"Training model with k = {k}")
    print('='*60)
    
    # Prepare data
    x_values = np.linspace(0, 1, NUM_POINTS).reshape(-1, 1)
    x_tf = tf.convert_to_tensor(x_values, dtype=tf.float32)
    
    # Create and compile model
    model = create_pinn_model(NETWORK_LAYERS, ACTIVATION_FUNCTION)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss=lambda y_true, u_pred: pinn_loss(model, x_tf, k)
    )
    
    # Train model
    history = model.fit(
        x_values, 
        np.zeros_like(x_values), 
        epochs=EPOCHS, 
        verbose=1
    )
    
    # Get predictions
    u_pred = model.predict(x_values).flatten()
    
    # Get analytical solution
    u_analytical = analytical_solution_1d(x_values.flatten(), k)
    
    # Calculate residuals
    residuals = u_pred - u_analytical
    
    # Compute error metrics
    mse, mae = compute_error_metrics(u_pred, u_analytical)
    print(f"\nMean Squared Error (MSE): {mse}")
    print(f"Mean Absolute Error (MAE): {mae}")
    
    # Visualizations
    plot_training_history(history, k)
    plot_residuals(x_values.flatten(), residuals, k)
    plot_solution_comparison(x_values.flatten(), u_pred, u_analytical, k)


def main():
    """Main function to run PINN training for all wave numbers."""
    for k in WAVE_NUMBERS:
        train_and_evaluate(k)


if __name__ == "__main__":
    main()
