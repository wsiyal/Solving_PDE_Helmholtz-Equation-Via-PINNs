"""
Physics-Informed Neural Networks (PINNs) for 2D Helmholtz Equation

This module implements a realistic PINN solution for the 2D Helmholtz equation 
with heterogeneous wave numbers and Dirichlet boundary conditions.

The Helmholtz equation solved is:
    ∇²u + k²(x,y)u = g(x,y)  in Ω = [0,1] × [0,1]

with boundary conditions:
    u(0, y) = 0, u(x, 0) = 0
    u(1, y) = y⁴, u(x, 1) = x³

Reference:
    Raissi, M., Perdikaris, P., & Karniadakis, G.E. (2019). Physics-informed 
    neural networks: A deep learning framework for solving forward and inverse 
    problems involving nonlinear partial differential equations. Journal of 
    Computational Physics, 378, 686-707.
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Tuple, Dict, Optional
import time


# =============================================================================
# Configuration Constants
# =============================================================================

# Physical parameters
WAVE_NUMBERS = [2.0]  # Base wave number(s) to test
EPSILON_X = 0.5       # x-coordinate of Dirac delta source (if used)
EPSILON_Y = 0.8       # y-coordinate of Dirac delta source (if used)

# Training parameters
EPOCHS = 10000                # Number of training epochs
LEARNING_RATE = 0.001         # Initial learning rate
LEARNING_RATE_DECAY = 0.999   # Learning rate decay per epoch
BATCH_SIZE_COLLOCATION = 5000 # Collocation points per batch
BATCH_SIZE_BOUNDARY = 500     # Boundary points per batch

# Domain discretization
NUM_INTERIOR_POINTS = 10000   # Number of collocation points in domain interior
NUM_BOUNDARY_POINTS = 2000    # Number of boundary points

# Network architecture
NETWORK_LAYERS = [50, 100, 100, 50]  # Hidden layer sizes
ACTIVATION_FUNCTION = 'tanh'          # Activation function
WEIGHT_INITIALIZER = 'glorot_uniform' # Weight initialization

# Loss weighting (can be adapted during training)
LAMBDA_PDE = 1.0      # Weight for PDE residual loss
LAMBDA_BC = 100.0     # Weight for boundary condition loss
LAMBDA_DATA = 0.0     # Weight for data loss (if available)

# Checkpointing and logging
CHECKPOINT_EVERY = 1000  # Save checkpoint every N epochs
LOG_EVERY = 100          # Log progress every N epochs


# =============================================================================
# Model Architecture
# =============================================================================

class PINNModel(tf.keras.Model):
    """
    Custom PINN model with enhanced features for solving PDEs.
    
    This model implements a fully connected deep neural network with:
    - Configurable depth and width
    - Multiple activation function options
    - Proper weight initialization for PINNs
    - Support for adaptive loss weighting
    """
    
    def __init__(self, 
                 hidden_layers: List[int],
                 activation: str = 'tanh',
                 weight_initializer: str = 'glorot_uniform'):
        """
        Initialize the PINN model.
        
        Args:
            hidden_layers: List of hidden layer sizes
            activation: Activation function ('tanh', 'relu', 'sigmoid', 'swish')
            weight_initializer: Weight initialization strategy
        """
        super(PINNModel, self).__init__()
        
        self.hidden_layers = []
        self.activation_fn = self._get_activation(activation)
        
        # Input layer
        self.input_layer = tf.keras.layers.Dense(
            hidden_layers[0], 
            kernel_initializer=weight_initializer,
            bias_initializer='zeros'
        )
        
        # Hidden layers
        for i, units in enumerate(hidden_layers):
            self.hidden_layers.append(
                tf.keras.layers.Dense(
                    units,
                    activation=self.activation_fn,
                    kernel_initializer=weight_initializer,
                    bias_initializer='zeros'
                )
            )
        
        # Output layer (no activation for regression)
        self.output_layer = tf.keras.layers.Dense(
            1,
            kernel_initializer=weight_initializer,
            bias_initializer='zeros'
        )
    
    def _get_activation(self, activation: str):
        """Get activation function by name."""
        activations = {
            'tanh': tf.nn.tanh,
            'relu': tf.nn.relu,
            'sigmoid': tf.nn.sigmoid,
            'swish': tf.nn.swish,
            'gelu': tf.nn.gelu
        }
        return activations.get(activation, tf.nn.tanh)
    
    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """Forward pass through the network."""
        x = self.input_layer(inputs)
        for layer in self.hidden_layers:
            x = layer(x)
        return self.output_layer(x)


def create_pinn_model_2d(layers: List[int], 
                         activation: str = 'tanh',
                         weight_initializer: str = 'glorot_uniform') -> PINNModel:
    """
    Create a feedforward neural network for 2D PINN problems.
    
    Args:
        layers: List of hidden layer sizes
        activation: Activation function name
        weight_initializer: Weight initialization strategy
        
    Returns:
        Custom PINN model instance
    """
    return PINNModel(
        hidden_layers=layers,
        activation=activation,
        weight_initializer=weight_initializer
    )


# =============================================================================
# Boundary Conditions
# =============================================================================

def apply_2d_boundary_conditions(model: PINNModel, 
                                  x: np.ndarray, 
                                  y: np.ndarray) -> tf.Tensor:
    """
    Apply Dirichlet boundary conditions for the 2D Helmholtz problem.
    
    Boundary conditions:
        u(0, y) = 0
        u(x, 0) = 0
        u(1, y) = y^4
        u(x, 1) = x^3
    
    Args:
        model: Trained neural network model
        x: 1D array of x coordinates
        y: 1D array of y coordinates
        
    Returns:
        Sum of squared boundary condition errors
    """
    # Create boundary points
    n_points = len(x)
    
    # Left boundary: x=0, y in [0,1]
    x_left = np.zeros((n_points, 1))
    y_left = y.reshape(-1, 1)
    xy_left = np.concatenate([x_left, y_left], axis=1).astype(np.float32)
    u_left = model(tf.constant(xy_left))
    bc_left = u_left - 0.0  # u(0, y) = 0
    
    # Bottom boundary: y=0, x in [0,1]
    x_bottom = x.reshape(-1, 1)
    y_bottom = np.zeros((n_points, 1))
    xy_bottom = np.concatenate([x_bottom, y_bottom], axis=1).astype(np.float32)
    u_bottom = model(tf.constant(xy_bottom))
    bc_bottom = u_bottom - 0.0  # u(x, 0) = 0
    
    # Right boundary: x=1, y in [0,1]
    x_right = np.ones((n_points, 1))
    y_right = y.reshape(-1, 1)
    xy_right = np.concatenate([x_right, y_right], axis=1).astype(np.float32)
    u_right = model(tf.constant(xy_right))
    bc_right = u_right - y_right**4  # u(1, y) = y^4
    
    # Top boundary: y=1, x in [0,1]
    x_top = x.reshape(-1, 1)
    y_top = np.ones((n_points, 1))
    xy_top = np.concatenate([x_top, y_top], axis=1).astype(np.float32)
    u_top = model(tf.constant(xy_top))
    bc_top = u_top - x_top**3  # u(x, 1) = x^3
    
    # Compute mean squared error for all boundaries
    bc_loss = (tf.reduce_mean(tf.square(bc_left)) + 
               tf.reduce_mean(tf.square(bc_bottom)) +
               tf.reduce_mean(tf.square(bc_right)) + 
               tf.reduce_mean(tf.square(bc_top)))
    
    return bc_loss


def sample_boundary_points(num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample points on the boundary of the domain.
    
    Args:
        num_points: Total number of boundary points to sample
        
    Returns:
        Tuple of (x_coords, y_coords) arrays
    """
    points_per_side = num_points // 4
    
    # Left boundary (x=0)
    y_left = np.linspace(0, 1, points_per_side)
    x_left = np.zeros(points_per_side)
    
    # Right boundary (x=1)
    y_right = np.linspace(0, 1, points_per_side)
    x_right = np.ones(points_per_side)
    
    # Bottom boundary (y=0)
    x_bottom = np.linspace(0, 1, points_per_side)
    y_bottom = np.zeros(points_per_side)
    
    # Top boundary (y=1)
    x_top = np.linspace(0, 1, points_per_side)
    y_top = np.ones(points_per_side)
    
    # Combine all boundary points
    x_all = np.concatenate([x_left, x_right, x_bottom, x_top])
    y_all = np.concatenate([y_left, y_right, y_bottom, y_top])
    
    return x_all, y_all


# =============================================================================
# Wave Number Heterogeneity
# =============================================================================

def wave_number_field(X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
    """
    Define spatially varying wave number field for heterogeneous media.
    
    The domain is divided into three regions with different wave numbers:
        - Region 1 (y < 0.5, x < 0.4): k = 2.0
        - Region 2 (y < 0.5, x >= 0.4): k = 1.5
        - Region 3 (y >= 0.5): k = 3.0
    
    This models a composite material with different wave propagation speeds.
    
    Args:
        X: Tensor of x coordinates
        Y: Tensor of y coordinates
        
    Returns:
        Tensor of wave number values
    """
    k1 = tf.constant(2.0, dtype=tf.float32)
    k2 = tf.constant(1.5, dtype=tf.float32)
    k3 = tf.constant(3.0, dtype=tf.float32)

    return tf.where(Y < 0.5, 
                    tf.where(X < 0.4, k1, k2), 
                    k3)


def smooth_wave_number_field(X: tf.Tensor, Y: tf.Tensor, 
                             transition_width: float = 0.05) -> tf.Tensor:
    """
    Define a smooth wave number field with continuous transitions.
    
    Uses sigmoid-based smoothing to avoid discontinuities in the wave number
    field, which can improve PINN training stability.
    
    Args:
        X: Tensor of x coordinates
        Y: Tensor of y coordinates
        transition_width: Width of the transition region
        
    Returns:
        Tensor of smoothly varying wave number values
    """
    k1 = tf.constant(2.0, dtype=tf.float32)
    k2 = tf.constant(1.5, dtype=tf.float32)
    k3 = tf.constant(3.0, dtype=tf.float32)
    
    # Smooth step function using sigmoid
    def smooth_step(x, center, width):
        return tf.sigmoid((x - center) / width)
    
    # Transition in y-direction at y=0.5
    alpha_y = smooth_step(Y, 0.5, transition_width)
    
    # Transition in x-direction at x=0.4 (only for y < 0.5)
    alpha_x = smooth_step(X, 0.4, transition_width)
    
    # Blend wave numbers smoothly
    k_lower = (1 - alpha_x) * k1 + alpha_x * k2
    k_field = (1 - alpha_y) * k_lower + alpha_y * k3
    
    return k_field


# =============================================================================
# Loss Functions
# =============================================================================

def helmholtz_source_term(X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
    """
    Compute the source term g(x, y) for the Helmholtz equation.
    
    For the analytical solution u = x³y⁴, the source term is:
    g(x,y) = -6xy²(x² + 2y²) + 5x³y⁴
    
    This is derived from substituting u into the Helmholtz equation:
    ∇²u + k²u = g
    
    Args:
        X: Tensor of x coordinates
        Y: Tensor of y coordinates
        
    Returns:
        Source term values
    """
    return -6 * X * Y**2 * (X**2 + 2 * Y**2) + 5 * X**3 * Y**4


def compute_gradients(xy: tf.Tensor, model: PINNModel) -> Tuple[tf.Tensor, ...]:
    """
    Compute first and second order derivatives using automatic differentiation.
    
    Uses nested GradientTapes to compute higher-order derivatives required
    for the Laplacian operator in the Helmholtz equation.
    
    Args:
        xy: Concatenated (x, y) coordinate tensor of shape (N, 2)
        model: PINN model instance
        
    Returns:
        Tuple of (u_xx, u_yy) second derivatives
    """
    with tf.GradientTape(persistent=True) as tape1:
        tape1.watch(xy)
        u = model(xy)
        
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(xy)
            u = model(xy)
        
        u_x = tape2.gradient(u, xy)[:, 0]
        u_y = tape2.gradient(u, xy)[:, 1]
    
    u_xx = tape1.gradient(u_x, xy)[:, 0]
    u_yy = tape1.gradient(u_y, xy)[:, 1]
    
    return u_xx, u_yy


class PINNLoss(tf.keras.losses.Loss):
    """
    Custom loss class for PINNs with adaptive weighting.
    
    This class implements the physics-informed loss function that combines:
    - PDE residual loss (Helmholtz equation)
    - Boundary condition loss
    - Optional data loss (if measurements are available)
    """
    
    def __init__(self, model: PINNModel, 
                 x_interior: np.ndarray, 
                 y_interior: np.ndarray,
                 lambda_pde: float = LAMBDA_PDE,
                 lambda_bc: float = LAMBDA_BC,
                 use_smooth_k: bool = False):
        """
        Initialize the PINN loss function.
        
        Args:
            model: PINN model instance
            x_interior: Interior collocation points (x-coordinates)
            y_interior: Interior collocation points (y-coordinates)
            lambda_pde: Weight for PDE residual loss
            lambda_bc: Weight for boundary condition loss
            use_smooth_k: Whether to use smooth wave number field
        """
        super().__init__()
        self.model = model
        self.x_interior = tf.constant(x_interior, dtype=tf.float32)
        self.y_interior = tf.constant(y_interior, dtype=tf.float32)
        self.lambda_pde = lambda_pde
        self.lambda_bc = lambda_bc
        self.use_smooth_k = use_smooth_k
    
    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Compute the total PINN loss.
        
        Args:
            y_true: Dummy placeholder (not used in unsupervised PINN)
            y_pred: Model predictions (not directly used)
            
        Returns:
            Total weighted loss
        """
        # Sample collocation points
        idx = tf.random.uniform(
            shape=[], 
            minval=0, 
            maxval=tf.shape(self.x_interior)[0], 
            dtype=tf.int32
        )
        idx = tf.minimum(idx + BATCH_SIZE_COLLOCATION, tf.shape(self.x_interior)[0])
        x_batch = self.x_interior[:idx]
        y_batch = self.y_interior[:idx]
        
        # Compute PDE loss
        pde_loss = compute_pde_loss(
            self.model, x_batch, y_batch, self.use_smooth_k
        )
        
        # Compute boundary loss
        x_bc, y_bc = sample_boundary_points(BATCH_SIZE_BOUNDARY)
        bc_loss = apply_2d_boundary_conditions(self.model, x_bc, y_bc)
        
        # Total loss with weighting
        return self.lambda_pde * pde_loss + self.lambda_bc * bc_loss


def compute_pde_loss(model: PINNModel, 
                     x: np.ndarray, 
                     y: np.ndarray,
                     use_smooth_k: bool = False) -> tf.Tensor:
    """
    Compute the PDE residual loss for the Helmholtz equation.
    
    The Helmholtz equation residual is:
    R = -(u_xx + u_yy) - k²(x,y)u - g(x,y)
    
    Args:
        model: PINN model
        x: x-coordinates of collocation points
        y: y-coordinates of collocation points
        use_smooth_k: Whether to use smooth wave number field
        
    Returns:
        Mean squared PDE residual
    """
    x_tf = tf.cast(x, dtype=tf.float32)
    y_tf = tf.cast(y, dtype=tf.float32)

    # Create collocation points
    if len(x_tf.shape) == 1:
        X, Y = tf.meshgrid(x_tf, y_tf)
        X = tf.reshape(X, [-1, 1])
        Y = tf.reshape(Y, [-1, 1])
    else:
        X = tf.reshape(x_tf, [-1, 1])
        Y = tf.reshape(y_tf, [-1, 1])
    
    xy = tf.concat([X, Y], axis=1)

    # Compute second derivatives
    u_xx, u_yy = compute_gradients(xy, model)

    # Evaluate source term and wave number
    g = helmholtz_source_term(X, Y)
    
    if use_smooth_k:
        k_field = smooth_wave_number_field(X, Y)
    else:
        k_field = wave_number_field(X, Y)

    # PDE residual (Helmholtz equation)
    pde_residual = -(u_xx + u_yy) - k_field**2 * model(xy) - g

    return tf.reduce_mean(tf.square(pde_residual))


def pinn_loss_2d(model: PINNModel, 
                 x: np.ndarray, 
                 y: np.ndarray, 
                 k: float,
                 use_smooth_k: bool = False) -> tf.Tensor:
    """
    Compute the Physics-Informed loss for the 2D Helmholtz equation.
    
    The loss combines:
        1. PDE residual: -(u_xx + u_yy) - k²u - g = 0
        2. Boundary condition violations
    
    Args:
        model: PINN model
        x: 1D array of x coordinates
        y: 1D array of y coordinates
        k: Wave number (unused when using heterogeneous field)
        use_smooth_k: Whether to use smooth wave number field
        
    Returns:
        Total loss value
    """
    # PDE loss
    pde_loss = compute_pde_loss(model, x, y, use_smooth_k)
    
    # Boundary conditions loss
    bc_loss = apply_2d_boundary_conditions(model, x, y)

    # Total loss with weighting
    return LAMBDA_PDE * pde_loss + LAMBDA_BC * bc_loss


# =============================================================================
# Analytical Solution
# =============================================================================

def analytical_solution(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute the analytical solution u = x³y⁴.
    
    Args:
        x: Array of x coordinates
        y: Array of y coordinates
        
    Returns:
        Analytical solution values
    """
    return x**3 * y**4


# =============================================================================
# Visualization Functions
# =============================================================================

def plot_training_history(history: tf.keras.callbacks.History) -> None:
    """Plot training loss over epochs."""
    plt.figure(figsize=(6, 4))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Learning Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_solution_comparison(x: np.ndarray, y: np.ndarray, 
                             u_pred: np.ndarray, 
                             u_analytical: np.ndarray) -> None:
    """
    Plot predicted and analytical solutions side by side.
    
    Args:
        x: 1D array of x coordinates
        y: 1D array of y coordinates
        u_pred: Predicted solution on grid
        u_analytical: Analytical solution on grid
    """
    X, Y = np.meshgrid(x, y)
    
    fig = plt.figure(figsize=(12, 5))
    
    # Predicted Solution
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(X, Y, u_pred, cmap='viridis', edgecolor='none')
    ax1.set_title('Predicted Solution (PINN)')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('u(x, y)')
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)
    
    # Analytical Solution
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf2 = ax2.plot_surface(X, Y, u_analytical, cmap='viridis', edgecolor='none')
    ax2.set_title('Analytical Solution')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('u(x, y)')
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)
    
    plt.tight_layout()
    plt.show()


def plot_error(x: np.ndarray, y: np.ndarray, error: np.ndarray) -> None:
    """
    Plot the error between predicted and analytical solutions.
    
    Args:
        x: 1D array of x coordinates
        y: 1D array of y coordinates
        error: Error values on grid
    """
    X, Y = np.meshgrid(x, y)
    
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection='3d')
    error_surf = ax.plot_surface(X, Y, error, cmap='hot', edgecolor='none')
    ax.set_title('Difference: Predicted - Analytical')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('Error')
    fig.colorbar(error_surf, shrink=0.5, aspect=5)
    plt.show()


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
# Main Execution
# =============================================================================

def main():
    """Main function to run the PINN training and evaluation."""
    
    # Data Preparation
    x_values = np.linspace(0, 1, NUM_POINTS).astype(np.float32)
    y_values = np.linspace(0, 1, NUM_POINTS).astype(np.float32)
    
    X, Y = np.meshgrid(x_values, y_values)
    inputs = np.stack([X.ravel(), Y.ravel()], axis=-1).astype(np.float32)
    targets = np.zeros((inputs.shape[0], 1), dtype=np.float32)
    
    # Model Creation and Compilation
    model = create_pinn_model_2d(NETWORK_LAYERS, ACTIVATION_FUNCTION)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=lambda _, u_pred: pinn_loss_2d(model, x_values, y_values, WAVE_NUMBERS[0])
    )
    
    # Training
    print("Training the model...")
    history = model.fit(inputs, targets, epochs=EPOCHS, verbose=1)
    print("Training completed!")
    
    # Plot learning curve
    plot_training_history(history)
    
    # Evaluation
    eval_points = np.stack([X.ravel(), Y.ravel()], axis=-1).astype(np.float32)
    u_pred = model.predict(eval_points).reshape(X.shape)
    u_analytical = analytical_solution(X, Y)
    
    # Visualize results
    plot_solution_comparison(x_values, y_values, u_pred, u_analytical)
    
    # Calculate and plot error
    difference = u_pred - u_analytical
    plot_error(x_values, y_values, difference)
    
    # Compute error metrics
    mse, mae = compute_error_metrics(u_pred, u_analytical)
    print(f"Mean Squared Error (MSE): {mse}")
    print(f"Mean Absolute Error (MAE): {mae}")


if __name__ == "__main__":
    main()
