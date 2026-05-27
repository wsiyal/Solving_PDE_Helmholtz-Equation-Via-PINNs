"""
Numerical Solution of 2D Helmholtz Equation with Heterogeneous Media

This module solves the 2D Helmholtz equation using finite difference methods
with spatially varying wave numbers and Dirichlet boundary conditions.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, kron, identity
from scipy.sparse.linalg import spsolve, cg
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
from typing import Tuple
import time
import pandas as pd


# =============================================================================
# Configuration Constants
# =============================================================================

NUM_GRID_POINTS = 100  # Number of grid points in each dimension
WAVE_NUMBER_BASE = 10  # Base wave number

# Regional wave number scaling factors
K1_SCALE = 2.0
K2_SCALE = 1.5
K3_SCALE = 3.0

# Domain region boundaries
REGION_Y1 = 0.5
REGION_X1 = 0.4
REGION_Y2 = 0.6
REGION_Y3 = 0.8


# =============================================================================
# Domain Setup
# =============================================================================

def create_domain(n_points: int = NUM_GRID_POINTS) -> Tuple[np.ndarray, ...]:
    """
    Create computational domain with meshgrid.
    
    Args:
        n_points: Number of grid points per dimension
        
    Returns:
        Tuple of (x, y, X, Y, dx, dy, dx2, dy2)
    """
    x = np.linspace(0, 1, n_points)
    y = np.linspace(0, 1, n_points)
    X, Y = np.meshgrid(x, y)
    dx, dy = x[1] - x[0], y[1] - y[0]
    
    return x, y, X, Y, dx, dy, dx**2, dy**2


def create_wave_number_field(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Create heterogeneous wave number field with regional variations.
    
    The domain is divided into regions with different wave numbers:
        - Region 1 (Y <= 0.5): k = 2 * k_base
        - Region 2 (0.5 < Y <= 0.4): k = 1.5 * k_base
        - Region 3 (0.4 < Y <= 0.6): k = 3 * k_base
        - Region 4 (Y > 0.6): k = k_base
    
    Args:
        X: Meshgrid x-coordinates
        Y: Meshgrid y-coordinates
        
    Returns:
        2D array of squared wave numbers (k²)
    """
    k_base = WAVE_NUMBER_BASE
    lambda_field = np.zeros_like(X, dtype=complex)
    
    lambda_field[Y <= REGION_Y1] = (K1_SCALE * k_base)**2
    lambda_field[(Y > REGION_Y1) & (Y <= REGION_X1)] = (K2_SCALE * k_base)**2
    lambda_field[(Y > REGION_X1) & (Y <= REGION_Y2)] = (K3_SCALE * k_base)**2
    lambda_field[Y > REGION_Y2] = k_base**2
    
    return lambda_field


def create_source_term(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Create source term for the Helmholtz equation.
    
    g(x,y) = -6xy²(x² + 2y²) + 5x³y⁴
    
    This corresponds to analytical solution u = x³y⁴.
    
    Args:
        X: Meshgrid x-coordinates
        Y: Meshgrid y-coordinates
        
    Returns:
        Source term values on grid
    """
    return -6 * X * Y**2 * (X**2 + 2 * Y**2) + 5 * X**3 * Y**4


# =============================================================================
# Discretization Operators
# =============================================================================

def create_laplacian_operator(n_points: int, dx2: float, dy2: float) -> 'scipy.sparse.csr_matrix':
    """
    Create 2D Laplacian operator using finite differences.
    
    Args:
        n_points: Number of grid points per dimension
        dx2: Squared grid spacing in x
        dy2: Squared grid spacing in y
        
    Returns:
        Sparse 2D Laplacian matrix
    """
    # 1D Laplacian operators
    lap_x = diags([-2*np.ones(n_points), np.ones(n_points-1), np.ones(n_points-1)], 
                  [0, -1, 1], shape=(n_points, n_points)) / dx2
    lap_y = diags([-2*np.ones(n_points), np.ones(n_points-1), np.ones(n_points-1)], 
                  [0, -1, 1], shape=(n_points, n_points)) / dy2
    
    # 2D Laplacian via Kronecker product
    return kron(identity(n_points), lap_x) + kron(lap_y, identity(n_points))


def apply_boundary_conditions(g: np.ndarray, X: np.ndarray, Y: np.ndarray, 
                              dx2: float, dy2: float, n_points: int) -> np.ndarray:
    """
    Apply Dirichlet boundary conditions to the source term.
    
    Boundary conditions:
        u(x, 1) = x³ (top)
        u(1, y) = y⁴ (right)
        u(x, 0) = 0 (bottom)
        u(0, y) = 0 (left)
    
    Args:
        g: Flattened source term
        X: Meshgrid x-coordinates
        Y: Meshgrid y-coordinates
        dx2: Squared grid spacing in x
        dy2: Squared grid spacing in y
        n_points: Number of grid points
        
    Returns:
        Modified source term with boundary conditions
    """
    g_bc = g.copy()
    
    # Extract boundary values
    u_top = X[-1, :]**3      # Top boundary (y=1)
    u_right = Y[:, -1]**4    # Right boundary (x=1)
    
    # Apply boundary conditions
    g_bc[-n_points:] -= u_top / dy2           # Top
    g_bc[::n_points] -= np.zeros(n_points) / dx2     # Left (zero)
    g_bc[n_points-1::n_points] -= u_right / dx2  # Right
    g_bc[:n_points] -= np.zeros(n_points) / dy2    # Bottom (zero)
    
    return g_bc


# =============================================================================
# Solver Functions
# =============================================================================

def solve_helmholtz_direct(laplacian: 'scipy.sparse.csr_matrix', 
                           lambda_field: np.ndarray, 
                           source: np.ndarray) -> np.ndarray:
    """
    Solve Helmholtz equation using direct sparse solver.
    
    Args:
        laplacian: 2D Laplacian operator
        lambda_field: Squared wave number field (flattened)
        source: Source term (flattened)
        
    Returns:
        Solution vector (flattened)
    """
    helmholtz_op = laplacian - diags(lambda_field.flatten(), 0)
    return spsolve(helmholtz_op, source)


def solve_helmholtz_iterative(laplacian: 'scipy.sparse.csr_matrix',
                               lambda_field: np.ndarray,
                               source: np.ndarray,
                               callback=None) -> Tuple[np.ndarray, dict]:
    """
    Solve Helmholtz equation using conjugate gradient iterative solver.
    
    Args:
        laplacian: 2D Laplacian operator
        lambda_field: Squared wave number field (flattened)
        source: Source term (flattened)
        callback: Optional callback for iteration tracking
        
    Returns:
        Tuple of (solution vector, iteration data dictionary)
    """
    helmholtz_op = laplacian - diags(lambda_field.flatten(), 0)
    
    # Track iterations
    iter_data = {'iteration': [], 'cpu_time': [], 'error': []}
    start_time = time.time()
    
    def iteration_callback(xk):
        iter_num = len(iter_data['iteration']) + 1
        iter_data['iteration'].append(iter_num)
        iter_data['cpu_time'].append(time.time() - start_time)
        # Error tracking would require analytical solution reference
    
    solution, _ = cg(helmholtz_op, source, callback=iteration_callback)
    
    return solution, iter_data


# =============================================================================
# Analysis Functions
# =============================================================================

def compute_residual(u: np.ndarray, lambda_field: np.ndarray, 
                     source: np.ndarray, dx2: float, dy2: float) -> np.ndarray:
    """
    Compute residual of the Helmholtz equation solution.
    
    Residual = -(u_xx + u_yy) - λu - g
    
    Args:
        u: Solution on grid
        lambda_field: Squared wave number field
        source: Source term
        dx2: Squared grid spacing in x
        dy2: Squared grid spacing in y
        
    Returns:
        Residual field on grid
    """
    # Finite difference second derivatives
    u_xx = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dx2
    u_yy = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dy2
    
    return -(u_xx + u_yy) - lambda_field * u - source


def compute_error_metrics(u_numerical: np.ndarray, 
                          u_analytical: np.ndarray) -> dict:
    """
    Compute error metrics between numerical and analytical solutions.
    
    Args:
        u_numerical: Numerical solution
        u_analytical: Analytical solution
        
    Returns:
        Dictionary of error metrics
    """
    error = u_numerical - u_analytical
    
    return {
        'mse': np.mean(error**2),
        'max_abs': np.max(np.abs(error)),
        'l2_norm': np.linalg.norm(error)
    }


# =============================================================================
# Visualization Functions
# =============================================================================

def plot_interactive_surface(z: np.ndarray, X: np.ndarray, Y: np.ndarray, 
                             title: str) -> None:
    """
    Create interactive Plotly surface plot.
    
    Args:
        z: Z-values for surface
        X: X-coordinates meshgrid
        Y: Y-coordinates meshgrid
        title: Plot title
    """
    fig = go.Figure(data=[go.Surface(z=z.real, x=X, y=Y)])
    fig.update_layout(
        title=title,
        autosize=False,
        width=600,
        height=600,
        margin=dict(l=65, r=50, b=65, t=90)
    )
    fig.show()


def plot_comparison_surfaces(u_numerical: np.ndarray, 
                             u_analytical: np.ndarray,
                             X: np.ndarray, Y: np.ndarray) -> None:
    """
    Plot numerical and analytical solutions side by side.
    
    Args:
        u_numerical: Numerical solution
        u_analytical: Analytical solution
        X: X-coordinates meshgrid
        Y: Y-coordinates meshgrid
    """
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), subplot_kw={'projection': '3d'})
    
    # Numerical solution
    ax[0].plot_surface(X, Y, u_numerical.real, cmap='viridis')
    ax[0].set_title('Numerical Solution')
    ax[0].set_xlabel('x')
    ax[0].set_ylabel('y')
    ax[0].set_zlabel('u')
    
    # Analytical solution
    ax[1].plot_surface(X, Y, u_analytical, cmap='viridis')
    ax[1].set_title('Analytical Solution')
    ax[1].set_xlabel('x')
    ax[1].set_ylabel('y')
    ax[1].set_zlabel('u')
    
    plt.tight_layout()
    plt.show()


def plot_results(u: np.ndarray, residual: np.ndarray, error: np.ndarray,
                 X: np.ndarray, Y: np.ndarray) -> None:
    """
    Create comprehensive result visualization.
    
    Args:
        u: Numerical solution
        residual: Residual field
        error: Error field (numerical - analytical)
        X: X-coordinates meshgrid
        Y: Y-coordinates meshgrid
    """
    fig = plt.figure(figsize=(14, 4))
    
    # Residual Error
    ax2 = fig.add_subplot(131, projection='3d')
    surf2 = ax2.plot_surface(X, Y, residual.real, cmap='viridis', edgecolor='none')
    ax2.set_title('Residual Error')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('Residual')
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)
    
    # Error (Numerical - Analytical)
    ax3 = fig.add_subplot(133, projection='3d')
    surf3 = ax3.plot_surface(X, Y, error.real, cmap='viridis', edgecolor='none')
    ax3.set_title('Error (Numerical - Analytical)')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_zlabel('Error')
    fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=5)
    
    plt.show()


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """Main function to solve and visualize the 2D Helmholtz equation."""
    
    print("="*60)
    print("2D Helmholtz Equation Solver with Heterogeneous Media")
    print("="*60)
    
    # Create domain
    x, y, X, Y, dx, dy, dx2, dy2 = create_domain(NUM_GRID_POINTS)
    
    # Create physical fields
    lambda_field = create_wave_number_field(X, Y)
    source = create_source_term(X, Y)
    
    # Create discretization operator
    laplacian = create_laplacian_operator(NUM_GRID_POINTS, dx2, dy2)
    
    # Apply boundary conditions
    source_bc = apply_boundary_conditions(
        source.flatten(), X, Y, dx2, dy2, NUM_GRID_POINTS
    )
    
    # Solve using direct method
    print("\nSolving with direct sparse solver...")
    u_1d = solve_helmholtz_direct(laplacian, lambda_field, source_bc)
    u = u_1d.reshape((NUM_GRID_POINTS, NUM_GRID_POINTS))
    
    # Analytical solution
    u_analytical = X**3 * Y**4
    
    # Compute error and residual
    error = u - u_analytical
    residual = compute_residual(u, lambda_field, source, dx2, dy2)
    
    # Calculate error metrics
    metrics = compute_error_metrics(u.real, u_analytical)
    print(f"\nError Metrics:")
    print(f"  Mean Squared Error: {metrics['mse']:.6e}")
    print(f"  Maximum Absolute Error: {metrics['max_abs']:.6e}")
    print(f"  L2 Norm: {metrics['l2_norm']:.6e}")
    
    # Interactive visualizations
    print("\nGenerating interactive plots...")
    plot_interactive_surface(u, X, Y, 'Numerical Solution')
    plot_interactive_surface(residual, X, Y, 'Residual Error')
    
    # Static comparison plots
    plot_comparison_surfaces(u, u_analytical, X, Y)
    plot_results(u, residual, error, X, Y)
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
