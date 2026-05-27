# Physics-Informed Neural Networks (PINNs) for Differential Equations

This project demonstrates the implementation of Physics-Informed Neural Networks (PINNs) using TensorFlow to solve differential equations, specifically focusing on the Helmholtz equation. PINNs incorporate the governing physical laws (e.g., differential equations) into the loss function of a neural network, enabling the network to learn solutions that adhere to these laws.

## Overview

The Helmholtz equation, often encountered in problems of physics and engineering, describes phenomena such as electromagnetic waves, acoustics, and the behavior of quantum mechanical systems. This project provides multiple implementations:

1. **1D Helmholtz with PINNs** (`Pinns_1D_helm.py`): Solves the 1D Helmholtz equation using physics-informed neural networks
2. **2D Helmholtz with PINNs** (`helmholtz_2D_NN.py`): Solves the 2D Helmholtz equation with heterogeneous wave numbers using PINNs
3. **2D Helmholtz with Finite Differences** (`Helmholtz_2D_hetero_domain.py`): Solves the 2D Helmholtz equation using traditional finite difference methods

## Installation

To run this project, you will need Python 3.x and the following packages:

```bash
pip install tensorflow numpy matplotlib scipy plotly pandas
```

## Usage

### 1D Helmholtz Equation (PINNs)

```bash
python Pinns_1D_helm.py
```

This script:
- Defines a neural network architecture for 1D problems
- Applies Dirichlet and Neumann boundary conditions
- Trains the model to minimize the Helmholtz equation residual
- Compares predictions with analytical solutions

### 2D Helmholtz Equation (PINNs)

```bash
python helmholtz_2D_NN.py
```

This script:
- Implements a 2D PINN for heterogeneous media
- Handles spatially varying wave numbers across different domain regions
- Enforces Dirichlet boundary conditions on all boundaries
- Visualizes predicted vs analytical solutions

### 2D Helmholtz Equation (Finite Differences)

```bash
python Helmholtz_2D_hetero_domain.py
```

This script:
- Uses sparse matrix methods for efficient computation
- Implements finite difference discretization of the Laplacian
- Supports both direct and iterative solvers
- Generates interactive Plotly visualizations

## Project Structure

```
/workspace/
├── Pinns_1D_helm.py              # 1D PINN implementation
├── helmholtz_2D_NN.py            # 2D PINN implementation
├── Helmholtz_2D_hetero_domain.py # 2D finite difference solver
└── README.md                     # This file
```

## Features

### Code Quality Improvements

- **Modular Design**: Functions are organized by purpose (model architecture, boundary conditions, loss functions, visualization)
- **Type Hints**: All functions include type annotations for better IDE support and documentation
- **Docstrings**: Comprehensive documentation for all public functions
- **Constants**: Configuration parameters defined at module level for easy modification
- **Separation of Concerns**: Clear separation between model definition, training, and visualization

### Physics-Informed Neural Networks

- **Flexible Architecture**: Easily adjust network depth and width via configuration constants
- **Automatic Differentiation**: Leverages TensorFlow's GradientTape for computing PDE residuals
- **Custom Loss Functions**: Combines PDE residuals with boundary condition violations
- **Heterogeneous Media**: Support for spatially varying material properties

### Traditional Numerical Methods

- **Sparse Matrices**: Efficient memory usage for large grids
- **Multiple Solvers**: Both direct (spsolve) and iterative (conjugate gradient) methods
- **Error Analysis**: Comprehensive error metrics (MSE, MAE, L2 norm)
- **Interactive Visualization**: Plotly-based 3D surface plots

## Mathematical Background

### Helmholtz Equation

The Helmholtz equation is given by:

$$\nabla^2 u + k^2 u = g$$

where:
- $u$ is the unknown field
- $k$ is the wave number (can be spatially varying)
- $g$ is the source term

### PINN Approach

Physics-Informed Neural Networks approximate the solution $u(x)$ using a neural network. The loss function combines:

1. **PDE Residual**: $\mathcal{L}_{PDE} = \|\nabla^2 u_{NN} + k^2 u_{NN} - g\|^2$
2. **Boundary Conditions**: $\mathcal{L}_{BC} = \|u_{NN}|_{\partial\Omega} - u_{BC}\|^2$

Total loss: $\mathcal{L} = \mathcal{L}_{PDE} + \mathcal{L}_{BC}$

## Acknowledgments

This project is inspired by the growing interest in integrating physical laws with deep learning to solve complex scientific problems. The approach follows the principles outlined in the pioneering works on Physics-Informed Neural Networks by Raissi et al.

## References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, 686-707.
