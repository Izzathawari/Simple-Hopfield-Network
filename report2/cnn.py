import numpy as np
import matplotlib.pyplot as plt

def sigmoid(y, epsilon):
    """Sigmoidal activation function f(y)."""
    return 1.0 / (1.0 + np.exp(-y / epsilon))

def F(y, k, alpha, a, epsilon):
    """1D internal state update equation y(t+1) = F(y(t))."""
    return k * y - alpha * sigmoid(y, epsilon) + a

def plot_figure():
    # Parameters from Aihara et al. (1990)
    k = 0.5
    alpha = 1.0
    epsilon = 0.02
    a = 0.3  # Use 0.3968 for Chaotic, or 0.6288 for Periodic
    
    # Properly create two side-by-side subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    
    # -------------------------------------------------------------
    # 1. Background Curve for Cobweb Plot (ax1)
    # -------------------------------------------------------------
    y_grid = np.linspace(-1.0, 1.0, 2000)
    F_grid = F(y_grid, k, alpha, a, epsilon)
    
    ax1.plot(y_grid, F_grid, 'k-', linewidth=1.2, label='$y(t+1) = F(y(t))$')
    ax1.plot(y_grid, y_grid, 'k:', linewidth=1.0, label='$y(t+1) = y(t)$')
    
    # -------------------------------------------------------------
    # 2. Background Sigmoid Curve for State Space (ax2)
    # -------------------------------------------------------------
    x_grid = sigmoid(y_grid, epsilon)
    ax2.plot(x_grid, y_grid, 'r--', linewidth=1.0, alpha=0.7, label='Theoretical $x = f(y)$')
    
    # Transient settling
    y = 0.1
    for _ in range(300):
        y = F(y, k, alpha, a, epsilon)
        
    # Compute iterations and record states
    cobweb_steps = 300
    x_history = []
    y_history = []
    
    for _ in range(cobweb_steps):
        y_next = F(y, k, alpha, a, epsilon)
        x_next = sigmoid(y_next, epsilon)
        
        #=======Draw Cobweb steps on ax1===================
        # Vertical line: (y, y) to (y, y_next)
        ax1.plot([y, y], [y, y_next], 'k-', linewidth=0.5, alpha=0.8)
        # Horizontal line: (y, y_next) to (y_next, y_next)
        ax1.plot([y, y_next], [y_next, y_next], 'k-', linewidth=0.5, alpha=0.8)
        
        # Save points for State Space plot on ax2
        x_history.append(x_next)
        y_history.append(y_next)
        
        y = y_next

    # Format Subplot 1 (Cobweb Plot)
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(-1.0, 1.0)
    ax1.set_xlabel('$y(t)$', fontsize=12)
    ax1.set_ylabel('$y(t+1)$', fontsize=12)
    ax1.set_title('Cobweb Plot ($y(t+1)$ vs $y(t)$)', fontsize=13)
    ax1.set_aspect('equal')
    ax1.legend(loc='upper left')

    # Format Subplot 2 (State Space y vs x)
    ax2.scatter(x_history, y_history, c='black', s=8, zorder=5, label='States $(x_t, y_t)$')
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(-1.0, 1.0)
    ax2.set_xlabel('Firing Output $x$', fontsize=12)
    ax2.set_ylabel('Internal State $y$', fontsize=12)
    ax2.set_title('State Space Attractor ($y$ vs $x$)', fontsize=13)
    ax2.legend(loc='upper left')

    plt.tight_layout()
    plt.show()

def sigmoid(y, epsilon):
    """Sigmoidal activation function f(y)."""
    return 1.0 / (1.0 + np.exp(-y / epsilon))

def d_sigmoid(y, epsilon):
    """Derivative of sigmoidal function df/dy."""
    s = sigmoid(y, epsilon)
    return (1.0 / epsilon) * s * (1.0 - s)

def compute_lyapunov_single_point(k, alpha, a, epsilon, iterations=2000, transient=500):
    """
    Computes the primary Lyapunov exponent using both:
    1. 2D Jacobian Matrix eigenvalues: DF = [[-alpha*f', k*f'], [-alpha, k]]
    2. 1D Effective Map derivative: F'(y) = k - alpha*f'(y)
    
    Both methods yield identical primary Lyapunov exponents because det(DF) = 0.
    """
    y = 0.1
    x = sigmoid(y, epsilon)
    
    # Let transient behavior settle
    for _ in range(transient):
        y_next = k * y - alpha * x + a
        x_next = sigmoid(y_next, epsilon)
        y, x = y_next, x_next
        
    lyapunov_sum = 0.0
    
    for _ in range(iterations):
        y_next = k * y - alpha * x + a
        
        # Derivative of activation function evaluated at y_next
        f_prime = d_sigmoid(y_next, epsilon)
        
        # 2D Jacobian Matrix DF evaluated at (x_n, y_n):
        # DF = [[ -alpha * f_prime,   k * f_prime ],
        #       [ -alpha          ,   k           ]]
        #
        # Trace(DF) = k - alpha * f_prime
        # Det(DF)   = (-alpha * f_prime * k) - (k * f_prime * -alpha) = 0
        #
        # Non-zero eigenvalue = Trace(DF) = k - alpha * f_prime
        eigenvalue = np.abs(k - alpha * f_prime)
        
        # Accumulate log of non-zero eigenvalue (clip to prevent log(0))
        lyapunov_sum += np.log(np.clip(eigenvalue, 1e-12, None))
        
        x_next = sigmoid(y_next, epsilon)
        y, x = y_next, x_next
        
    return lyapunov_sum / iterations

def sweep_lyapunov_vs_epsilon(points=1000):
    """Sweeps epsilon from 0.001 to 0.25 matching Page 13 of Tsubone-sensei's slides."""
    # Fixed parameters from Page 13: k = 0.5, alpha = 1.0, a = 0.3
    k = 0.5
    alpha = 1.0
    a = 0.3
    
    epsilon_vals = np.linspace(0.001, 0.25, points)
    lyapunov_vals = []
    
    for eps in epsilon_vals:
        lam = compute_lyapunov_single_point(k, alpha, a, eps)
        lyapunov_vals.append(lam)
        
    return epsilon_vals, np.array(lyapunov_vals)

def plot_lyapunov_diagram():
    epsilons, lyapunovs = sweep_lyapunov_vs_epsilon(points=1000)
    
    plt.figure(figsize=(10, 5))
    plt.plot(epsilons, lyapunovs, 'b-', linewidth=1.0, label=r'Lyapunov Exponent $\lambda(\epsilon)$')
    plt.axhline(0, color='black', linestyle='--', linewidth=1.0, label=r'Chaos Boundary ($\lambda = 0$)')
    
    plt.fill_between(epsilons, lyapunovs, 0, where=(lyapunovs > 0), color='red', alpha=0.2, label='Chaotic Region ($\lambda > 0$)')
    plt.fill_between(epsilons, lyapunovs, 0, where=(lyapunovs < 0), color='blue', alpha=0.05, label='Periodic Region ($\lambda < 0$)')
    
    plt.xlim(0.0, 0.25)
    plt.ylim(-2.0, 0.5)
    plt.xlabel(r'Sigmoidal Steepness Parameter ($\epsilon$)', fontsize=12)
    plt.ylabel(r'Lyapunov Exponent ($\lambda$)', fontsize=12)
    plt.title(r'Lyapunov Exponent vs. $\epsilon$ ($k=0.5, \alpha=1.0, a=0.3$)', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right')
    
    plt.tight_layout()
    plt.show()

def compute_lyapunov_single_point(k, alpha, a, epsilon, iterations=2000, transient=500, last=100):
    """
    Computes both:
    1. The stable internal state values (y) during final iterations for bifurcation plotting.
    2. The primary Lyapunov exponent lambda(epsilon).
    """
    y = 0.1
    x = sigmoid(y, epsilon)
    
    # Let transient behavior settle
    for _ in range(transient):
        y_next = k * y - alpha * x + a
        x_next = sigmoid(y_next, epsilon)
        y, x = y_next, x_next
        
    lyapunov_sum = 0.0
    y_stable = []
    
    for i in range(iterations):
        y_next = k * y - alpha * x + a
        
        # Derivative of activation function evaluated at y_next
        f_prime = d_sigmoid(y_next, epsilon)
        
        eigenvalue = np.abs(k - alpha * f_prime)
        lyapunov_sum += np.log(np.clip(eigenvalue, 1e-12, None))
        
        # Record final stable states for the bifurcation diagram
        if i >= (iterations - last):
            y_stable.append(y_next)
        
        x_next = sigmoid(y_next, epsilon)
        y, x = y_next, x_next
        
    return y_stable, lyapunov_sum / iterations

def sweep_lyapunov_vs_epsilon(points=1000):
    """Sweeps epsilon from 0.001 to 0.25 matching Page 13 of Tsubone-sensei's slides."""
    k = 0.5
    alpha = 1.0
    a = 0.3
    
    epsilon_vals = np.linspace(0.001, 0.25, points)
    lyapunov_vals = []
    bifurcation_eps = []
    bifurcation_y = []
    
    for eps in epsilon_vals:
        y_stable, lam = compute_lyapunov_single_point(k, alpha, a, eps)
        lyapunov_vals.append(lam)
        
        # Store points for bifurcation plot
        for y_val in y_stable:
            bifurcation_eps.append(eps)
            bifurcation_y.append(y_val)
        
    return epsilon_vals, np.array(lyapunov_vals), np.array(bifurcation_eps), np.array(bifurcation_y)

def plot_lyapunov_diagram():
    epsilons, lyapunovs, bif_eps, bif_y = sweep_lyapunov_vs_epsilon(points=1000)
    
    # Create two vertically aligned subplots sharing the same X-axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # -------------------------------------------------------------
    # Top Subplot: Bifurcation Diagram (y vs. epsilon)
    # -------------------------------------------------------------
    ax1.plot(bif_eps, bif_y, ',k', alpha=0.15)
    ax1.set_ylabel(r'Internal State ($y$)', fontsize=12)
    ax1.set_title(r'Bifurcation Diagram and Lyapunov Exponent vs. $\epsilon$ ($k=0.5, \alpha=1.0, a=0.3$)', fontsize=13)
    ax1.set_ylim(-0.7, 0.4)
    ax1.grid(True, alpha=0.3)
    
    # -------------------------------------------------------------
    # Bottom Subplot: Lyapunov Exponent (lambda vs. epsilon)
    # -------------------------------------------------------------
    ax2.plot(epsilons, lyapunovs, 'b-', linewidth=1.0, label=r'Lyapunov Exponent $\lambda(\epsilon)$')
    ax2.axhline(0, color='black', linestyle='--', linewidth=1.0, label=r'Chaos Boundary ($\lambda = 0$)')
    
    ax2.fill_between(epsilons, lyapunovs, 0, where=(lyapunovs > 0), color='red', alpha=0.2, label='Chaotic Region ($\lambda > 0$)')
    ax2.fill_between(epsilons, lyapunovs, 0, where=(lyapunovs < 0), color='blue', alpha=0.05, label='Periodic Region ($\lambda < 0$)')
    
    ax2.set_xlim(0.0, 0.25)
    ax2.set_ylim(-2.0, 0.5)
    ax2.set_xlabel(r'Sigmoidal Steepness Parameter ($\epsilon$)', fontsize=12)
    ax2.set_ylabel(r'Lyapunov Exponent ($\lambda$)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='lower right')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_figure()
    plot_lyapunov_diagram()