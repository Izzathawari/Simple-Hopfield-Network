import numpy as np
import matplotlib.pyplot as plt

def analyze_logistic_map(start=3, end=4.0, points=10000):
    iterations = 1000
    last = 100

    alpha = np.linspace(start, end, points)
    x = 1e-6 * np.ones(points)

    # Initialize an array to accumulate the Lyapunov exponent sums
    lyapunov = np.zeros(points)

    # Set up a two-panel vertical plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    for i in range(iterations):
        # 1. Calculate the derivative before updating x
        # f'(x) = alpha * (1 - 2x)
        derivative = np.abs(alpha * (1 - 2 * x))

        # 2. Accumulate the log of the derivative (handling log(0) safely with np.clip)
        lyapunov += np.log(np.clip(derivative, 1e-12, None))

        # 3. Update the logistic map state
        x = alpha * x * (1 - x)

        # 4. Plot bifurcation points during final iterations
        if i >= (iterations - last):
            ax1.plot(alpha, x, ',k', alpha=0.04)

    # Normalize the Lyapunov exponent by total iterations
    lyapunov /= iterations

    # --- Top Plot: Bifurcation Diagram ---
    ax1.set_title("Analysis of the Logistic Map", fontsize=14)
    ax1.set_ylabel("Stable States ($x$)", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)

    # --- Bottom Plot: Lyapunov Exponent ---
    # Plot the exponent line
    ax2.plot(alpha, lyapunov, '-r', linewidth=1, label=r'$\lambda$ (Lyapunov Exponent)')
    # Draw a threshold line at zero (Chaos vs Order boundary)
    ax2.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.set_xlabel(r"Control Parameter ($\alpha$)", fontsize=12)
    ax2.set_ylabel("Lyapunov Exponent ($\lambda$)", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-2, 1)
    ax2.legend(loc='lower left')

    plt.xlim(start, end)
    plt.tight_layout()
    plt.show()


def plot_return_map(alpha, iterations=1000, last=100):
    # 1. Initialize a single system trajectory (not an array of alphas)
    x = 0.2

    x_history = []

    # Evolve the system
    for i in range(iterations):
        x_next = alpha * x * (1 - x)
        x_history.append((x, x_next))
        x = x_next

    # Extract historical points
    x_current, x_next = zip(*x_history)

    # Create the theoretical background curve
    x_curve = np.linspace(0, 1, 500)
    y_curve = alpha * x_curve * (1 - x_curve)

    plt.figure(figsize=(9, 8))

    # Plot background reference lines
    plt.plot(x_curve, y_curve, 'b-', linewidth=2, label=f'Logistic Map ($f(x)$ for $\\alpha={alpha}$)')
    plt.plot([0, 1], [0, 1], 'g--', alpha=0.7, label='$y = x$ (Identity line)')

    # 2. Draw the 'Cobweb' path for transient behavior (first 50 steps)
    # This shows how the system travels INTO the attractor
    for i in range(50):
        # Vertical step to the curve
        plt.plot([x_current[i], x_current[i]], [x_current[i], x_next[i]], 'gray', alpha=0.3, linewidth=0.8)
        # Horizontal step to the y=x line
        plt.plot([x_current[i], x_current[i+1]], [x_next[i], x_next[i]], 'gray', alpha=0.3, linewidth=0.8)

    # 3. Plot the final stable states (The Attractor)
    # We select only the 'last' points so we don't look at the initial approach
    # plt.scatter(x_current[-last:], x_next[-last:], color='red', s=15, zorder=5, label=f'Attractor (Last {last} states)')

    plt.title(f"Return Map & Attractor at $\\alpha = {alpha}$", fontsize=14)
    plt.xlabel("$x_n$", fontsize=12)
    plt.ylabel("$x_{n+1}$", fontsize=12)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.2)
    plt.legend(loc='upper left')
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


if __name__ == "__main__":


    # --- Try different values here to see different attractors! ---
    # alpha = 3.2   # Period-2 Attractor (2 red dots)
    # alpha = 3.5   # Period-4 Attractor (4 red dots)
    # alpha = 3.9   # Chaotic Attractor (Red dots smear across the whole curve)
    plot_return_map(alpha=3.5, iterations=1000, last=100)

    analyze_logistic_map(start=3.4, end=3.8, points=10000)
    plot_lyapunov_diagram()