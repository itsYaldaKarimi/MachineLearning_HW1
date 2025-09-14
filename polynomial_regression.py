"""
Polynomial Regression and Bias-Variance Tradeoff Analysis

This module implements polynomial regression models with varying degrees to demonstrate
the bias-variance tradeoff in machine learning. It creates synthetic data and evaluates
model performance across different complexity levels.

Author: Based on Machine Learning HW1 - Sharif University
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def generate_dataset(range_start, range_end, num_samples=1000, noise_std=10.0, random_state=42):
    """
    Generate synthetic polynomial dataset with noise.
    
    The relationship is modeled by: y = 0.2X^6 - 0.5X^5 + 2X^4 - 5X^3 + 3X^2 - 10X + 5 + noise
    
    Args:
        range_start (float): Start of X range
        range_end (float): End of X range
        num_samples (int): Number of samples to generate
        noise_std (float): Standard deviation of noise
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X, y) where X is input features and y is target values
    """
    np.random.seed(random_state)
    X = np.random.uniform(range_start, range_end, num_samples)
    
    # True polynomial relationship
    y_true = (0.2 * X**6 - 0.5 * X**5 + 2 * X**4 - 5 * X**3 + 3 * X**2 - 10 * X + 5)
    
    # Add noise
    noise = np.random.normal(0, noise_std, num_samples)
    y = y_true + noise
    
    return X.reshape(-1, 1), y


def train_polynomial_model(X_train, y_train, degree):
    """
    Train a polynomial regression model of specified degree.
    
    Args:
        X_train (array): Training features
        y_train (array): Training targets
        degree (int): Polynomial degree
        
    Returns:
        tuple: (model, poly_transformer)
    """
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X_train)
    
    model = LinearRegression()
    model.fit(X_poly, y_train)
    
    return model, poly


def evaluate_model(model, poly_transformer, X, y):
    """
    Evaluate model performance using MSE.
    
    Args:
        model: Trained model
        poly_transformer: Polynomial feature transformer
        X (array): Input features
        y (array): True targets
        
    Returns:
        float: Mean Squared Error
    """
    X_poly = poly_transformer.transform(X)
    y_pred = model.predict(X_poly)
    return mean_squared_error(y, y_pred)


def train_and_evaluate_multiple_times(X_train, y_train, X_test, y_test, degrees, num_trials=5):
    """
    Train models multiple times to account for variability.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        degrees (list): List of polynomial degrees to test
        num_trials (int): Number of training trials per degree
        
    Returns:
        tuple: (avg_train_losses, avg_test_losses)
    """
    train_losses = {degree: [] for degree in degrees}
    test_losses = {degree: [] for degree in degrees}
    
    for _ in range(num_trials):
        for degree in degrees:
            model, poly = train_polynomial_model(X_train, y_train, degree)
            
            # Evaluate on training data
            train_mse = evaluate_model(model, poly, X_train, y_train)
            train_losses[degree].append(train_mse)
            
            # Evaluate on test data
            test_mse = evaluate_model(model, poly, X_test, y_test)
            test_losses[degree].append(test_mse)
    
    # Compute average MSE for each degree
    avg_train_losses = {degree: np.mean(mse_list) for degree, mse_list in train_losses.items()}
    avg_test_losses = {degree: np.mean(mse_list) for degree, mse_list in test_losses.items()}
    
    return avg_train_losses, avg_test_losses


def plot_results(X, y, X_train, y_train, X_test, y_test, X_out_of_range, y_out_of_range):
    """
    Create comprehensive visualization of the polynomial regression analysis.
    
    Args:
        X, y: Original dataset
        X_train, y_train: Training data
        X_test, y_test: In-range test data
        X_out_of_range, y_out_of_range: Out-of-range test data
    """
    # Generate data for visualization
    X, y = generate_dataset(-3, 3)
    X_train, X_in_range_test, y_train, y_in_range_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Generate out-of-range test set
    num_test_samples = len(X_in_range_test)
    X_out_of_range, y_out_of_range = generate_dataset(5, 7, num_samples=num_test_samples)
    
    # Plot 1: Dataset visualization
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.scatter(X, y, color='#2fbb23', alpha=0.6, s=8, label='Synthetic Data')
    plt.title('Synthetic Polynomial Dataset with Noise', fontsize=12)
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Train/Test split visualization
    plt.subplot(1, 3, 2)
    plt.scatter(X_train, y_train, color='#27ff00', label='Training Set [-3,3]', alpha=0.6, s=8)
    plt.scatter(X_in_range_test, y_in_range_test, color='black', label='In-Range Test [-3,3]', 
                marker='*', alpha=0.6, s=8)
    plt.scatter(X_out_of_range, y_out_of_range, color='#bd00ff', label='Out-of-Range Test [5,7]', 
                marker='x', alpha=0.6, s=8)
    plt.title('Training vs Test Sets')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Bias-Variance Tradeoff
    degrees = list(range(2, 10))
    avg_train_losses, avg_test_losses = train_and_evaluate_multiple_times(
        X_train, y_train, X_in_range_test, y_in_range_test, degrees
    )
    
    plt.subplot(1, 3, 3)
    log_train_mse = np.log10(list(avg_train_losses.values()))
    log_test_mse = np.log10(list(avg_test_losses.values()))
    
    plt.plot(degrees, log_train_mse, marker='o', label='Log MSE (Train)', color='blue', linewidth=2)
    plt.plot(degrees, log_test_mse, marker='s', label='Log MSE (Test)', color='red', linewidth=2)
    plt.title('Bias-Variance Tradeoff')
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Log MSE')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return avg_train_losses, avg_test_losses


def print_results(avg_train_losses, avg_test_losses):
    """
    Print detailed results of the bias-variance analysis.
    
    Args:
        avg_train_losses (dict): Average training MSE for each degree
        avg_test_losses (dict): Average test MSE for each degree
    """
    print("=" * 80)
    print("POLYNOMIAL REGRESSION - BIAS-VARIANCE TRADEOFF ANALYSIS")
    print("=" * 80)
    print(f"{'Degree':<8}{'Train MSE':<15}{'Test MSE':<15}{'Difference':<15}")
    print("-" * 80)
    
    for degree in avg_train_losses.keys():
        train_mse = avg_train_losses[degree]
        test_mse = avg_test_losses[degree]
        difference = test_mse - train_mse
        print(f"{degree:<8}{train_mse:<15.2f}{test_mse:<15.2f}{difference:<15.2f}")
    
    print("\n" + "=" * 80)
    print("ANALYSIS:")
    print("=" * 80)
    print("• Low degrees (2-3): High bias, low variance (underfitting)")
    print("• Medium degrees (4-6): Balanced bias and variance")
    print("• High degrees (7-9): Low bias, high variance (overfitting)")
    print("• Optimal degree appears to be around 4-6 for this dataset")


def main():
    """
    Main function to run the polynomial regression analysis.
    """
    print("Starting Polynomial Regression and Bias-Variance Tradeoff Analysis...")
    
    # Generate and visualize data
    X, y = generate_dataset(-3, 3)
    X_train, X_in_range_test, y_train, y_in_range_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Generate out-of-range test set
    num_test_samples = len(X_in_range_test)
    X_out_of_range, y_out_of_range = generate_dataset(5, 7, num_samples=num_test_samples)
    
    # Run analysis and create plots
    avg_train_losses, avg_test_losses = plot_results(
        X, y, X_train, y_train, X_in_range_test, y_in_range_test, 
        X_out_of_range, y_out_of_range
    )
    
    # Print detailed results
    print_results(avg_train_losses, avg_test_losses)


if __name__ == "__main__":
    main()
