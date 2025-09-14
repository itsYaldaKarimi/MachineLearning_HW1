"""
Quick Demo Script for Machine Learning HW1

This script provides a quick demonstration of the key concepts
without running the full analysis. Perfect for testing and quick overview.

Author: Yalda Karimi (403011148)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def quick_polynomial_demo():
    """Quick demonstration of polynomial regression and bias-variance tradeoff."""
    print("🔬 Quick Polynomial Regression Demo")
    print("-" * 40)
    
    # Generate simple synthetic data
    np.random.seed(42)
    X = np.linspace(-2, 2, 100).reshape(-1, 1)
    y_true = 0.5 * X**3 - 2 * X**2 + X + 1
    y = y_true.flatten() + np.random.normal(0, 0.5, 100)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Test different polynomial degrees
    degrees = [1, 2, 3, 4, 5]
    train_errors = []
    test_errors = []
    
    for degree in degrees:
        poly = PolynomialFeatures(degree=degree)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)
        
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        
        train_pred = model.predict(X_train_poly)
        test_pred = model.predict(X_test_poly)
        
        train_error = mean_squared_error(y_train, train_pred)
        test_error = mean_squared_error(y_test, test_pred)
        
        train_errors.append(train_error)
        test_errors.append(test_error)
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(degrees, train_errors, 'o-', label='Training Error', linewidth=2)
    plt.plot(degrees, test_errors, 's-', label='Test Error', linewidth=2)
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Mean Squared Error')
    plt.title('Bias-Variance Tradeoff Demo')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    print("✅ Polynomial regression demo completed!")
    print(f"   Best degree: {degrees[np.argmin(test_errors)]}")
    print(f"   Min test error: {min(test_errors):.4f}")


def quick_regularization_demo():
    """Quick demonstration of L1/L2 regularization."""
    print("\n⚖️ Quick Regularization Demo")
    print("-" * 40)
    
    # Create simple synthetic data with some noise
    np.random.seed(42)
    X = np.random.randn(100, 3)
    y = 2 * X[:, 0] + 0.5 * X[:, 1] + 0.1 * X[:, 2] + np.random.normal(0, 0.1, 100)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train different models
    models = {
        'Linear': LinearRegression(),
        'Lasso (α=0.1)': Lasso(alpha=0.1),
        'Ridge (α=0.1)': Ridge(alpha=0.1)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        train_mse = mean_squared_error(y_train, train_pred)
        test_mse = mean_squared_error(y_test, test_pred)
        
        results[name] = {
            'train_mse': train_mse,
            'test_mse': test_mse,
            'coefficients': model.coef_
        }
    
    # Print results
    print("Model Comparison:")
    print(f"{'Model':<15}{'Train MSE':<12}{'Test MSE':<12}{'Coefficients'}")
    print("-" * 60)
    for name, result in results.items():
        coefs_str = f"[{', '.join([f'{c:.3f}' for c in result['coefficients']])}]"
        print(f"{name:<15}{result['train_mse']:<12.4f}{result['test_mse']:<12.4f}{coefs_str}")
    
    print("\n✅ Regularization demo completed!")
    best_model = min(results.keys(), key=lambda x: results[x]['test_mse'])
    print(f"   Best model: {best_model}")


def main():
    """Run quick demos."""
    print("🚀 Machine Learning HW1 - Quick Demo")
    print("=" * 50)
    print("This demo shows key concepts without full analysis.")
    print()
    
    try:
        quick_polynomial_demo()
        quick_regularization_demo()
        
        print("\n🎉 Demo completed successfully!")
        print("\nFor full analysis, run: python main.py")
        
    except Exception as e:
        print(f"❌ Error in demo: {str(e)}")
        print("Make sure you have all required packages installed.")


if __name__ == "__main__":
    main()
