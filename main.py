import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def linear_regression(x, y):
    """Simple linear regression using least squares method"""
    n = len(x)
    slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x**2) - np.sum(x)**2)
    intercept = np.mean(y) - slope * np.mean(x)
    return slope, intercept

def main():
    # Generate simple sample data
    np.random.seed(42)
    x = np.linspace(0, 10, 20)
    y = 2 * x + 1 + np.random.normal(0, 1, 20)
    
    # Fit linear regression
    slope, intercept = linear_regression(x, y)
    
    # Predictions
    y_pred = slope * x + intercept
    
    # Plot results
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, color='blue', label='Data points')
    plt.plot(x, y_pred, color='red', label=f'Linear fit: y = {slope:.2f}x + {intercept:.2f}')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Simple Linear Regression')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('regression_plot.png')
    plt.show()
    
    print(f"Linear Regression Results:")
    print(f"Slope: {slope:.4f}")
    print(f"Intercept: {intercept:.4f}")
    print(f"Equation: y = {slope:.4f}x + {intercept:.4f}")
    
    # Save data
    df = pd.DataFrame({'x': x, 'y': y, 'y_pred': y_pred})
    df.to_csv('data.csv', index=False)
    print("Data saved to data.csv")

if __name__ == "__main__":
    main()
