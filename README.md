# Machine Learning - Supervised Learning Project

This project demonstrates key concepts in supervised machine learning, focusing on polynomial regression, bias-variance tradeoff, and regularization techniques. The project is based on a practical assignment from Sharif University's Machine Learning course.

## 📋 Project Overview

This project consists of two main parts:

### 1. Polynomial Regression & Bias-Variance Tradeoff
- **Objective**: Understand how model complexity affects performance
- **Dataset**: Synthetic polynomial data with noise
- **Techniques**: Polynomial regression with degrees 2-9
- **Analysis**: Training vs test error analysis, overfitting detection

### 2. Regularization Analysis
- **Objective**: Predict insurance costs using real-world data
- **Dataset**: Insurance dataset with patient demographics and medical costs
- **Techniques**: L1 (Lasso) and L2 (Ridge) regularization
- **Evaluation**: Cross-validation, coefficient analysis, model comparison

## 🚀 Features

- **Comprehensive Analysis**: Detailed bias-variance tradeoff visualization
- **Real-world Application**: Insurance cost prediction with regularization
- **Multiple Models**: Linear, Lasso, and Ridge regression comparison
- **Visualization**: Rich plots showing model performance and coefficient behavior
- **Cross-validation**: Robust model evaluation using k-fold cross-validation
- **Modular Design**: Clean, well-documented code structure

## 📁 Project Structure

```
├── polynomial_regression.py      # Polynomial regression and bias-variance analysis
├── regularization_analysis.py    # L1/L2 regularization on insurance data
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── InsuranceData.csv            # Training dataset
├── InsuranceData_test.csv       # Test dataset
└── submission.csv               # Model predictions
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/itsYaldaKarimi/MachineLearning_HW1.git
   cd MachineLearning_HW1
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis**:
   ```bash
   # Run polynomial regression analysis
   python polynomial_regression.py
   
   # Run regularization analysis
   python regularization_analysis.py
   ```

## 📊 Key Findings

### Bias-Variance Tradeoff
- **Low-degree models (2-3)**: High bias, low variance (underfitting)
- **Medium-degree models (4-6)**: Balanced bias and variance
- **High-degree models (7-9)**: Low bias, high variance (overfitting)
- **Optimal degree**: Around 4-6 for the synthetic dataset

### Regularization Effects
- **L1 (Lasso)**: Creates sparse models by setting some coefficients to zero
- **L2 (Ridge)**: Shrinks coefficients uniformly without eliminating features
- **Best performance**: Ridge regression with α=0.1 achieved lowest MAPE
- **Feature importance**: Smoking status and BMI are most predictive factors

## 🔬 Technical Details

### Polynomial Regression
- **True function**: y = 0.2X⁶ - 0.5X⁵ + 2X⁴ - 5X³ + 3X² - 10X + 5 + noise
- **Noise**: Gaussian with σ=10
- **Range**: Training [-3,3], In-range test [-3,3], Out-of-range test [5,7]
- **Evaluation**: Multiple trials to account for variability

### Regularization
- **Alpha values**: [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
- **Cross-validation**: 5-fold CV with MAPE scoring
- **Preprocessing**: Label encoding for categorical variables, standardization for numerical features
- **Features**: age, sex, bmi, children, smoker, region

## 📈 Results Summary

| Model | Train MAPE | Test MAPE | R² Score |
|-------|------------|-----------|----------|
| Linear Regression | 0.4225 | 0.4709 | 0.7512 |
| Lasso (α=0.1) | 0.4225 | 0.4709 | 0.7512 |
| Ridge (α=0.1) | 0.4226 | 0.4712 | 0.7511 |

## 🎯 Learning Objectives Achieved

1. **Understanding Bias-Variance Tradeoff**: Visualized how model complexity affects generalization
2. **Regularization Techniques**: Implemented and compared L1/L2 regularization
3. **Model Evaluation**: Used multiple metrics (MSE, R², MAPE) for comprehensive assessment
4. **Cross-validation**: Applied k-fold CV for robust model selection
5. **Feature Engineering**: Handled categorical and numerical features appropriately
6. **Visualization**: Created informative plots for model interpretation

## 🔧 Usage Examples

### Running Polynomial Regression Analysis
```python
from polynomial_regression import main
main()
```

### Running Regularization Analysis
```python
from regularization_analysis import InsuranceCostPredictor

# Initialize predictor
predictor = InsuranceCostPredictor('InsuranceData.csv')

# Run complete analysis
predictor.load_and_explore_data()
predictor.preprocess_data()
predictor.split_data()
predictor.train_baseline_model()
predictor.train_regularized_models()
results = predictor.evaluate_models()
predictor.print_results(results)
```

## 📚 Dependencies

- **numpy**: Numerical computations
- **pandas**: Data manipulation and analysis
- **matplotlib**: Plotting and visualization
- **seaborn**: Statistical data visualization
- **scikit-learn**: Machine learning algorithms and tools
- **jupyter**: Interactive development environment

## 👥 Authors

- **Student**: Yalda Karimi (403011148)
- **Course**: Machine Learning - Computer Engineering Department, Fall 2024
- **Instructors**: Erfan Salima, Nikan Vasei, Fatemeh Shiri, Sarina Heshmati

## 📄 License

This project is part of an academic assignment and is intended for educational purposes.

## 🤝 Contributing

This is an academic project, but suggestions and improvements are welcome. Please feel free to open issues or submit pull requests.

## 📞 Contact

For questions or clarifications about this project, please contact the author or course instructors.

---

**Note**: This project demonstrates fundamental concepts in supervised machine learning and serves as a comprehensive example of regression analysis, bias-variance tradeoff, and regularization techniques.
