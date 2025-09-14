"""
Regularization Analysis for Insurance Cost Prediction

This module implements L1 (Lasso) and L2 (Ridge) regularization techniques
on a real insurance dataset to predict medical costs. It demonstrates how
regularization helps prevent overfitting and improves model generalization.

Author: Based on Machine Learning HW1 - Sharif University
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class InsuranceCostPredictor:
    """
    A comprehensive class for insurance cost prediction using various regression techniques.
    """
    
    def __init__(self, data_path):
        """
        Initialize the predictor with data path.
        
        Args:
            data_path (str): Path to the insurance dataset
        """
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.label_encoders = {}
        self.scaler = None
        self.models = {}
        
    def load_and_explore_data(self):
        """
        Load the dataset and perform exploratory data analysis.
        """
        print("Loading and exploring insurance dataset...")
        
        # Load data
        self.df = pd.read_csv(self.data_path)
        
        print(f"Dataset shape: {self.df.shape}")
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nDataset Description:")
        print(self.df.describe())
        
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        # Check for missing values
        print(f"\nMissing values:\n{self.df.isnull().sum()}")
        
        return self.df
    
    def preprocess_data(self):
        """
        Preprocess the data by encoding categorical variables and scaling numerical features.
        """
        print("\nPreprocessing data...")
        
        # Create a copy to avoid modifying original data
        df_processed = self.df.copy()
        
        # Encode categorical variables
        categorical_columns = ['sex', 'smoker', 'region']
        for column in categorical_columns:
            self.label_encoders[column] = LabelEncoder()
            df_processed[column] = self.label_encoders[column].fit_transform(df_processed[column])
        
        # Scale numerical features
        numerical_columns = ['age', 'bmi', 'children']
        self.scaler = StandardScaler()
        df_processed[numerical_columns] = self.scaler.fit_transform(df_processed[numerical_columns])
        
        print("Preprocessing completed!")
        print("\nProcessed dataset head:")
        print(df_processed.head())
        
        return df_processed
    
    def split_data(self, test_size=0.2, random_state=42):
        """
        Split the data into training and testing sets.
        
        Args:
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
        """
        print(f"\nSplitting data (test_size={test_size})...")
        
        # Prepare features and target
        X = self.df.drop(columns=['charges'])
        y = self.df['charges']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        
    def train_baseline_model(self):
        """
        Train a baseline linear regression model.
        """
        print("\nTraining baseline Linear Regression model...")
        
        # Preprocess training data
        X_train_processed = self._preprocess_features(self.X_train)
        
        # Train model
        linear_model = LinearRegression()
        linear_model.fit(X_train_processed, self.y_train)
        
        # Store model
        self.models['Linear'] = linear_model
        
        print("Linear Regression Coefficients:")
        feature_names = X_train_processed.columns
        for name, coef in zip(feature_names, linear_model.coef_):
            print(f"  {name}: {coef:.4f}")
        print(f"  Intercept: {linear_model.intercept_:.4f}")
        
        return linear_model
    
    def train_regularized_models(self, alphas=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0]):
        """
        Train L1 (Lasso) and L2 (Ridge) regularized models with different alpha values.
        
        Args:
            alphas (list): List of regularization parameters to test
        """
        print(f"\nTraining regularized models with alphas: {alphas}")
        
        # Preprocess training data
        X_train_processed = self._preprocess_features(self.X_train)
        
        # Train Lasso models
        lasso_models = {}
        for alpha in alphas:
            lasso = Lasso(alpha=alpha, max_iter=10000)
            lasso.fit(X_train_processed, self.y_train)
            lasso_models[alpha] = lasso
        
        # Train Ridge models
        ridge_models = {}
        for alpha in alphas:
            ridge = Ridge(alpha=alpha, max_iter=10000)
            ridge.fit(X_train_processed, self.y_train)
            ridge_models[alpha] = ridge
        
        self.models['Lasso'] = lasso_models
        self.models['Ridge'] = ridge_models
        
        print("Regularized models trained successfully!")
        
        return lasso_models, ridge_models
    
    def evaluate_models(self):
        """
        Evaluate all trained models using various metrics.
        """
        print("\nEvaluating models...")
        
        # Preprocess test data
        X_test_processed = self._preprocess_features(self.X_test)
        
        results = {}
        
        # Evaluate Linear Regression
        if 'Linear' in self.models:
            linear_model = self.models['Linear']
            y_pred = linear_model.predict(X_test_processed)
            
            results['Linear'] = {
                'MSE': mean_squared_error(self.y_test, y_pred),
                'R2': r2_score(self.y_test, y_pred),
                'MAPE': mean_absolute_percentage_error(self.y_test, y_pred)
            }
        
        # Evaluate Lasso models
        if 'Lasso' in self.models:
            results['Lasso'] = {}
            for alpha, model in self.models['Lasso'].items():
                y_pred = model.predict(X_test_processed)
                results['Lasso'][alpha] = {
                    'MSE': mean_squared_error(self.y_test, y_pred),
                    'R2': r2_score(self.y_test, y_pred),
                    'MAPE': mean_absolute_percentage_error(self.y_test, y_pred)
                }
        
        # Evaluate Ridge models
        if 'Ridge' in self.models:
            results['Ridge'] = {}
            for alpha, model in self.models['Ridge'].items():
                y_pred = model.predict(X_test_processed)
                results['Ridge'][alpha] = {
                    'MSE': mean_squared_error(self.y_test, y_pred),
                    'R2': r2_score(self.y_test, y_pred),
                    'MAPE': mean_absolute_percentage_error(self.y_test, y_pred)
                }
        
        return results
    
    def cross_validate_models(self, alphas=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], cv=5):
        """
        Perform cross-validation to find optimal regularization parameters.
        
        Args:
            alphas (list): List of alpha values to test
            cv (int): Number of cross-validation folds
        """
        print(f"\nPerforming {cv}-fold cross-validation...")
        
        # Preprocess training data
        X_train_processed = self._preprocess_features(self.X_train)
        
        kf = KFold(n_splits=cv, shuffle=True, random_state=42)
        
        # Cross-validate Lasso
        lasso_scores = []
        for alpha in alphas:
            lasso = Lasso(alpha=alpha, max_iter=10000)
            scores = cross_val_score(lasso, X_train_processed, self.y_train, 
                                   cv=kf, scoring='neg_mean_absolute_percentage_error')
            lasso_scores.append(-scores.mean())
        
        # Cross-validate Ridge
        ridge_scores = []
        for alpha in alphas:
            ridge = Ridge(alpha=alpha, max_iter=10000)
            scores = cross_val_score(ridge, X_train_processed, self.y_train, 
                                   cv=kf, scoring='neg_mean_absolute_percentage_error')
            ridge_scores.append(-scores.mean())
        
        return alphas, lasso_scores, ridge_scores
    
    def visualize_results(self, alphas, lasso_scores, ridge_scores, results):
        """
        Create comprehensive visualizations of the analysis results.
        
        Args:
            alphas (list): List of alpha values
            lasso_scores (list): Cross-validation scores for Lasso
            ridge_scores (list): Cross-validation scores for Ridge
            results (dict): Model evaluation results
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Plot 1: Cross-validation scores
        axes[0, 0].plot(alphas, lasso_scores, marker='o', label='Lasso', linewidth=2)
        axes[0, 0].plot(alphas, ridge_scores, marker='s', label='Ridge', linewidth=2)
        axes[0, 0].set_xscale('log')
        axes[0, 0].set_xlabel('Alpha')
        axes[0, 0].set_ylabel('MAPE (Cross-Validation)')
        axes[0, 0].set_title('Cross-Validation Performance')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Coefficient comparison
        if 'Linear' in self.models:
            linear_coefs = self.models['Linear'].coef_
            feature_names = self._preprocess_features(self.X_train).columns
            
            axes[0, 1].barh(feature_names, linear_coefs, alpha=0.7, label='Linear')
            axes[0, 1].set_xlabel('Coefficient Value')
            axes[0, 1].set_title('Linear Regression Coefficients')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Lasso coefficients vs alpha
        if 'Lasso' in self.models:
            lasso_coefs = []
            for alpha in alphas:
                coefs = self.models['Lasso'][alpha].coef_
                lasso_coefs.append(coefs)
            
            lasso_coefs = np.array(lasso_coefs)
            for i, feature in enumerate(feature_names):
                axes[0, 2].plot(alphas, lasso_coefs[:, i], label=feature, linewidth=2)
            
            axes[0, 2].set_xscale('log')
            axes[0, 2].set_xlabel('Alpha')
            axes[0, 2].set_ylabel('Coefficient Value')
            axes[0, 2].set_title('Lasso Coefficients vs Alpha')
            axes[0, 2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Ridge coefficients vs alpha
        if 'Ridge' in self.models:
            ridge_coefs = []
            for alpha in alphas:
                coefs = self.models['Ridge'][alpha].coef_
                ridge_coefs.append(coefs)
            
            ridge_coefs = np.array(ridge_coefs)
            for i, feature in enumerate(feature_names):
                axes[1, 0].plot(alphas, ridge_coefs[:, i], label=feature, linewidth=2)
            
            axes[1, 0].set_xscale('log')
            axes[1, 0].set_xlabel('Alpha')
            axes[1, 0].set_ylabel('Coefficient Value')
            axes[1, 0].set_title('Ridge Coefficients vs Alpha')
            axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 5: Model comparison (MAPE)
        model_names = []
        mape_scores = []
        
        if 'Linear' in results:
            model_names.append('Linear')
            mape_scores.append(results['Linear']['MAPE'])
        
        # Add best Lasso and Ridge
        if 'Lasso' in results:
            best_lasso_alpha = min(results['Lasso'].keys(), 
                                 key=lambda x: results['Lasso'][x]['MAPE'])
            model_names.append(f'Lasso (α={best_lasso_alpha})')
            mape_scores.append(results['Lasso'][best_lasso_alpha]['MAPE'])
        
        if 'Ridge' in results:
            best_ridge_alpha = min(results['Ridge'].keys(), 
                                 key=lambda x: results['Ridge'][x]['MAPE'])
            model_names.append(f'Ridge (α={best_ridge_alpha})')
            mape_scores.append(results['Ridge'][best_ridge_alpha]['MAPE'])
        
        axes[1, 1].bar(model_names, mape_scores, color=['blue', 'red', 'green'], alpha=0.7)
        axes[1, 1].set_ylabel('MAPE')
        axes[1, 1].set_title('Model Comparison (MAPE)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        # Plot 6: Data distribution
        axes[1, 2].hist(self.df['charges'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1, 2].set_xlabel('Insurance Charges')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].set_title('Distribution of Insurance Charges')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def _preprocess_features(self, X):
        """
        Preprocess features for model training/prediction.
        
        Args:
            X (DataFrame): Input features
            
        Returns:
            DataFrame: Preprocessed features
        """
        X_processed = X.copy()
        
        # Encode categorical variables
        categorical_columns = ['sex', 'smoker', 'region']
        for column in categorical_columns:
            if column in X_processed.columns:
                X_processed[column] = self.label_encoders[column].transform(X_processed[column])
        
        # Scale numerical features
        numerical_columns = ['age', 'bmi', 'children']
        X_processed[numerical_columns] = self.scaler.transform(X_processed[numerical_columns])
        
        return X_processed
    
    def print_results(self, results):
        """
        Print detailed evaluation results.
        
        Args:
            results (dict): Model evaluation results
        """
        print("\n" + "=" * 80)
        print("MODEL EVALUATION RESULTS")
        print("=" * 80)
        
        # Linear Regression results
        if 'Linear' in results:
            print(f"\nLinear Regression:")
            print(f"  MSE:  {results['Linear']['MSE']:.2f}")
            print(f"  R²:   {results['Linear']['R2']:.4f}")
            print(f"  MAPE: {results['Linear']['MAPE']:.4f}")
        
        # Lasso results
        if 'Lasso' in results:
            print(f"\nLasso Regression:")
            print(f"{'Alpha':<10}{'MSE':<15}{'R²':<10}{'MAPE':<10}")
            print("-" * 50)
            for alpha, metrics in results['Lasso'].items():
                print(f"{alpha:<10}{metrics['MSE']:<15.2f}{metrics['R2']:<10.4f}{metrics['MAPE']:<10.4f}")
        
        # Ridge results
        if 'Ridge' in results:
            print(f"\nRidge Regression:")
            print(f"{'Alpha':<10}{'MSE':<15}{'R²':<10}{'MAPE':<10}")
            print("-" * 50)
            for alpha, metrics in results['Ridge'].items():
                print(f"{alpha:<10}{metrics['MSE']:<15.2f}{metrics['R2']:<10.4f}{metrics['MAPE']:<10.4f}")
        
        # Find best model
        best_model = None
        best_mape = float('inf')
        
        for model_type, model_results in results.items():
            if model_type == 'Linear':
                if model_results['MAPE'] < best_mape:
                    best_mape = model_results['MAPE']
                    best_model = 'Linear Regression'
            else:
                for alpha, metrics in model_results.items():
                    if metrics['MAPE'] < best_mape:
                        best_mape = metrics['MAPE']
                        best_model = f'{model_type} (α={alpha})'
        
        print(f"\nBest Model: {best_model} (MAPE: {best_mape:.4f})")


def main():
    """
    Main function to run the regularization analysis.
    """
    print("Starting Insurance Cost Prediction with Regularization Analysis...")
    
    # Initialize predictor
    predictor = InsuranceCostPredictor('InsuranceData.csv')
    
    # Load and explore data
    predictor.load_and_explore_data()
    
    # Preprocess data
    predictor.preprocess_data()
    
    # Split data
    predictor.split_data()
    
    # Train models
    predictor.train_baseline_model()
    alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    predictor.train_regularized_models(alphas)
    
    # Evaluate models
    results = predictor.evaluate_models()
    
    # Cross-validation
    alphas, lasso_scores, ridge_scores = predictor.cross_validate_models(alphas)
    
    # Visualize results
    predictor.visualize_results(alphas, lasso_scores, ridge_scores, results)
    
    # Print results
    predictor.print_results(results)
    
    print("\nAnalysis completed successfully!")


if __name__ == "__main__":
    main()
