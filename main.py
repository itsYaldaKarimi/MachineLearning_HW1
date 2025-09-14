"""
Main script for Machine Learning HW1 - Supervised Learning Project

This script runs both the polynomial regression analysis and regularization analysis
to demonstrate key concepts in supervised machine learning.

Author: Yalda Karimi (403011148)
Course: Machine Learning - Sharif University, Fall 2024
"""

import sys
import os
from polynomial_regression import main as run_polynomial_analysis
from regularization_analysis import main as run_regularization_analysis


def print_banner():
    """Print a welcome banner for the project."""
    print("=" * 80)
    print("🤖 MACHINE LEARNING - SUPERVISED LEARNING PROJECT")
    print("=" * 80)
    print("📚 Course: Machine Learning - Computer Engineering Department")
    print("🎓 Student: Yalda Karimi (403011148)")
    print("📅 Fall 2024 - Sharif University")
    print("=" * 80)
    print()


def check_data_files():
    """Check if required data files exist."""
    required_files = ['InsuranceData.csv', 'InsuranceData_test.csv']
    missing_files = []
    
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("❌ Missing required data files:")
        for file in missing_files:
            print(f"   - {file}")
        print("\nPlease ensure all data files are in the current directory.")
        return False
    
    print("✅ All required data files found!")
    return True


def main():
    """Main function to run the complete analysis."""
    print_banner()
    
    # Check if data files exist
    if not check_data_files():
        print("\nExiting...")
        sys.exit(1)
    
    print("\n🚀 Starting Machine Learning Analysis...")
    print("\nThis project includes two main parts:")
    print("1. 📈 Polynomial Regression & Bias-Variance Tradeoff")
    print("2. 🎯 Regularization Analysis (L1/L2)")
    print()
    
    try:
        # Part 1: Polynomial Regression Analysis
        print("=" * 60)
        print("PART 1: POLYNOMIAL REGRESSION & BIAS-VARIANCE TRADEOFF")
        print("=" * 60)
        print("📊 Analyzing how model complexity affects performance...")
        print("🔬 Creating synthetic data and testing polynomial degrees 2-9...")
        print()
        
        run_polynomial_analysis()
        
        print("\n" + "=" * 60)
        print("✅ Part 1 completed successfully!")
        print("=" * 60)
        
        # Part 2: Regularization Analysis
        print("\n" + "=" * 60)
        print("PART 2: REGULARIZATION ANALYSIS")
        print("=" * 60)
        print("🏥 Predicting insurance costs using real-world data...")
        print("⚖️ Comparing L1 (Lasso) and L2 (Ridge) regularization...")
        print()
        
        run_regularization_analysis()
        
        print("\n" + "=" * 60)
        print("✅ Part 2 completed successfully!")
        print("=" * 60)
        
        # Summary
        print("\n" + "🎉" * 20)
        print("🎉 ANALYSIS COMPLETED SUCCESSFULLY! 🎉")
        print("🎉" * 20)
        print()
        print("📋 Summary of what was accomplished:")
        print("   ✅ Generated synthetic polynomial data with noise")
        print("   ✅ Analyzed bias-variance tradeoff across different model complexities")
        print("   ✅ Implemented L1 (Lasso) and L2 (Ridge) regularization")
        print("   ✅ Evaluated models using multiple metrics (MSE, R², MAPE)")
        print("   ✅ Performed cross-validation for robust model selection")
        print("   ✅ Created comprehensive visualizations")
        print("   ✅ Demonstrated key concepts in supervised learning")
        print()
        print("📚 Key Learning Outcomes:")
        print("   • Understanding of bias-variance tradeoff")
        print("   • Practical experience with regularization techniques")
        print("   • Model evaluation and selection strategies")
        print("   • Feature engineering and preprocessing")
        print("   • Data visualization for model interpretation")
        print()
        print("🔗 Check the generated plots and results above!")
        print("📖 See README.md for detailed project documentation.")
        
    except Exception as e:
        print(f"\n❌ An error occurred during analysis: {str(e)}")
        print("Please check your data files and dependencies.")
        sys.exit(1)


if __name__ == "__main__":
    main()
