import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import os

def load_and_explore_data():
    """
    Loads the Iris dataset, explores its structure, and handles missing values.
    Returns the DataFrame for further analysis.
    """
    try:
        # Load Iris dataset from sklearn
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

        # Display first few rows
        print("First 5 rows of the dataset:")
        print(df.head())
        print("\nDataset Info:")
        print(df.info())
        
        # Check for missing values
        print("\nMissing Values:")
        print(df.isnull().sum())
        
        # Since Iris dataset is clean, no need for filling/dropping, but included for completeness
        if df.isnull().any().any():
            print("Cleaning missing values by dropping rows with NaN...")
            df = df.dropna()
        
        return df

    except Exception as e:
        print(f"Error loading dataset: {str(e)}")
        return None

def basic_analysis(df):
    """
    Performs basic statistical analysis and group-based analysis.
    Prints results and returns grouped data.
    """
    try:
        # Basic statistics
        print("\nBasic Statistics for Numerical Columns:")
        print(df.describe())
        
        # Group by species and compute mean for numerical columns
        grouped_means = df.groupby('species').mean()
        print("\nMean Values by Species:")
        print(grouped_means)
        
        # Observations
        print("\nObservations:")
        print("- Setosa has the smallest average sepal length and petal length.")
        print("- Virginica tends to have the largest average measurements across all features.")
        print("- Versicolor falls between Setosa and Virginica in most measurements.")
        
        return grouped_means
    
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        return None

def create_visualizations(df):
    """
    Creates four different visualizations: line, bar, histogram, and scatter plot.
    Saves plots to a directory and displays them.
    """
    try:
        # Create directory for saving plots
        save_dir = "Iris_Plots"
        os.makedirs(save_dir, exist_ok=True)
        
        # Set seaborn style for better visuals
        sns.set(style="whitegrid")
        
        # 1. Line Chart: Mean feature values per species
        plt.figure(figsize=(10, 6))
        grouped_means = df.groupby('species').mean()
        for column in grouped_means.columns:
            plt.plot(grouped_means.index, grouped_means[column], marker='o', label=column)
        plt.title("Mean Feature Values Across Iris Species")
        plt.xlabel("Species")
        plt.ylabel("Mean Value (cm)")
        plt.legend()
        plt.savefig(os.path.join(save_dir, "line_chart.png"))
        plt.show()
        
        # 2. Bar Chart: Average petal length per species
        plt.figure(figsize=(8, 6))
        sns.barplot(x='species', y='petal length (cm)', data=df)
        plt.title("Average Petal Length by Species")
        plt.xlabel("Species")
        plt.ylabel("Petal Length (cm)")
        plt.savefig(os.path.join(save_dir, "bar_chart.png"))
        plt.show()
        
        # 3. Histogram: Distribution of sepal length
        plt.figure(figsize=(8, 6))
        sns.histplot(data=df, x='sepal length (cm)', bins=20, kde=True)
        plt.title("Distribution of Sepal Length")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Frequency")
        plt.savefig(os.path.join(save_dir, "histogram.png"))
        plt.show()
        
        # 4. Scatter Plot: Sepal length vs. Petal length
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', style='species')
        plt.title("Sepal Length vs. Petal Length by Species")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Petal Length (cm)")
        plt.legend()
        plt.savefig(os.path.join(save_dir, "scatter_plot.png"))
        plt.show()
        
    except Exception as e:
        print(f"Error creating visualizations: {str(e)}")

def main():
    # Load and explore data
    df = load_and_explore_data()
    if df is None:
        return
    
    # Perform basic analysis
    grouped_means = basic_analysis(df)
    if grouped_means is None:
        return
    
    # Create visualizations
    create_visualizations(df)

if __name__ == "__main__":
    main()