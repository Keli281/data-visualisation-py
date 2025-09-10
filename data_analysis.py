import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import requests
import os

# Download the iris.csv file if it doesn't exist
def download_iris_data():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
    filename = "iris.csv"
    
    if not os.path.exists(filename):
        print("Downloading iris.csv file...")
        try:
            response = requests.get(url)
            response.raise_for_status()  # Check if the request was successful
            
            with open(filename, 'wb') as f:
                f.write(response.content)
            print("iris.csv downloaded successfully!")
            return True
        except Exception as e:
            print(f"Error downloading file: {e}")
            print("Using seaborn's built-in iris dataset instead.")
            return False
    else:
        print("iris.csv already exists in the directory.")
        return True

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 6)

# Download the file
download_successful = download_iris_data()

# Task 1: Load and Explore the Dataset
def load_and_explore_data():
    print("=" * 50)
    print("TASK 1: LOAD AND EXPLORE DATASET")
    print("=" * 50)
    
    # Load the dataset
    if download_successful:
        try:
            df = pd.read_csv('iris.csv')
            print("Dataset loaded from iris.csv file!")
        except:
            print("Error reading iris.csv. Using seaborn's built-in dataset.")
            df = sns.load_dataset('iris')
    else:
        df = sns.load_dataset('iris')
        print("Using seaborn's built-in iris dataset.")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Display dataset information
    print("\nDataset information:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Check data types
    print("\nData types:")
    print(df.dtypes)
    
    # Check for missing values
    print("\nMissing values in each column:")
    print(df.isnull().sum())
    
    # Clean the dataset (handle missing values if any)
    if df.isnull().sum().sum() > 0:
        print("\nCleaning dataset...")
        df_cleaned = df.dropna()
        print(f"Removed {len(df) - len(df_cleaned)} rows with missing values")
    else:
        print("\nNo missing values found. Dataset is clean!")
        df_cleaned = df
    
    return df_cleaned

# Task 2: Basic Data Analysis
def perform_data_analysis(df):
    print("\n" + "=" * 50)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 50)
    
    # Basic statistics for numerical columns
    print("Basic statistics for numerical columns:")
    print(df.describe())
    
    # Group by species and compute mean of numerical columns
    if 'species' in df.columns:
        print("\nMean values by species:")
        grouped = df.groupby('species').mean()
        print(grouped)
        
        # Identify interesting patterns
        print("\nInteresting findings:")
        for col in grouped.columns:
            max_species = grouped[col].idxmax()
            min_species = grouped[col].idxmin()
            print(f"- {max_species} has the highest {col} ({grouped[col].max():.2f})")
            print(f"- {min_species} has the lowest {col} ({grouped[col].min():.2f})")
    
    return df

# Task 3: Data Visualization
def create_visualizations(df):
    print("\n" + "=" * 50)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 50)
    
    # Create a 2x2 grid of subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')
    
    # 1. Line chart (using index as pseudo-time for sepal_length)
    axes[0, 0].plot(df.index, df['sepal_length'], color='steelblue')
    axes[0, 0].set_title('Sepal Length Trend (by Index)')
    axes[0, 0].set_xlabel('Index')
    axes[0, 0].set_ylabel('Sepal Length (cm)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Bar chart (average petal length by species)
    if 'species' in df.columns:
        avg_petal_length = df.groupby('species')['petal_length'].mean()
        axes[0, 1].bar(avg_petal_length.index, avg_petal_length.values, 
                      color=['steelblue', 'lightcoral', 'mediumseagreen'])
        axes[0, 1].set_title('Average Petal Length by Species')
        axes[0, 1].set_xlabel('Species')
        axes[0, 1].set_ylabel('Petal Length (cm)')
    
    # 3. Histogram (distribution of sepal width)
    axes[1, 0].hist(df['sepal_width'], bins=15, alpha=0.7, color='purple', edgecolor='black')
    axes[1, 0].set_title('Distribution of Sepal Width')
    axes[1, 0].set_xlabel('Sepal Width (cm)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Scatter plot (sepal length vs petal length)
    if 'species' in df.columns:
        scatter = axes[1, 1].scatter(df['sepal_length'], df['petal_length'], 
                                    c=pd.factorize(df['species'])[0],
                                    alpha=0.7, cmap='viridis')
        axes[1, 1].set_title('Sepal Length vs Petal Length')
        axes[1, 1].set_xlabel('Sepal Length (cm)')
        axes[1, 1].set_ylabel('Petal Length (cm)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add legend for species
        legend_labels = df['species'].unique()
        handles = [plt.Line2D([0], [0], marker='o', color='w', 
                             markerfacecolor=plt.cm.viridis(i/len(legend_labels)), 
                             markersize=10) for i in range(len(legend_labels))]
        axes[1, 1].legend(handles, legend_labels, title='Species')
    else:
        axes[1, 1].scatter(df['sepal_length'], df['petal_length'], alpha=0.7)
        axes[1, 1].set_title('Sepal Length vs Petal Length')
        axes[1, 1].set_xlabel('Sepal Length (cm)')
        axes[1, 1].set_ylabel('Petal Length (cm)')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualizations created successfully!")
    print("Plot saved as 'iris_analysis_visualizations.png'")

# Main function
def main():
    print("IRIS DATASET ANALYSIS WITH PANDAS AND MATPLOTLIB")
    print("=" * 60)
    
    # Task 1: Load and explore data
    df = load_and_explore_data()
    
    # Task 2: Perform data analysis
    perform_data_analysis(df)
    
    # Task 3: Create visualizations
    create_visualizations(df)
    
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 50)

if __name__ == "__main__":
    main()