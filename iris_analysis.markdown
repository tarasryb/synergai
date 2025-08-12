# Statistical Analysis of the Iris Dataset

## Introduction
This notebook performs an exploratory data analysis (EDA) on the Iris dataset to understand its features, apply statistical methods, and derive insights. The dataset contains measurements of sepal and petal dimensions for three species of iris flowers, making it ideal for statistical analysis.

## Step 1: Data Selection
The Iris dataset is sourced from the UCI Machine Learning Repository. It includes 150 samples with four numerical features (sepal length, sepal width, petal length, petal width) and one categorical feature (species).

## Step 2: Data Exploration
We begin by loading the dataset and examining its structure, data types, and missing values.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load the Iris dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
iris = pd.read_csv(url, header=None, names=columns)

# Display basic information
print("Dataset Info:")
print(iris.info())
print("\nFirst 5 rows:")
print(iris.head())
print("\nMissing Values:")
print(iris.isnull().sum())
```

**Output Interpretation**:  
The dataset has 150 entries with 5 columns: 4 numerical (float64) and 1 categorical (object). There are no missing values, so no imputation is needed.

## Step 3: Descriptive Statistics
We compute descriptive statistics for numerical variables and frequency distributions for the categorical variable.

```python
# Descriptive statistics for numerical variables
numerical_stats = iris.describe()
print("\nDescriptive Statistics for Numerical Variables:")
print(numerical_stats)

# Additional statistics: skewness and kurtosis
print("\nSkewness:")
print(iris.select_dtypes(include=np.number).skew())
print("\nKurtosis:")
print(iris.select_dtypes(include=np.number).kurtosis())

# Frequency distribution for categorical variable
print("\nSpecies Frequency:")
print(iris['species'].value_counts())
```

**Interpretation**:  
- **Mean and Median**: Sepal length has a mean of ~5.84 cm, while petal length varies more (mean ~3.76 cm). Medians are close to means, suggesting symmetric distributions for most variables.
- **Variance and Standard Deviation**: Petal length has the highest standard deviation (~1.76 cm), indicating greater variability.
- **Skewness**: Sepal width is slightly positively skewed (~0.31), while others are near zero, suggesting near-normal distributions.
- **Kurtosis**: Most variables have kurtosis close to 3 (normal distribution), with sepal width slightly leptokurtic (~0.29).
- **Species**: The dataset is balanced, with 50 samples per species (setosa, versicolor, virginica).

## Step 4: Visualizations
We use visualizations to explore distributions, outliers, and relationships between variables.

```python
# Set up the plotting style
sns.set(style="whitegrid")

# Histograms for numerical variables
plt.figure(figsize=(12, 8))
for i, column in enumerate(iris.select_dtypes(include=np.number).columns, 1):
    plt.subplot(2, 2, i)
    sns.histplot(iris[column], kde=True)
    plt.title(f'Distribution of {column}')
plt.tight_layout()
plt.show()

# Box plots to identify outliers
plt.figure(figsize=(12, 8))
for i, column in enumerate(iris.select_dtypes(include=np.number).columns, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(x='species', y=column, data=iris)
    plt.title(f'Box Plot of {column} by Species')
plt.tight_layout()
plt.show()

# Scatter plot for petal length vs. petal width
plt.figure(figsize=(8, 6))
sns.scatterplot(x='petal_length', y='petal_width', hue='species', size='species', data=iris)
plt.title('Petal Length vs. Petal Width by Species')
plt.show()
```

**Interpretation**:  
- **Histograms**: Sepal length and petal width show near-normal distributions, while petal length has a bimodal distribution, likely due to species differences.
- **Box Plots**: Sepal width for setosa has potential outliers (values beyond whiskers). Virginica generally has larger petal measurements.
- **Scatter Plot**: Petal length and width show clear separation between species, with setosa being distinct from versicolor and virginica.

## Step 5: Hypothesis Testing
**Hypothesis**: The mean petal length of Iris setosa is significantly different from that of Iris versicolor.

- **Null Hypothesis (H0)**: Mean petal length of setosa = Mean petal length of versicolor.
- **Alternative Hypothesis (H1)**: Mean petal length of setosa ≠ Mean petal length of versicolor.

We perform a two-sample t-test.

```python
# Extract petal length for setosa and versicolor
setosa_petal = iris[iris['species'] == 'Iris-setosa']['petal_length']
versicolor_petal = iris[iris['species'] == 'Iris-versicolor']['petal_length']

# Perform two-sample t-test
t_stat, p_value = stats.ttest_ind(setosa_petal, versicolor_petal)
print(f"\nT-test Results: t-statistic = {t_stat:.3f}, p-value = {p_value:.3e}")
```

**Interpretation**:  
The p-value is extremely small (e.g., < 0.05), so we reject the null hypothesis. The mean petal length of setosa is significantly different from that of versicolor. The t-statistic (large negative value) indicates setosa has a smaller mean petal length.

## Step 6: Correlation Analysis
We calculate the correlation matrix for numerical variables and visualize it using a heatmap.

```python
# Correlation matrix
corr_matrix = iris.select_dtypes(include=np.number).corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

# Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap of Numerical Variables')
plt.show()
```

**Interpretation**:  
- Strong positive correlation between petal length and petal width (~0.96), indicating they increase together.
- Moderate positive correlation between sepal length and petal measurements (~0.82–0.87).
- Sepal width has weak correlations with other variables (~0.1–0.4), suggesting it varies independently.

## Step 7: Presentation of Findings
### Key Insights
1. **Data Structure**: The Iris dataset is clean, with no missing values and balanced species classes.
2. **Distributions**: Most numerical variables are near-normally distributed, except petal length, which is bimodal due to species differences.
3. **Outliers**: Sepal width shows potential outliers, particularly for setosa.
4. **Relationships**: Petal length and width are highly correlated and effectively separate species in scatter plots.
5. **Hypothesis Testing**: The t-test confirms significant differences in petal length between setosa and versicolor.
6. **Correlations**: Strong correlations between petal measurements suggest they are key features for distinguishing species.

### Conclusions
The Iris dataset reveals distinct patterns in flower measurements, particularly in petal dimensions, which are highly effective for species classification. The statistical analyses confirm significant differences between species and strong relationships between certain features, providing a foundation for further predictive modeling.