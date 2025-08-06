# Anderson Cancer Center PCA Analysis

Principal Component Analysis implementation for cancer dataset dimensionality reduction.

## Overview

This project performs PCA analysis on the breast cancer dataset from scikit-learn to reduce 30 features to 2 principal components. Includes bonus logistic regression for classification.

## Requirements

- Python 3.7+
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn

## Installation

1. Create and activate virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Make sure your virtual environment is activated:

```bash
source venv/bin/activate
```

Run the analysis:

```bash
python pca_analysis.py
```

This will:

1. Load the breast cancer dataset from sklearn
2. Perform PCA reduction to 2 components
3. Generate visualizations
4. Run logistic regression (bonus)
5. Save results to `results/` folder

## Output

- `results/pca_visualization.png` - Charts showing PCA results
- Console output with variance explained and component analysis

## Results Summary

- **Original features:** 30 medical measurements
- **Reduced components:** 2
- **Variance explained:** ~63% total
- **Classification accuracy:** >90% with logistic regression
