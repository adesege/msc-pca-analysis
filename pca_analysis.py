import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
import os
warnings.filterwarnings('ignore')

class CancerDataAnalyzer:
    """
    PCA analysis for Anderson Cancer Center assignment
    """
    
    def __init__(self):
        self.dataset = None
        self.X = None
        self.y = None
        self.feature_list = None
        self.pca_data = None
        self.pca = None
        self.scaler = None
        
    def get_data(self):
        """Load cancer dataset"""
        print("Loading cancer dataset...")
        data = load_breast_cancer()
        self.X = data.data
        self.y = data.target
        self.feature_list = data.feature_names
        
        self.dataset = pd.DataFrame(self.X, columns=self.feature_list)
        self.dataset['diagnosis'] = self.y
        
        print(f"Dataset loaded: {self.dataset.shape}")
        print(f"Features: {len(self.feature_list)}")
        print(f"Samples: {len(self.dataset)}")
        return self.dataset
        
    def check_data(self):
        """Basic data exploration"""
        print("\n" + "="*45)
        print("DATA EXPLORATION")
        print("="*45)
        
        print(f"\nDataset info:")
        print(f"Records: {len(self.dataset)}")
        print(f"Features: {len(self.feature_list)}")
        print(f"Missing values: {self.dataset.isnull().sum().sum()}")
        
        print("\nTarget distribution:")
        counts = self.dataset['diagnosis'].value_counts()
        print(f"Malignant: {counts[0]} ({counts[0]/len(self.dataset)*100:.1f}%)")
        print(f"Benign: {counts[1]} ({counts[1]/len(self.dataset)*100:.1f}%)")
        
        return self.dataset.describe()
        
    def prepare_for_pca(self):
        """Standardize data for PCA"""
        print("\n" + "="*45)
        print("PREPARING DATA FOR PCA")
        print("="*45)
        
        X_features = self.dataset.drop('diagnosis', axis=1)
        y_target = self.dataset['diagnosis']
        
        # Need to standardize - different scales mess up PCA
        self.scaler = StandardScaler()
        X_standardized = self.scaler.fit_transform(X_features)
        
        print("Data standardized!")
        print(f"Standardized shape: {X_standardized.shape}")
        
        return X_standardized, y_target
        
    def do_pca_analysis(self, X_std):
        """Run PCA to reduce to 2 components"""
        print("\n" + "="*45)
        print("RUNNING PCA ANALYSIS")
        print("="*45)
        
        self.pca = PCA(n_components=2)
        self.pca_data = self.pca.fit_transform(X_std)
        
        print(f"Reduced from {X_std.shape[1]} to {self.pca_data.shape[1]} components")
        print(f"Component 1: {self.pca.explained_variance_ratio_[0]*100:.2f}% variance")
        print(f"Component 2: {self.pca.explained_variance_ratio_[1]*100:.2f}% variance")
        total_var = sum(self.pca.explained_variance_ratio_)
        print(f"Total: {total_var*100:.2f}% variance explained")
        
        self.check_component_makeup()
        return self.pca_data
        
    def check_component_makeup(self):
        """Check which features contribute most to each component"""
        print(f"\nComponent breakdown:")
        
        loadings = pd.DataFrame(
            self.pca.components_.T,
            columns=['Component_1', 'Component_2'],
            index=self.feature_list
        )
        
        print("\nTop 5 for Component 1:")
        comp1_top = loadings['Component_1'].abs().sort_values(ascending=False).head()
        for feature, loading in comp1_top.items():
            print(f"  {feature}: {loading:.3f}")
            
        print("\nTop 5 for Component 2:")
        comp2_top = loadings['Component_2'].abs().sort_values(ascending=False).head()
        for feature, loading in comp2_top.items():
            print(f"  {feature}: {loading:.3f}")
            
        return loadings
        
    def make_plots(self, y_target):
        """Create visualizations"""
        print("\n" + "="*45)
        print("CREATING VISUALIZATIONS")
        print("="*45)
        
        plt.style.use('default')
        fig, plots = plt.subplots(2, 2, figsize=(15, 11))
        fig.suptitle('Anderson Cancer Center - PCA Results', 
                    fontsize=15, fontweight='bold', y=0.98)
        
        # PCA scatter plot
        colors = ['red' if diag == 0 else 'green' for diag in y_target]
        plots[0, 0].scatter(self.pca_data[:, 0], self.pca_data[:, 1], 
                           c=colors, alpha=0.6, s=25)
        plots[0, 0].set_xlabel(f'Component 1 ({self.pca.explained_variance_ratio_[0]*100:.1f}%)')
        plots[0, 0].set_ylabel(f'Component 2 ({self.pca.explained_variance_ratio_[1]*100:.1f}%)')
        plots[0, 0].set_title('Cancer Data in 2D')
        plots[0, 0].grid(True, alpha=0.3)
        plots[0, 0].legend(['Malignant', 'Benign'], loc='upper right')
        
        # Variance explained
        var_explained = self.pca.explained_variance_ratio_
        bars = plots[0, 1].bar(['Comp 1', 'Comp 2'], var_explained, color=['lightblue', 'orange'])
        plots[0, 1].set_ylabel('Variance Explained')
        plots[0, 1].set_title('Component Importance')
        plots[0, 1].grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars, var_explained):
            height = bar.get_height()
            plots[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01, 
                          f'{value*100:.1f}%', ha='center', fontweight='bold')
        
        # Feature contributions
        loadings_df = pd.DataFrame(
            self.pca.components_,
            columns=self.feature_list,
            index=['Component 1', 'Component 2']
        )
        
        top_features = abs(loadings_df).max(axis=0).nlargest(10).index
        sns.heatmap(loadings_df[top_features], annot=True, cmap='RdBu_r', center=0,
                   ax=plots[1, 0], cbar_kws={'label': 'Weight'}, fmt='.3f')
        plots[1, 0].set_title('Top 10 Feature Contributions')
        plots[1, 0].set_xlabel('Features')
        
        # Cumulative variance
        cumulative_var = np.cumsum(var_explained)
        plots[1, 1].plot(range(1, len(cumulative_var)+1), cumulative_var, 'bo-', linewidth=2, markersize=8)
        plots[1, 1].set_xlabel('Components')
        plots[1, 1].set_ylabel('Cumulative Variance')
        plots[1, 1].set_title('Cumulative Variance Explained')
        plots[1, 1].grid(True, alpha=0.3)
        plots[1, 1].set_ylim(0, 1)
        
        for i, value in enumerate(cumulative_var):
            plots[1, 1].text(i+1, value + 0.02, f'{value*100:.1f}%', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results/pca_visualization.png', dpi=300, bbox_inches='tight')
        print("Saved to results/pca_visualization.png")
        plt.close()
        
    def try_logistic_regression(self, y_target):
        """Test prediction with 2 components"""
        print("\n" + "="*45)
        print("LOGISTIC REGRESSION")
        print("="*45)
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.pca_data, y_target, test_size=0.2, random_state=42, stratify=y_target
        )
        
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, predictions, target_names=['Malignant', 'Benign']))
        
        conf_matrix = confusion_matrix(y_test, predictions)
        print(f"\nConfusion Matrix:")
        print(f"Predicted ->  Malignant  Benign")
        print(f"Malignant        {conf_matrix[0,0]:3d}     {conf_matrix[0,1]:3d}")
        print(f"Benign           {conf_matrix[1,0]:3d}     {conf_matrix[1,1]:3d}")
        
        return model, accuracy
        
    def run_full_analysis(self):
        """Run the complete analysis"""
        print("ANDERSON CANCER CENTER - PCA ANALYSIS")
        print("="*45)
        
        os.makedirs('results', exist_ok=True)
        
        try:
            # Load and explore data
            self.get_data()
            self.check_data()
            
            # Prepare for PCA
            X_standardized, y_target = self.prepare_for_pca()
            
            # Run PCA analysis
            self.do_pca_analysis(X_standardized)
            
            # Create visualizations
            self.make_plots(y_target)
            
            # Logistic regression
            self.try_logistic_regression(y_target)
            
            total_variance = sum(self.pca.explained_variance_ratio_) * 100
            
            print("\n" + "="*45)
            print("ANALYSIS COMPLETE!")
            print("="*45)
            print("Generated: results/pca_visualization.png")
            print(f"Reduced {len(self.feature_list)} features to 2 components")
            print(f"Captured {total_variance:.1f}% of variance")
            print(f"Analyzed {len(self.dataset)} patient records")
            
            return True
            
        except Exception as e:
            print(f"Error: {str(e)}")
            return False

if __name__ == "__main__":
    analyzer = CancerDataAnalyzer()
    success = analyzer.run_full_analysis()
    
    if success:
        print("\nAnalysis completed successfully!")
    else:
        print("\nAnalysis failed. Check errors above.")
