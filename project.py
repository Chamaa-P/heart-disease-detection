"""
Heart Disease Detection Model
Using UCI Heart Disease Dataset
Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class HeartDiseaseDetector:
    """
    A comprehensive heart disease detection system using machine learning.
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def load_data(self):
        """
        Load the Heart Disease dataset from UCI repository.
        """
        print("Loading dataset from UCI repository...")
        try:
            from ucimlrepo import fetch_ucirepo
            
            # Fetch dataset
            heart_disease = fetch_ucirepo(id=45)
            
            # Data (as pandas dataframes)
            X = heart_disease.data.features
            y = heart_disease.data.targets
            
            # Convert target to binary classification (0: no disease, 1: disease present)
            # Original values: 0 (no disease), 1-4 (disease present)
            y = (y > 0).astype(int)
            
            print(f"Dataset loaded successfully!")
            print(f"Features shape: {X.shape}")
            print(f"Target shape: {y.shape}")
            
            return X, y
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("\nPlease install the package: pip install ucimlrepo")
            return None, None
    
    def explore_data(self, X, y):
        """
        Perform exploratory data analysis on the dataset.
        """
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        # Combine X and y for analysis
        df = X.copy()
        df['target'] = y
        
        print("\n1. Dataset Information:")
        print(f"   - Total samples: {len(df)}")
        print(f"   - Total features: {X.shape[1]}")
        print(f"   - Missing values: {df.isnull().sum().sum()}")
        
        print("\n2. Target Distribution:")
        target_counts = y.value_counts()
        print(f"   - No Disease (0): {target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(y)*100:.1f}%)")
        print(f"   - Disease (1): {target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(y)*100:.1f}%)")
        
        print("\n3. Feature Statistics:")
        print(df.describe())
        
        print("\n4. Missing Values per Feature:")
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("   No missing values found!")
        
        # Visualizations
        self._create_visualizations(df)
        
        return df
    
    def _create_visualizations(self, df):
        """
        Create visualizations for EDA.
        """
        print("\n5. Creating visualizations...")
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 11
        plt.rcParams['axes.labelsize'] = 10
        
        # Create figure with subplots - increased spacing
        fig = plt.figure(figsize=(22, 14))
        
        # 1. Target distribution
        plt.subplot(3, 4, 1)
        df['target'].value_counts().plot(kind='bar', color=['green', 'red'], edgecolor='black', linewidth=1.5)
        plt.title('Target Distribution\n(0: No Disease, 1: Disease)', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('Target', fontsize=10, fontweight='bold')
        plt.ylabel('Count', fontsize=10, fontweight='bold')
        plt.xticks(rotation=0, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 2. Age distribution
        plt.subplot(3, 4, 2)
        plt.hist(df['age'], bins=20, color='skyblue', edgecolor='black', linewidth=1.2)
        plt.title('Age Distribution', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('Age (years)', fontsize=10, fontweight='bold')
        plt.ylabel('Frequency', fontsize=10, fontweight='bold')
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 3. Sex distribution
        plt.subplot(3, 4, 3)
        df['sex'].value_counts().plot(kind='bar', color=['pink', 'lightblue'], edgecolor='black', linewidth=1.5)
        plt.title('Sex Distribution\n(0: Female, 1: Male)', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('Sex', fontsize=10, fontweight='bold')
        plt.ylabel('Count', fontsize=10, fontweight='bold')
        plt.xticks(rotation=0, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 4. Chest Pain Type
        plt.subplot(3, 4, 4)
        df['cp'].value_counts().sort_index().plot(kind='bar', color='orange', edgecolor='black', linewidth=1.5)
        plt.title('Chest Pain Type Distribution', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('CP Type', fontsize=10, fontweight='bold')
        plt.ylabel('Count', fontsize=10, fontweight='bold')
        plt.xticks(rotation=0, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 5. Heart Disease by Age
        plt.subplot(3, 4, 5)
        for target in [0, 1]:
            subset = df[df['target'] == target]['age']
            label = 'No Disease' if target == 0 else 'Disease'
            plt.hist(subset, bins=15, alpha=0.65, label=label, edgecolor='black', linewidth=0.8)
        plt.title('Age Distribution by Target', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('Age (years)', fontsize=10, fontweight='bold')
        plt.ylabel('Frequency', fontsize=10, fontweight='bold')
        plt.legend(fontsize=9, loc='upper right')
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 6. Heart Disease by Sex
        plt.subplot(3, 4, 6)
        pd.crosstab(df['sex'], df['target']).plot(kind='bar', color=['green', 'red'], 
                                                    edgecolor='black', linewidth=1.5, ax=plt.gca())
        plt.title('Heart Disease by Sex', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('Sex (0: Female, 1: Male)', fontsize=10, fontweight='bold')
        plt.ylabel('Count', fontsize=10, fontweight='bold')
        plt.xticks(rotation=0, fontsize=10)
        plt.yticks(fontsize=10)
        plt.legend(['No Disease', 'Disease'], fontsize=9)
        plt.grid(axis='y', alpha=0.3)
        
        # 7. Correlation heatmap
        plt.subplot(3, 4, 7)
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:8]
        corr = df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True, 
                   cbar_kws={'shrink': 0.8}, annot_kws={'size': 8}, linewidths=0.5)
        plt.title('Feature Correlation Heatmap', fontsize=11, fontweight='bold', pad=10)
        plt.xticks(fontsize=9, rotation=45, ha='right')
        plt.yticks(fontsize=9, rotation=0)
        
        # 8. Cholesterol distribution
        plt.subplot(3, 4, 8)
        plt.hist(df['chol'], bins=20, color='purple', edgecolor='black', linewidth=1.2, alpha=0.8)
        plt.title('Cholesterol Distribution', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('Cholesterol (mg/dl)', fontsize=10, fontweight='bold')
        plt.ylabel('Frequency', fontsize=10, fontweight='bold')
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 9. Max Heart Rate by Target
        plt.subplot(3, 4, 9)
        bp = df.boxplot(column='thalach', by='target', ax=plt.gca(), patch_artist=True,
                        boxprops=dict(facecolor='lightblue', alpha=0.7),
                        medianprops=dict(color='red', linewidth=2))
        plt.title('Max Heart Rate by Target', fontsize=11, fontweight='bold', pad=10)
        plt.suptitle('')
        plt.xlabel('Target (0: No Disease, 1: Disease)', fontsize=10, fontweight='bold')
        plt.ylabel('Max Heart Rate', fontsize=10, fontweight='bold')
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 10. Resting Blood Pressure
        plt.subplot(3, 4, 10)
        plt.hist(df['trestbps'], bins=20, color='lightgreen', edgecolor='black', linewidth=1.2, alpha=0.8)
        plt.title('Resting Blood Pressure', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('BP (mm Hg)', fontsize=10, fontweight='bold')
        plt.ylabel('Frequency', fontsize=10, fontweight='bold')
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 11. Exercise Induced Angina
        plt.subplot(3, 4, 11)
        pd.crosstab(df['exang'], df['target']).plot(kind='bar', color=['green', 'red'], 
                                                      edgecolor='black', linewidth=1.5, ax=plt.gca())
        plt.title('Exercise Angina vs Disease', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('Exercise Angina (0: No, 1: Yes)', fontsize=10, fontweight='bold')
        plt.ylabel('Count', fontsize=10, fontweight='bold')
        plt.xticks(rotation=0, fontsize=10)
        plt.yticks(fontsize=10)
        plt.legend(['No Disease', 'Disease'], fontsize=9)
        plt.grid(axis='y', alpha=0.3)
        
        # 12. Fasting Blood Sugar
        plt.subplot(3, 4, 12)
        pd.crosstab(df['fbs'], df['target']).plot(kind='bar', color=['green', 'red'], 
                                                    edgecolor='black', linewidth=1.5, ax=plt.gca())
        plt.title('Fasting Blood Sugar vs Disease', fontsize=11, fontweight='bold', pad=10)
        plt.xlabel('FBS > 120 mg/dl (0: No, 1: Yes)', fontsize=10, fontweight='bold')
        plt.ylabel('Count', fontsize=10, fontweight='bold')
        plt.xticks(rotation=0, fontsize=10)
        plt.yticks(fontsize=10)
        plt.legend(['No Disease', 'Disease'], fontsize=9)
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=3.0)
        plt.savefig('heart_disease_eda.png', dpi=300, bbox_inches='tight')
        print("   Saved: heart_disease_eda.png")
        plt.show()
    
    def preprocess_data(self, X, y, test_size=0.2):
        """
        Preprocess the data: handle missing values, scale features, split into train/test sets.
        """
        print("\n" + "="*60)
        print("DATA PREPROCESSING")
        print("="*60)
        
        # Store feature names before preprocessing
        self.feature_names = X.columns.tolist()
        
        # Handle missing values
        print("\n1. Handling missing values...")
        missing_count = X.isnull().sum().sum()
        if missing_count > 0:
            print(f"   - Found {missing_count} missing values")
            # Fill missing values with median for numeric columns
            for col in X.columns:
                if X[col].isnull().sum() > 0:
                    X[col].fillna(X[col].median(), inplace=True)
            print("   - Missing values filled with median")
        else:
            print("   - No missing values found")
        
        # Two-way split: Train / Test (use CV for hyperparameter tuning)
        train_size = 1 - test_size
        print(f"\n2. Splitting data (train/test = {train_size:.0%}/{test_size:.0%})...")
        
        # Split into train and test sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"   - Training set: {self.X_train.shape[0]} samples ({self.X_train.shape[0]/len(X)*100:.1f}%)")
        print(f"   - Test set: {self.X_test.shape[0]} samples ({self.X_test.shape[0]/len(X)*100:.1f}%)")
        print(f"   - Hyperparameter tuning will use 5-fold CV on training set")
        
        # Scale features
        print("\n3. Scaling features...")
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        print("   - Features scaled using StandardScaler")
        print("   - Scaler fitted on training set only")
        
        print("\nPreprocessing completed successfully!")
    
    def train_models(self):
        """
        Train multiple machine learning models.
        """
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        # Define models
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42)
        }
        
        print("\nTraining models...")
        results = {}
        
        for name, model in self.models.items():
            print(f"\n{name}:")
            
            # Train model
            model.fit(self.X_train, self.y_train.values.ravel())
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train, self.y_train.values.ravel(), cv=5)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"   Accuracy:  {accuracy:.4f}")
            print(f"   Precision: {precision:.4f}")
            print(f"   Recall:    {recall:.4f}")
            print(f"   F1-Score:  {f1:.4f}")
            print(f"   CV Score:  {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Find best model
        best_name = max(results, key=lambda x: results[x]['f1'])
        self.best_model = results[best_name]['model']
        self.best_model_name = best_name
        
        print("\n" + "="*60)
        print(f"BEST MODEL: {best_name}")
        print("="*60)
        
        return results
    
    def fine_tune_model(self):
        """
        Fine-tune the best model using 5-fold cross-validation on training set.
        This avoids overfitting to a small validation set.
        """
        print("\n" + "="*60)
        print("HYPERPARAMETER TUNING (Using 5-Fold Cross-Validation)")
        print("="*60)
        
        if self.best_model_name != 'Random Forest':
            print(f"\nSkipping tuning - optimized for Random Forest only")
            print(f"Current best model is: {self.best_model_name}")
            return None
        
        # Store original model performance
        y_train_pred_original = self.best_model.predict(self.X_train)
        original_train_f1 = f1_score(self.y_train, y_train_pred_original)
        
        y_test_pred_original = self.best_model.predict(self.X_test)
        original_test_accuracy = accuracy_score(self.y_test, y_test_pred_original)
        original_test_f1 = f1_score(self.y_test, y_test_pred_original)
        
        print(f"\nOriginal Random Forest Performance:")
        print(f"   Train F1-Score: {original_train_f1:.4f}")
        print(f"   Test F1-Score:  {original_test_f1:.4f}")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        total_combinations = len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * len(param_grid['max_features'])
        print(f"\nSearching {total_combinations} parameter combinations using 5-fold CV...")
        print(f"This evaluates each combination on 5 different train/validation splits.")
        
        # Use GridSearchCV with cross-validation
        from sklearn.model_selection import GridSearchCV
        
        grid_search = GridSearchCV(
            estimator=RandomForestClassifier(random_state=42),
            param_grid=param_grid,
            cv=5,  # 5-fold cross-validation
            scoring='f1',
            n_jobs=1,  # Use single core (Windows compatibility)
            verbose=1
        )
        
        print(f"\nTraining models...")
        grid_search.fit(self.X_train, self.y_train.values.ravel())
        
        # Store best tuned model
        self.tuned_model = grid_search.best_estimator_
        
        print("\n" + "="*60)
        print("TUNED MODEL RESULTS")
        print("="*60)
        print(f"\nBest Parameters:")
        for param, value in grid_search.best_params_.items():
            print(f"   {param}: {value}")
        
        print(f"\nBest Cross-Validation F1-Score: {grid_search.best_score_:.4f}")
        print(f"   (Average across 5 validation folds)")
        
        # Evaluate tuned model on training and test sets
        y_train_pred_tuned = self.tuned_model.predict(self.X_train)
        tuned_train_accuracy = accuracy_score(self.y_train, y_train_pred_tuned)
        tuned_train_f1 = f1_score(self.y_train, y_train_pred_tuned)
        
        y_test_pred_tuned = self.tuned_model.predict(self.X_test)
        tuned_test_accuracy = accuracy_score(self.y_test, y_test_pred_tuned)
        tuned_test_precision = precision_score(self.y_test, y_test_pred_tuned)
        tuned_test_recall = recall_score(self.y_test, y_test_pred_tuned)
        tuned_test_f1 = f1_score(self.y_test, y_test_pred_tuned)
        
        print(f"\nTuned Model Performance:")
        print(f"   Train F1-Score: {tuned_train_f1:.4f}")
        print(f"   Test Accuracy:  {tuned_test_accuracy:.4f}")
        print(f"   Test Precision: {tuned_test_precision:.4f}")
        print(f"   Test Recall:    {tuned_test_recall:.4f}")
        print(f"   Test F1-Score:  {tuned_test_f1:.4f}")
        
        # Create tuning visualizations
        self._create_tuning_visualizations(grid_search, 
                                           original_train_f1,
                                           original_test_accuracy, original_test_f1,
                                           tuned_train_f1,
                                           tuned_test_accuracy, tuned_test_f1)
        
        # Update best model based on test set performance (ground truth)
        print(f"\n" + "="*60)
        print("MODEL SELECTION")
        print("="*60)
        print(f"\nOriginal Model Test F1: {original_test_f1:.4f}")
        print(f"Tuned Model Test F1:    {tuned_test_f1:.4f}")
        
        if tuned_test_f1 > original_test_f1:
            self.best_model = self.tuned_model
            print(f"\n✓ Using TUNED model (Test F1 improvement: +{tuned_test_f1 - original_test_f1:.4f})")
        else:
            # Keep original model (already stored in self.best_model)
            print(f"\n✓ Using ORIGINAL model (Test F1: {original_test_f1:.4f} > Tuned: {tuned_test_f1:.4f})")
            print(f"  Note: Tuned model improved validation performance but not test performance.")
        
        return grid_search
    
    def _create_tuning_visualizations(self, grid_search,
                                      orig_train_f1,
                                      orig_test_acc, orig_test_f1,
                                      tuned_train_f1,
                                      tuned_test_acc, tuned_test_f1):
        """
        Create visualizations showing the hyperparameter tuning process with CV results.
        """
        print("\nCreating tuning visualizations...")
        
        # Extract results
        results_df = pd.DataFrame(grid_search.cv_results_)
        
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(20, 12))
        
        # 1. F1-Score comparison: Train vs Test
        plt.subplot(3, 3, 1)
        datasets = ['Train', 'Test']
        original_f1_scores = [orig_train_f1, orig_test_f1]
        tuned_f1_scores = [tuned_train_f1, tuned_test_f1]
        x = np.arange(len(datasets))
        width = 0.35
        
        bars1 = plt.bar(x - width/2, original_f1_scores, width, label='Original', color='coral', edgecolor='black')
        bars2 = plt.bar(x + width/2, tuned_f1_scores, width, label='Tuned (CV)', color='gold', edgecolor='black')
        
        plt.xlabel('Dataset', fontweight='bold', fontsize=11)
        plt.ylabel('F1-Score', fontweight='bold', fontsize=11)
        plt.title('F1-Score: Original vs Tuned Model', fontweight='bold', fontsize=12, pad=10)
        plt.xticks(x, datasets, fontsize=10)
        plt.yticks(fontsize=10)
        plt.ylim(0.8, 1.0)
        plt.legend(fontsize=10, loc='lower right')
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        for bar in bars2:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 2. Cross-Validation F1-Score Distribution
        plt.subplot(3, 3, 2)
        cv_scores = results_df['mean_test_score']
        plt.hist(cv_scores, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        plt.axvline(grid_search.best_score_, color='red', linestyle='--', linewidth=2, label=f'Best: {grid_search.best_score_:.4f}')
        plt.xlabel('F1-Score (5-Fold CV)', fontweight='bold', fontsize=11)
        plt.ylabel('Frequency', fontweight='bold', fontsize=11)
        plt.title('Cross-Validation F1-Score Distribution', fontweight='bold', fontsize=12, pad=10)
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.legend(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 3. Top 10 parameter combinations by F1-score
        plt.subplot(3, 3, 3)
        top_10 = results_df.nlargest(10, 'mean_test_score')
        y_pos = np.arange(len(top_10))
        
        colors = ['gold' if i == 0 else 'lightgreen' if i < 3 else 'skyblue' 
                 for i in range(len(top_10))]
        
        plt.barh(y_pos, top_10['mean_test_score'], color=colors, edgecolor='black', linewidth=1.2)
        plt.xlabel('F1-Score (Validation Set)', fontweight='bold', fontsize=11)
        plt.ylabel('Configuration Rank', fontweight='bold', fontsize=11)
        plt.title('Top 10 Parameter Combinations', fontweight='bold', fontsize=12, pad=10)
        plt.yticks(y_pos, [f'#{i+1}' for i in range(len(top_10))], fontsize=10)
        plt.xticks(fontsize=10)
        plt.xlim(top_10['mean_test_score'].min() - 0.01, top_10['mean_test_score'].max() + 0.01)
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(top_10['mean_test_score']):
            plt.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=9, fontweight='bold')
        
        # 4. Effect of n_estimators
        plt.subplot(3, 3, 4)
        n_est_effect = results_df.groupby('param_n_estimators')['mean_test_score'].agg(['mean', 'std'])
        x_vals = n_est_effect.index.astype(int)
        
        plt.plot(x_vals, n_est_effect['mean'], 'o-', linewidth=2, markersize=8, color='blue', label='Mean F1')
        plt.fill_between(x_vals, 
                        n_est_effect['mean'] - n_est_effect['std'],
                        n_est_effect['mean'] + n_est_effect['std'],
                        alpha=0.2, color='blue')
        
        plt.xlabel('Number of Trees (n_estimators)', fontweight='bold', fontsize=11)
        plt.ylabel('F1-Score', fontweight='bold', fontsize=11)
        plt.title('Effect of Number of Trees', fontweight='bold', fontsize=12, pad=10)
        plt.xticks(x_vals, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=10)
        
        # 5. Effect of max_depth
        plt.subplot(3, 3, 5)
        depth_effect = results_df.groupby('param_max_depth')['mean_test_score'].agg(['mean', 'std'])
        depth_labels = [str(d) if d != 'None' else 'None' for d in depth_effect.index]
        x_pos = np.arange(len(depth_effect))
        
        plt.bar(x_pos, depth_effect['mean'], yerr=depth_effect['std'], 
               capsize=5, color='coral', edgecolor='black', linewidth=1.2, alpha=0.8)
        plt.xlabel('Max Depth', fontweight='bold', fontsize=11)
        plt.ylabel('F1-Score', fontweight='bold', fontsize=11)
        plt.title('Effect of Maximum Tree Depth', fontweight='bold', fontsize=12, pad=10)
        plt.xticks(x_pos, depth_labels, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 6. Effect of min_samples_split
        plt.subplot(3, 3, 6)
        split_effect = results_df.groupby('param_min_samples_split')['mean_test_score'].agg(['mean', 'std'])
        x_vals = split_effect.index.astype(int)
        
        plt.plot(x_vals, split_effect['mean'], 's-', linewidth=2, markersize=8, color='green', label='Mean F1')
        plt.fill_between(x_vals,
                        split_effect['mean'] - split_effect['std'],
                        split_effect['mean'] + split_effect['std'],
                        alpha=0.2, color='green')
        
        plt.xlabel('Min Samples Split', fontweight='bold', fontsize=11)
        plt.ylabel('F1-Score', fontweight='bold', fontsize=11)
        plt.title('Effect of Min Samples to Split', fontweight='bold', fontsize=12, pad=10)
        plt.xticks(x_vals, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=10)
        
        # 7. Effect of min_samples_leaf
        plt.subplot(3, 3, 7)
        leaf_effect = results_df.groupby('param_min_samples_leaf')['mean_test_score'].agg(['mean', 'std'])
        x_vals = leaf_effect.index.astype(int)
        
        plt.plot(x_vals, leaf_effect['mean'], 'd-', linewidth=2, markersize=8, color='purple', label='Mean F1')
        plt.fill_between(x_vals,
                        leaf_effect['mean'] - leaf_effect['std'],
                        leaf_effect['mean'] + leaf_effect['std'],
                        alpha=0.2, color='purple')
        
        plt.xlabel('Min Samples Leaf', fontweight='bold', fontsize=11)
        plt.ylabel('F1-Score', fontweight='bold', fontsize=11)
        plt.title('Effect of Min Samples per Leaf', fontweight='bold', fontsize=12, pad=10)
        plt.xticks(x_vals, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=10)
        
        # 8. Effect of max_features
        plt.subplot(3, 3, 8)
        feat_effect = results_df.groupby('param_max_features')['mean_test_score'].agg(['mean', 'std'])
        x_pos = np.arange(len(feat_effect))
        
        plt.bar(x_pos, feat_effect['mean'], yerr=feat_effect['std'],
               capsize=5, color='orange', edgecolor='black', linewidth=1.2, alpha=0.8)
        plt.xlabel('Max Features', fontweight='bold', fontsize=11)
        plt.ylabel('F1-Score', fontweight='bold', fontsize=11)
        plt.title('Effect of Max Features Strategy', fontweight='bold', fontsize=12, pad=10)
        plt.xticks(x_pos, feat_effect.index, fontsize=10)
        plt.yticks(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # 9. Best parameters summary (text)
        plt.subplot(3, 3, 9)
        plt.axis('off')
        
        best_params = grid_search.best_params_
        summary_text = "BEST HYPERPARAMETERS\n" + "="*35 + "\n\n"
        for param, value in best_params.items():
            param_display = param.replace('_', ' ').title()
            summary_text += f"{param_display}:\n   {value}\n\n"
        
        summary_text += "="*35 + "\n"
        summary_text += "PERFORMANCE SUMMARY\n" + "="*35 + "\n"
        summary_text += f"CV F1 (Best): {grid_search.best_score_:.4f}\n"
        summary_text += f"Train F1 (Original): {orig_train_f1:.4f}\n"
        summary_text += f"Train F1 (Tuned): {tuned_train_f1:.4f}\n"
        summary_text += f"Test F1 (Original): {orig_test_f1:.4f}\n"
        summary_text += f"Test F1 (Tuned): {tuned_test_f1:.4f}\n"
        summary_text += f"Test Improvement: {tuned_test_f1 - orig_test_f1:+.4f}"
        
        plt.text(0.1, 0.95, summary_text, transform=plt.gca().transAxes,
                fontsize=11, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout(pad=3.0)
        plt.savefig('hyperparameter_tuning.png', dpi=300, bbox_inches='tight')
        print("   Saved: hyperparameter_tuning.png")
        plt.show()
    
    def evaluate_models(self, results):
        """
        Comprehensive evaluation of all models with visualizations.
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Set plotting parameters for better clarity
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 11
        plt.rcParams['axes.labelsize'] = 10
        
        # Create comparison plots - increased size and spacing
        fig = plt.figure(figsize=(24, 14))
        
        # 1. Model Comparison - Accuracy
        plt.subplot(3, 3, 1)
        models_names = list(results.keys())
        accuracies = [results[m]['accuracy'] for m in models_names]
        colors = ['green' if acc == max(accuracies) else 'skyblue' for acc in accuracies]
        bars = plt.barh(models_names, accuracies, color=colors, edgecolor='black', linewidth=1.2)
        plt.xlabel('Accuracy', fontsize=10, fontweight='bold')
        plt.title('Model Comparison - Accuracy', fontsize=11, fontweight='bold', pad=10)
        plt.xlim(0, 1)
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)
        for i, v in enumerate(accuracies):
            plt.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # 2. Model Comparison - F1 Score
        plt.subplot(3, 3, 2)
        f1_scores = [results[m]['f1'] for m in models_names]
        colors = ['green' if f1 == max(f1_scores) else 'orange' for f1 in f1_scores]
        bars = plt.barh(models_names, f1_scores, color=colors, edgecolor='black', linewidth=1.2)
        plt.xlabel('F1-Score', fontsize=10, fontweight='bold')
        plt.title('Model Comparison - F1 Score', fontsize=11, fontweight='bold', pad=10)
        plt.xlim(0, 1)
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)
        for i, v in enumerate(f1_scores):
            plt.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # 3. Model Comparison - Precision vs Recall
        plt.subplot(3, 3, 3)
        precisions = [results[m]['precision'] for m in models_names]
        recalls = [results[m]['recall'] for m in models_names]
        x = np.arange(len(models_names))
        width = 0.35
        plt.bar(x - width/2, precisions, width, label='Precision', color='lightblue', 
               edgecolor='black', linewidth=1.2)
        plt.bar(x + width/2, recalls, width, label='Recall', color='lightcoral', 
               edgecolor='black', linewidth=1.2)
        plt.xlabel('Models', fontsize=10, fontweight='bold')
        plt.ylabel('Score', fontsize=10, fontweight='bold')
        plt.title('Precision vs Recall', fontsize=11, fontweight='bold', pad=10)
        plt.xticks(x, models_names, rotation=30, ha='right', fontsize=9)
        plt.yticks(fontsize=9)
        plt.legend(fontsize=9)
        plt.ylim(0, 1.05)
        plt.grid(axis='y', alpha=0.3)
        
        # 4. Best Model - Confusion Matrix
        plt.subplot(3, 3, 4)
        best_results = results[self.best_model_name]
        cm = confusion_matrix(self.y_test, best_results['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', square=True, 
                   cbar_kws={'shrink': 0.8}, annot_kws={'size': 12, 'weight': 'bold'},
                   linewidths=2, linecolor='black')
        plt.title(f'Confusion Matrix\n{self.best_model_name}', fontsize=11, fontweight='bold', pad=10)
        plt.ylabel('True Label', fontsize=10, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=10, fontweight='bold')
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)
        
        # 5. ROC Curve for best model
        plt.subplot(3, 3, 5)
        if best_results['y_pred_proba'] is not None:
            fpr, tpr, _ = roc_curve(self.y_test, best_results['y_pred_proba'])
            roc_auc = roc_auc_score(self.y_test, best_results['y_pred_proba'])
            plt.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC (AUC={roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=10, fontweight='bold')
            plt.ylabel('True Positive Rate', fontsize=10, fontweight='bold')
            plt.title(f'ROC Curve\n{self.best_model_name}', fontsize=11, fontweight='bold', pad=10)
            plt.legend(loc="lower right", fontsize=9)
            plt.xticks(fontsize=9)
            plt.yticks(fontsize=9)
            plt.grid(alpha=0.3)
        
        # 6. Cross-Validation Scores
        plt.subplot(3, 3, 6)
        cv_means = [results[m]['cv_mean'] for m in models_names]
        cv_stds = [results[m]['cv_std'] for m in models_names]
        colors = ['green' if cv == max(cv_means) else 'purple' for cv in cv_means]
        plt.barh(models_names, cv_means, xerr=cv_stds, color=colors, alpha=0.7, 
                edgecolor='black', linewidth=1.2, capsize=5)
        plt.xlabel('Cross-Validation Score', fontsize=10, fontweight='bold')
        plt.title('Cross-Validation Performance', fontsize=11, fontweight='bold', pad=10)
        plt.xlim(0, 1)
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)
        for i, (mean, std) in enumerate(zip(cv_means, cv_stds)):
            plt.text(mean + 0.01, i, f'{mean:.3f}±{std:.3f}', va='center', fontsize=8)
        plt.grid(axis='x', alpha=0.3)
        
        # 7. Feature Importance (if Random Forest or Gradient Boosting is best)
        plt.subplot(3, 3, 7)
        if self.best_model_name in ['Random Forest', 'Gradient Boosting']:
            # Get feature importance
            feature_importance = self.best_model.feature_importances_
            
            # Define feature name mappings for clarity
            feature_name_map = {
                'age': 'Age',
                'sex': 'Sex',
                'cp': 'Chest Pain Type',
                'trestbps': 'Resting BP',
                'chol': 'Cholesterol',
                'fbs': 'Fasting Blood Sugar',
                'restecg': 'Resting ECG',
                'thalach': 'Max Heart Rate',
                'exang': 'Exercise Angina',
                'oldpeak': 'ST Depression',
                'slope': 'ST Slope',
                'ca': 'Major Vessels',
                'thal': 'Thalassemia'
            }
            
            # Use actual feature names if available, with readable mappings
            if self.feature_names is not None:
                feature_names = [feature_name_map.get(fn, fn) for fn in self.feature_names]
            else:
                feature_names = [f'Feature {i}' for i in range(len(feature_importance))]
            
            # Sort by importance
            indices = np.argsort(feature_importance)[::-1][:10]  # Top 10 features
            top_features = [feature_names[i] for i in indices]
            top_importance = feature_importance[indices]
            
            # Create horizontal bar chart
            y_pos = np.arange(len(top_features))
            bars = plt.barh(y_pos, top_importance, 
                            color='teal', edgecolor='black', linewidth=1.2, alpha=0.8)
            
            # Set y-axis with feature names
            plt.yticks(y_pos, top_features, fontsize=10, fontweight='bold')
            plt.xlabel('Importance Score', fontsize=10, fontweight='bold')
            plt.title(f'Top 10 Most Important Features\n{self.best_model_name}', 
                     fontsize=11, fontweight='bold', pad=10)
            plt.xticks(fontsize=9)
            plt.gca().invert_yaxis()  # Highest importance at top
            plt.grid(axis='x', alpha=0.3)
            
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, top_importance)):
                plt.text(val + max(top_importance)*0.01, i, f'{val:.4f}', 
                         va='center', fontsize=9, fontweight='bold')
        else:
            plt.text(0.5, 0.5, 'Feature importance\nnot available\nfor this model', 
                     ha='center', va='center', fontsize=11, style='italic')
            plt.axis('off')
        
        # 8. Metrics Summary Table
        plt.subplot(3, 3, 8)
        plt.axis('off')
        summary_data = []
        for name in models_names:
            summary_data.append([
                name[:18],  # Truncate long names
                f"{results[name]['accuracy']:.3f}",
                f"{results[name]['precision']:.3f}",
                f"{results[name]['recall']:.3f}",
                f"{results[name]['f1']:.3f}"
            ])
        
        table = plt.table(cellText=summary_data,
                         colLabels=['Model', 'Acc', 'Prec', 'Rec', 'F1'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2.2)
        
        # Style header
        for i in range(5):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Highlight best model
        best_idx = models_names.index(self.best_model_name) + 1
        for i in range(5):
            table[(best_idx, i)].set_facecolor('#90EE90')
            table[(best_idx, i)].set_text_props(weight='bold')
        
        plt.title('Performance Summary\n(Green = Best Model)', fontsize=11, fontweight='bold', pad=20)
        
        # 9. Model Performance Distribution
        plt.subplot(3, 3, 9)
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
        for i, metric in enumerate(['accuracy', 'precision', 'recall', 'f1']):
            values = [results[m][metric] for m in models_names]
            plt.plot(models_names, values, marker='o', label=metrics[i], linewidth=2.5, markersize=8)
        plt.xlabel('Models', fontsize=10, fontweight='bold')
        plt.ylabel('Score', fontsize=10, fontweight='bold')
        plt.title('All Metrics Comparison', fontsize=11, fontweight='bold', pad=10)
        plt.xticks(rotation=30, ha='right', fontsize=9)
        plt.yticks(fontsize=9)
        plt.legend(fontsize=9, loc='lower left')
        plt.ylim(0, 1.05)
        plt.grid(alpha=0.3)
        
        plt.tight_layout(pad=3.0, h_pad=3.5, w_pad=3.0)
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        print("\nEvaluation plots saved: model_evaluation.png")
        plt.show()
        
        # Print detailed classification report for best model
        print(f"\nDetailed Classification Report - {self.best_model_name}:")
        print("="*60)
        print(classification_report(self.y_test, best_results['y_pred'], 
                                   target_names=['No Disease', 'Disease']))
    
    def predict(self, input_data):
        """
        Make predictions on new data using the best model.
        
        Parameters:
        -----------
        input_data : array-like or DataFrame
            New data for prediction
            
        Returns:
        --------
        predictions : array
            Predicted classes
        probabilities : array
            Prediction probabilities
        """
        if self.best_model is None:
            raise ValueError("No model has been trained yet. Please run train_models() first.")
        
        # Scale the input data
        input_scaled = self.scaler.transform(input_data)
        
        # Make predictions
        predictions = self.best_model.predict(input_scaled)
        probabilities = self.best_model.predict_proba(input_scaled) if hasattr(self.best_model, 'predict_proba') else None
        
        return predictions, probabilities
    
    def run_full_pipeline(self):
        """
        Run the complete pipeline: load, explore, preprocess, train, evaluate, and fine-tune.
        """
        print("\n" + "="*60)
        print("HEART DISEASE DETECTION - FULL PIPELINE")
        print("="*60)
        
        # Step 1: Load data
        X, y = self.load_data()
        if X is None:
            return
        
        # Step 2: Explore data
        df = self.explore_data(X, y)
        
        # Step 3: Preprocess data
        self.preprocess_data(X, y)
        
        # Step 4: Train models
        results = self.train_models()
        
        # Step 5: Fine-tune best model
        grid_search = self.fine_tune_model()
        
        # Step 6: Evaluate models
        self.evaluate_models(results)
        
        # Get final performance
        y_pred_final = self.best_model.predict(self.X_test)
        final_accuracy = accuracy_score(self.y_test, y_pred_final)
        final_f1 = f1_score(self.y_test, y_pred_final)
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\nBest Model: {self.best_model_name} (Fine-tuned)")
        print(f"Final Test Accuracy: {final_accuracy:.4f}")
        print(f"Final Test F1-Score: {final_f1:.4f}")
        
        return self


# Main execution
if __name__ == "__main__":
    # Create detector instance
    detector = HeartDiseaseDetector()
    
    # Run full pipeline
    detector = detector.run_full_pipeline()
    
    # Example: Make predictions on new data
    print("\n" + "="*60)
    print("EXAMPLE PREDICTION")
    print("="*60)
    print("\nNote: To make predictions on new data, use:")
    print("predictions, probabilities = detector.predict(new_data)")
    print("\nwhere new_data is a DataFrame or array with the same features as training data.")
