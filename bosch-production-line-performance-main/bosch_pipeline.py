import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

# Set plotting style
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# Color palette for modern aesthetics
COLORS = {
    'primary': '#2b5c8f',     # Steel Blue
    'secondary': '#e06666',   # Soft Coral
    'accent': '#6aa84f',      # Sage Green
    'neutral_dark': '#333333',
    'neutral_light': '#f4f6f8',
    'models': ['#4a90e2', '#e25c5c', '#5cb85c'] # DT, RF, KNN colors
}

def check_kaggle_and_download(data_dir, num_rows=50000):
    """
    Attempts to find or download the Bosch dataset.
    First checks if the file exists locally. If not, attempts to download using Kaggle API.
    Returns the DataFrame if successful, otherwise None.
    """
    csv_path = os.path.join(data_dir, 'train_numeric.csv')
    if os.path.exists(csv_path):
        print(f"Found local dataset at {csv_path}. Loading first {num_rows} rows...")
        try:
            df = pd.read_csv(csv_path, nrows=num_rows)
            return df
        except Exception as e:
            print(f"Error loading local file: {e}. Attempting Kaggle download...")

    print("Checking for Kaggle API credentials...")
    kaggle_config_dir = os.path.expanduser('~/.kaggle')
    if not os.path.exists(os.path.join(kaggle_config_dir, 'kaggle.json')):
        print("Kaggle credentials not found at ~/.kaggle/kaggle.json. Falling back to synthetic generation.")
        return None

    try:
        import kaggle
        print("Kaggle API successfully authenticated. Downloading Bosch dataset...")
        
        # Download train_numeric.csv.zip
        kaggle.api.competition_download_file(
            'bosch-production-line-performance',
            'train_numeric.csv.zip',
            path=data_dir
        )
        
        zip_path = os.path.join(data_dir, 'train_numeric.csv.zip')
        
        if os.path.exists(zip_path):
            print("Unzipping train_numeric.csv...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            
            print(f"Loading first {num_rows} rows from the downloaded dataset...")
            df = pd.read_csv(csv_path, nrows=num_rows)
            return df
    except Exception as e:
        print(f"Kaggle API download failed: {e}. Falling back to synthetic generation.")
        return None

def generate_synthetic_bosch_data(num_rows=20000, num_features=80):
    """
    Generates a realistic synthetic representation of the Bosch Production Line Performance dataset.
    Mimics:
    - Feature naming conventions (L0_S0_F0, L1_S2_F10, etc.)
    - Multi-line production paths leading to structured missing values (NaNs)
    - Severe class imbalance (0.5% failure rate)
    - Latent failure patterns (relationships between specific line features and Response)
    """
    print(f"Generating high-fidelity synthetic Bosch dataset ({num_rows} rows, {num_features} features)...")
    np.random.seed(42)
    
    # 1. Create feature names representing production lines (L0 to L3) and stations
    features = []
    lines = [0, 1, 2, 3]
    stations_per_line = 5
    features_per_station = num_features // (len(lines) * stations_per_line)
    if features_per_station == 0:
        features_per_station = 1
        
    feature_to_line = {}
    for line in lines:
        for station in range(stations_per_line):
            for f in range(features_per_station):
                f_name = f"L{line}_S{station}_F{len(features)}"
                features.append(f_name)
                feature_to_line[f_name] = line
                
    # Fill remaining to match requested num_features
    while len(features) < num_features:
        f_name = f"L3_S4_F{len(features)}"
        features.append(f_name)
        feature_to_line[f_name] = 3

    # 2. Simulate production paths (parts pass through different subsets of lines)
    # Path 0: Line 0 -> Line 1 -> Line 3
    # Path 1: Line 0 -> Line 2 -> Line 3
    # Path 2: Line 1 -> Line 2 -> Line 3
    # Path 3: Line 0 -> Line 3 (Fast path)
    paths = [
        [0, 1, 3],
        [0, 2, 3],
        [1, 2, 3],
        [0, 3]
    ]
    
    data = np.zeros((num_rows, len(features)))
    mask = np.ones((num_rows, len(features)), dtype=bool) # True means NaN
    
    # Generate feature values and path mask
    part_paths = np.random.choice(len(paths), size=num_rows, p=[0.4, 0.3, 0.2, 0.1])
    
    for i in range(num_rows):
        active_lines = paths[part_paths[i]]
        # Populate features for active lines
        for j, col in enumerate(features):
            col_line = feature_to_line[col]
            if col_line in active_lines:
                mask[i, j] = False
                # Continuous feature value around some normal manufacturing threshold
                data[i, j] = np.random.normal(loc=0.0, scale=1.0)
            else:
                data[i, j] = np.nan

    df = pd.DataFrame(data, columns=features)
    # Re-apply NaNs
    df[mask] = np.nan
    df.insert(0, 'Id', np.arange(1, num_rows + 1))
    
    # 3. Simulate target response (0 = Pass, 1 = Fail, ~0.6% defect rate)
    # Define a latent manufacturing defect rule (e.g. if specific tool settings on Line 1/Station 2 or Line 2/Station 1 are out of spec)
    # Let's pick two features to represent defect triggers
    trigger_1 = features[min(10, len(features)-1)] # e.g. L0_S2_F10
    trigger_2 = features[min(35, len(features)-1)] # e.g. L1_S3_F35
    
    # Fill temp values for rule evaluation (so NaNs don't break comparison)
    val_1 = df[trigger_1].fillna(0)
    val_2 = df[trigger_2].fillna(0)
    
    # Probability of defect increases if features exceed thresholds
    defect_prob = 0.002 + 0.15 * (val_1 > 1.8) + 0.25 * (val_2 < -1.8)
    # Bound probability
    defect_prob = np.clip(defect_prob, 0, 1)
    
    response = np.random.binomial(1, defect_prob)
    df['Response'] = response
    
    print(f"Synthetic dataset generated. Failure rate: {df['Response'].mean()*100:.2f}% ({df['Response'].sum()} defects out of {num_rows} parts).")
    return df

def preprocess_data(df):
    """
    Cleans data: drops ID, splits features/labels, imputes missing values, scales features.
    """
    print("\n--- Data Preprocessing ---")
    X = df.drop(columns=['Id', 'Response'])
    y = df['Response']
    
    # 1. Missing Value Imputation
    # Since missing features indicate the part did not visit that station, we fill with -999.
    # This preserves the missingness information which is highly predictive of the path.
    print("Imputing missing values with constant (-999) to preserve path history...")
    imputer = SimpleImputer(strategy='constant', fill_value=-999.0)
    X_imputed = imputer.fit_transform(X)
    
    # 2. Feature Scaling
    print("Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    return X_scaled, y, X.columns

def apply_pca(X_scaled, n_components=10):
    """
    Applies PCA and returns the reduced features and the PCA model.
    """
    print("\n--- Principal Component Analysis (PCA) ---")
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    explained_var = pca.explained_variance_ratio_
    cum_explained_var = np.cumsum(explained_var)
    print(f"PCA complete with {n_components} components.")
    print(f"Total Explained Variance: {cum_explained_var[-1]*100:.2f}%")
    for idx, var in enumerate(explained_var):
        print(f"  PC{idx+1}: {var*100:.2f}% variance explained (Cumulative: {cum_explained_var[idx]*100:.2f}%)")
        
    return X_pca, pca

def plot_pca_results(pca, X_pca, y, plots_dir):
    """
    Generates Scree plot and 2D Projection plot.
    """
    print("Generating PCA visualizations...")
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Scree Plot
    plt.figure(figsize=(10, 5))
    explained_var = pca.explained_variance_ratio_ * 100
    cum_var = np.cumsum(explained_var)
    
    bars = plt.bar(range(1, len(explained_var) + 1), explained_var, alpha=0.7, 
                   color=COLORS['primary'], label='Individual Explained Variance')
    line = plt.step(range(1, len(explained_var) + 1), cum_var, where='mid', 
                    color=COLORS['secondary'], label='Cumulative Explained Variance', marker='o')
    
    plt.title('PCA Explained Variance (Scree Plot)', color=COLORS['neutral_dark'], pad=15)
    plt.xlabel('Principal Component')
    plt.ylabel('Percentage of Variance Explained (%)')
    plt.xticks(range(1, len(explained_var) + 1))
    plt.ylim(0, 105)
    
    # Annotate bars
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height:.1f}%',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),  # 3 points vertical offset
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=9)
                     
    plt.legend(loc='center right')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'pca_scree_plot.png'), dpi=150)
    plt.close()
    
    # 2. 2D Projection Scatter Plot
    plt.figure(figsize=(9, 7))
    # We plot class 0 first, then class 1 on top since it's highly imbalanced
    idx_0 = (y == 0)
    idx_1 = (y == 1)
    
    plt.scatter(X_pca[idx_0, 0], X_pca[idx_0, 1], alpha=0.3, label='Pass (Normal)', 
                color='#b4c7dc', edgecolors='none', s=15)
    plt.scatter(X_pca[idx_1, 0], X_pca[idx_1, 1], alpha=0.9, label='Fail (Defect)', 
                color=COLORS['secondary'], edgecolors='black', s=45, linewidths=0.8)
                
    plt.title('Bosch Dataset 2D PCA Projection', color=COLORS['neutral_dark'], pad=15)
    plt.xlabel(f'Principal Component 1 ({explained_var[0]:.1f}%)')
    plt.ylabel(f'Principal Component 2 ({explained_var[1]:.1f}%)')
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'pca_2d_projection.png'), dpi=150)
    plt.close()

def balance_and_split(X, y):
    """
    Splits into train/test sets. Since classes are highly imbalanced,
    we perform downsampling on the train set for stable model training,
    especially for KNN which struggles on imbalanced sets without adjustment.
    """
    X_train_raw, X_test, y_train_raw, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Downsample the majority class in the training set to a 1:3 ratio of positive:negative
    # This prevents the classifier from predicting all zeros while keeping realistic training data size
    print(f"\nBefore balancing (Train set): {np.bincount(y_train_raw)}")
    
    pos_idx = np.where(y_train_raw == 1)[0]
    neg_idx = np.where(y_train_raw == 0)[0]
    
    # Select all positive samples, and 3x negative samples
    n_pos = len(pos_idx)
    n_neg_sample = min(len(neg_idx), n_pos * 3)
    
    np.random.seed(42)
    neg_sample_idx = np.random.choice(neg_idx, size=n_neg_sample, replace=False)
    
    balanced_idx = np.concatenate([pos_idx, neg_sample_idx])
    np.random.shuffle(balanced_idx)
    
    X_train = X_train_raw[balanced_idx]
    y_train = y_train_raw.iloc[balanced_idx].values
    
    print(f"After balancing (Train set): {np.bincount(y_train)}")
    print(f"Test set (Unbalanced): {np.bincount(y_test)}")
    
    return X_train, X_test, y_train, y_test

def train_and_evaluate(X_train, X_test, y_train, y_test, plots_dir):
    """
    Trains DT, RF, and KNN models and compares their metrics.
    """
    print("\n--- Training and Evaluating Models ---")
    
    models = {
        'Decision Tree': DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5, weights='distance')
    }
    
    results = {}
    
    # Setup for Confusion Matrix plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Setup for ROC curves plotting
    plt.figure(figsize=(9, 7))
    
    for i, (name, clf) in enumerate(models.items()):
        print(f"Training {name}...")
        clf.fit(X_train, y_train)
        
        # Predictions
        y_pred = clf.predict(X_test)
        if hasattr(clf, "predict_proba"):
            y_prob = clf.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred # fallback
            
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': auc
        }
        
        print(f"  {name} Metrics:")
        print(f"    Accuracy : {acc:.4f}")
        print(f"    Precision: {prec:.4f}")
        print(f"    Recall   : {rec:.4f}")
        print(f"    F1-Score : {f1:.4f}")
        print(f"    ROC-AUC  : {auc:.4f}")
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[i],
                    annot_kws={"size": 13, "weight": "bold"})
        axes[i].set_title(f'{name} Confusion Matrix', fontsize=13, pad=10)
        axes[i].set_xlabel('Predicted Label')
        axes[i].set_ylabel('True Label')
        axes[i].set_xticklabels(['Pass', 'Fail'])
        axes[i].set_yticklabels(['Pass', 'Fail'])
        
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', color=COLORS['models'][i], linewidth=2)
        
    # Save Confusion Matrix figure
    fig.suptitle('Confusion Matrices Comparison (on Unbalanced Test Set)', fontsize=16, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Finish and Save ROC Curve
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Guess')
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('ROC Curves Comparison', pad=15)
    plt.legend(loc='lower right', frameon=True, facecolor='white')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'roc_curves.png'), dpi=150)
    plt.close()
    
    # 3. Model Comparison Bar Chart
    df_metrics = pd.DataFrame(results).T.reset_index().rename(columns={'index': 'Model'})
    df_melted = pd.melt(df_metrics, id_vars='Model', var_name='Metric', value_name='Value')
    
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=df_melted, x='Metric', y='Value', hue='Model', palette='muted')
    plt.title('Algorithm Comparison Metrics', pad=15)
    plt.ylabel('Score')
    plt.ylim(0, 1.05)
    plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1.0))
    
    # Add values on top of bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0.0:
            ax.annotate(f'{height:.2f}',
                        xy=(p.get_x() + p.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
                        
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return df_metrics

def main():
    # Setup paths
    base_dir = r"C:\Users\jhans\.gemini\antigravity-ide\scratch\bosch_production"
    data_dir = os.path.join(base_dir, "data")
    plots_dir = os.path.join(base_dir, "plots")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Download or Generate Data
    df = check_kaggle_and_download(data_dir)
    if df is None:
        df = generate_synthetic_bosch_data(num_rows=25000, num_features=100)
    
    # Save a small subset locally for inspection
    df.head(100).to_csv(os.path.join(data_dir, 'sample_head_100.csv'), index=False)
    print(f"Sample data head saved to: data/sample_head_100.csv")
    
    # 2. Preprocess
    X_scaled, y, feature_names = preprocess_data(df)
    
    # 3. Apply PCA
    n_components = 10
    X_pca, pca = apply_pca(X_scaled, n_components=n_components)
    
    # 4. Plot PCA Results
    plot_pca_results(pca, X_pca, y, plots_dir)
    
    # 5. Split and Balance (using PCA components as features for the models)
    X_train, X_test, y_train, y_test = balance_and_split(X_pca, y)
    
    # 6. Train and Evaluate Classifiers
    metrics_summary = train_and_evaluate(X_train, X_test, y_train, y_test, plots_dir)
    
    # 7. Print summary markdown table
    print("\n" + "="*50)
    print("FINAL MODEL PERFORMANCE COMPARISON SUMMARY")
    print("="*50)
    print(metrics_summary.to_markdown(index=False))
    print("="*50)
    print(f"\nAll plots and visualizations successfully saved to: {plots_dir}")

if __name__ == "__main__":
    main()
