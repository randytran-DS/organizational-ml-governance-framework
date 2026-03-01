"""
Feature Engineering Module
==========================

Handles feature engineering including:
- Numeric feature preprocessing (imputation, scaling, outlier handling)
- Categorical feature encoding
- Feature selection
- Feature metadata tracking

Author: Randy Tran
"""

import logging
import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import pandas as pd
import numpy as np
from sklearn.preprocessing import (
    StandardScaler, 
    MinMaxScaler, 
    RobustScaler,
    LabelEncoder,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif, SelectKBest
import joblib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering class for preprocessing and transformation.
    
    Attributes:
        config (Dict[str, Any]): Configuration dictionary
        preprocessor: Fitted preprocessor pipeline
        feature_metadata: Dictionary of feature metadata
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize FeatureEngineer with configuration.
        
        Args:
            config: Configuration dictionary containing feature settings
        """
        self.config = config
        self.feature_config = config.get('features', {})
        self.training_config = config.get('training', {})
        
        # Paths
        self.processed_path = Path(config['data'].get('processed_path', 'data/processed/processed_data.csv'))
        self.feature_metadata_path = Path(self.feature_config.get('feature_metadata_path', 'metadata/feature_metadata.json'))
        self.feature_types_path = Path(self.feature_config.get('feature_types_path', 'metadata/feature_types.json'))
        self.artifacts_path = Path(config['training'].get('model_artifacts_path', 'models/artifacts/'))
        
        # Ensure directories exist
        self.processed_path.parent.mkdir(parents=True, exist_ok=True)
        self.feature_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize attributes
        self.preprocessor = None
        self.feature_metadata = {}
        self.numeric_features = []
        self.categorical_features = []
        self.target_column = None
        
        logger.info("FeatureEngineer initialized")
    
    def identify_column_types(
        self, 
        df: pd.DataFrame,
        target_column: str = 'is_fraud'
    ) -> Dict[str, List[str]]:
        """
        Automatically identify numeric and categorical columns.
        
        Args:
            df: Input dataframe
            target_column: Name of target column to exclude
            
        Returns:
            Dict with 'numeric' and 'categorical' column lists
        """
        logger.info("Identifying column types...")
        
        self.target_column = target_column
        
        # Exclude ID and target columns
        exclude_cols = [target_column]
        id_patterns = ['id', 'ID', 'Id', '_id', '_ID']
        
        for col in df.columns:
            if any(pattern in col for pattern in id_patterns):
                exclude_cols.append(col)
        
        # Identify numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        # Identify categorical columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        categorical_cols = [col for col in categorical_cols if col not in exclude_cols]
        
        # Check for numeric columns that should be treated as categorical
        for col in numeric_cols.copy():
            if df[col].nunique() <= 10 and df[col].nunique() / len(df) < 0.05:
                # Low cardinality numeric - treat as categorical
                numeric_cols.remove(col)
                categorical_cols.append(col)
        
        self.numeric_features = numeric_cols
        self.categorical_features = categorical_cols
        
        column_types = {
            'numeric': numeric_cols,
            'categorical': categorical_cols,
            'target': target_column,
            'excluded': exclude_cols
        }
        
        logger.info(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")
        logger.info(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
        
        return column_types
    
    def handle_missing_values(
        self, 
        df: pd.DataFrame,
        numeric_strategy: str = 'median',
        categorical_strategy: str = 'most_frequent'
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Handle missing values in the dataframe.
        
        Args:
            df: Input dataframe
            numeric_strategy: Imputation strategy for numeric columns
            categorical_strategy: Imputation strategy for categorical columns
            
        Returns:
            Tuple of (processed dataframe, imputation metadata)
        """
        logger.info("Handling missing values...")
        
        df_processed = df.copy()
        imputation_metadata = {
            'numeric_strategy': numeric_strategy,
            'categorical_strategy': categorical_strategy,
            'imputed_columns': {}
        }
        
        # Numeric imputation
        if self.numeric_features:
            numeric_imputer = SimpleImputer(strategy=numeric_strategy)
            df_processed[self.numeric_features] = numeric_imputer.fit_transform(
                df_processed[self.numeric_features]
            )
            
            for col in self.numeric_features:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    imputation_metadata['imputed_columns'][col] = {
                        'null_count': int(null_count),
                        'strategy': numeric_strategy,
                        'fill_value': float(numeric_imputer.statistics_[self.numeric_features.index(col)])
                    }
        
        # Categorical imputation
        if self.categorical_features:
            categorical_imputer = SimpleImputer(strategy=categorical_strategy)
            df_processed[self.categorical_features] = categorical_imputer.fit_transform(
                df_processed[self.categorical_features]
            )
            
            for col in self.categorical_features:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    imputation_metadata['imputed_columns'][col] = {
                        'null_count': int(null_count),
                        'strategy': categorical_strategy
                    }
        
        logger.info(f"Imputed {len(imputation_metadata['imputed_columns'])} columns")
        
        return df_processed, imputation_metadata
    
    def handle_outliers(
        self, 
        df: pd.DataFrame,
        method: str = 'iqr',
        clip: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Handle outliers in numeric features.
        
        Args:
            df: Input dataframe
            method: Outlier detection method ('iqr', 'zscore')
            clip: Whether to clip outliers to bounds
            
        Returns:
            Tuple of (processed dataframe, outlier metadata)
        """
        logger.info(f"Handling outliers using {method} method...")
        
        df_processed = df.copy()
        outlier_metadata = {
            'method': method,
            'clip': clip,
            'columns': {}
        }
        
        for col in self.numeric_features:
            col_data = df_processed[col]
            
            if method == 'iqr':
                q1 = col_data.quantile(0.25)
                q3 = col_data.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
            else:  # zscore
                mean = col_data.mean()
                std = col_data.std()
                lower_bound = mean - 3 * std
                upper_bound = mean + 3 * std
            
            outliers_mask = (col_data < lower_bound) | (col_data > upper_bound)
            outlier_count = outliers_mask.sum()
            
            if clip and outlier_count > 0:
                df_processed[col] = col_data.clip(lower_bound, upper_bound)
            
            outlier_metadata['columns'][col] = {
                'outlier_count': int(outlier_count),
                'outlier_percentage': float(outlier_count / len(df) * 100),
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
                'clipped': clip
            }
        
        return df_processed, outlier_metadata
    
    def encode_categorical_features(
        self, 
        df: pd.DataFrame,
        method: str = 'target',
        min_frequency: float = 0.01
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Encode categorical features.
        
        Args:
            df: Input dataframe
            method: Encoding method ('onehot', 'label', 'target', 'frequency')
            min_frequency: Minimum frequency for category to be kept separate
            
        Returns:
            Tuple of (encoded dataframe, encoding metadata)
        """
        logger.info(f"Encoding categorical features using {method} encoding...")
        
        df_processed = df.copy()
        encoding_metadata = {
            'method': method,
            'min_frequency': min_frequency,
            'encodings': {}
        }
        
        for col in self.categorical_features:
            # Handle rare categories
            if min_frequency > 0:
                freq = df_processed[col].value_counts(normalize=True)
                rare_categories = freq[freq < min_frequency].index.tolist()
                if rare_categories:
                    df_processed[col] = df_processed[col].replace(rare_categories, 'rare')
            
            if method == 'label':
                # Label encoding
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                encoding_metadata['encodings'][col] = {
                    'type': 'label',
                    'classes': list(le.classes_),
                    'n_categories': len(le.classes_)
                }
                
            elif method == 'onehot':
                # One-hot encoding (handled separately to create new columns)
                dummies = pd.get_dummies(df_processed[col], prefix=col, drop_first=True)
                df_processed = pd.concat([df_processed.drop(col, axis=1), dummies], axis=1)
                encoding_metadata['encodings'][col] = {
                    'type': 'onehot',
                    'new_columns': list(dummies.columns),
                    'n_categories': len(dummies.columns)
                }
                
            elif method == 'frequency':
                # Frequency encoding
                freq_map = df_processed[col].value_counts(normalize=True).to_dict()
                df_processed[col] = df_processed[col].map(freq_map)
                encoding_metadata['encodings'][col] = {
                    'type': 'frequency',
                    'frequency_map': freq_map
                }
                
            elif method == 'target':
                # Target encoding (mean encoding)
                if self.target_column and self.target_column in df.columns:
                    target_mean = df.groupby(col)[self.target_column].mean().to_dict()
                    global_mean = df[self.target_column].mean()
                    # Handle unseen categories with global mean
                    df_processed[col] = df_processed[col].map(target_mean).fillna(global_mean)
                    encoding_metadata['encodings'][col] = {
                        'type': 'target',
                        'target_means': target_mean,
                        'global_mean': global_mean
                    }
                else:
                    # Fall back to label encoding
                    le = LabelEncoder()
                    df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                    encoding_metadata['encodings'][col] = {
                        'type': 'label',
                        'classes': list(le.classes_),
                        'n_categories': len(le.classes_)
                    }
        
        # Update feature lists after one-hot encoding
        if method == 'onehot':
            self.numeric_features = [col for col in df_processed.columns 
                                    if col != self.target_column and col not in self.categorical_features]
        
        return df_processed, encoding_metadata
    
    def scale_numeric_features(
        self, 
        df: pd.DataFrame,
        method: str = 'standard'
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Any]:
        """
        Scale numeric features.
        
        Args:
            df: Input dataframe
            method: Scaling method ('standard', 'minmax', 'robust', 'none')
            
        Returns:
            Tuple of (scaled dataframe, scaling metadata, scaler object)
        """
        logger.info(f"Scaling numeric features using {method} scaling...")
        
        df_processed = df.copy()
        scaling_metadata = {
            'method': method,
            'columns': self.numeric_features
        }
        
        if method == 'none' or not self.numeric_features:
            return df_processed, scaling_metadata, None
        
        # Select scaler
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()
        
        # Fit and transform
        df_processed[self.numeric_features] = scaler.fit_transform(
            df_processed[self.numeric_features]
        )
        
        # Store scaler parameters
        if hasattr(scaler, 'mean_'):
            scaling_metadata['means'] = scaler.mean_.tolist()
        if hasattr(scaler, 'scale_'):
            scaling_metadata['scales'] = scaler.scale_.tolist()
        if hasattr(scaler, 'data_min_'):
            scaling_metadata['min'] = scaler.data_min_.tolist()
        if hasattr(scaler, 'data_max_'):
            scaling_metadata['max'] = scaler.data_max_.tolist()
        
        return df_processed, scaling_metadata, scaler
    
    def select_features(
        self, 
        df: pd.DataFrame,
        method: str = 'mutual_info',
        k: Optional[int] = None,
        threshold: Optional[float] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Select most important features.
        
        Args:
            df: Input dataframe
            method: Feature selection method ('mutual_info', 'chi2', 'rf_importance')
            k: Number of features to select (None = auto)
            threshold: Minimum importance threshold
            
        Returns:
            Tuple of (dataframe with selected features, selection metadata)
        """
        logger.info(f"Selecting features using {method}...")
        
        if self.target_column not in df.columns:
            logger.warning("Target column not found, skipping feature selection")
            return df, {'method': method, 'selected_features': list(df.columns)}
        
        # Prepare data
        feature_cols = [col for col in df.columns if col != self.target_column]
        X = df[feature_cols]
        y = df[self.target_column]
        
        # Determine number of features to select
        if k is None:
            k = min(20, len(feature_cols))  # Default to 20 or all features
        
        # Feature selection
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
            selector.fit(X, y)
            scores = selector.scores_
            selected_mask = selector.get_support()
        else:
            # Default to all features
            selected_mask = np.ones(len(feature_cols), dtype=bool)
            scores = np.ones(len(feature_cols))
        
        # Get selected features
        selected_features = [col for col, mask in zip(feature_cols, selected_mask) if mask]
        
        # Create metadata
        feature_scores = {col: float(score) for col, score in zip(feature_cols, scores)}
        
        selection_metadata = {
            'method': method,
            'k': k,
            'n_original_features': len(feature_cols),
            'n_selected_features': len(selected_features),
            'selected_features': selected_features,
            'feature_scores': feature_scores,
            'selection_timestamp': datetime.now().isoformat()
        }
        
        # Filter dataframe
        selected_cols = selected_features + [self.target_column]
        df_selected = df[selected_cols].copy()
        
        logger.info(f"Selected {len(selected_features)} features from {len(feature_cols)}")
        
        return df_selected, selection_metadata
    
    def build_feature_metadata(
        self, 
        df: pd.DataFrame,
        imputation_meta: Dict,
        outlier_meta: Dict,
        encoding_meta: Dict,
        scaling_meta: Dict,
        selection_meta: Dict
    ) -> Dict[str, Any]:
        """
        Build comprehensive feature metadata.
        
        Args:
            df: Processed dataframe
            imputation_meta: Imputation metadata
            outlier_meta: Outlier handling metadata
            encoding_meta: Encoding metadata
            scaling_meta: Scaling metadata
            selection_meta: Feature selection metadata
            
        Returns:
            Dict with complete feature metadata
        """
        logger.info("Building feature metadata...")
        
        feature_metadata = {
            'metadata_version': '1.0',
            'created_timestamp': datetime.now().isoformat(),
            'original_features': {
                'numeric': self.numeric_features,
                'categorical': self.categorical_features,
                'target': self.target_column
            },
            'final_features': [col for col in df.columns if col != self.target_column],
            'transformations': {
                'imputation': imputation_meta,
                'outlier_handling': outlier_meta,
                'encoding': encoding_meta,
                'scaling': scaling_meta,
                'feature_selection': selection_meta
            },
            'feature_statistics': {}
        }
        
        # Compute statistics for final features
        for col in df.columns:
            if col == self.target_column:
                continue
            
            col_stats = {
                'dtype': str(df[col].dtype),
                'non_null_count': int(df[col].count()),
                'null_count': int(df[col].isnull().sum()),
                'unique_values': int(df[col].nunique())
            }
            
            if df[col].dtype in ['int64', 'float64']:
                col_stats.update({
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max())
                })
            
            feature_metadata['feature_statistics'][col] = col_stats
        
        self.feature_metadata = feature_metadata
        return feature_metadata
    
    def save_feature_metadata(self) -> None:
        """Save feature metadata to JSON file."""
        with open(self.feature_metadata_path, 'w') as f:
            json.dump(self.feature_metadata, f, indent=2, default=str)
        logger.info(f"Feature metadata saved to: {self.feature_metadata_path}")
    
    def save_feature_types(self) -> None:
        """Save feature types to JSON file."""
        feature_types = {
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features,
            'target_column': self.target_column,
            'created_timestamp': datetime.now().isoformat()
        }
        
        with open(self.feature_types_path, 'w') as f:
            json.dump(feature_types, f, indent=2)
        logger.info(f"Feature types saved to: {self.feature_types_path}")
    
    def save_processed_data(
        self, 
        df: pd.DataFrame,
        path: Optional[str] = None
    ) -> str:
        """
        Save processed data to CSV.
        
        Args:
            df: Processed dataframe
            path: Optional custom path
            
        Returns:
            str: Path to saved file
        """
        save_path = Path(path) if path else self.processed_path
        df.to_csv(save_path, index=False)
        logger.info(f"Processed data saved to: {save_path}")
        return str(save_path)
    
    def run_feature_engineering(
        self, 
        df: pd.DataFrame,
        target_column: str = 'is_fraud'
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run complete feature engineering pipeline.
        
        Args:
            df: Input dataframe
            target_column: Name of target column
            
        Returns:
            Tuple of (processed dataframe, feature metadata)
        """
        logger.info("="*60)
        logger.info("STARTING FEATURE ENGINEERING PIPELINE")
        logger.info("="*60)
        
        # 1. Identify column types
        column_types = self.identify_column_types(df, target_column)
        
        # 2. Handle missing values
        df, imputation_meta = self.handle_missing_values(
            df,
            numeric_strategy=self.feature_config.get('numeric', {}).get('imputation', 'median'),
            categorical_strategy=self.feature_config.get('categorical', {}).get('imputation', 'most_frequent')
        )
        
        # 3. Handle outliers
        if self.feature_config.get('numeric', {}).get('handle_outliers', True):
            df, outlier_meta = self.handle_outliers(
                df,
                method=self.feature_config.get('numeric', {}).get('outlier_method', 'iqr'),
                clip=True
            )
        else:
            outlier_meta = {'method': 'none', 'columns': {}}
        
        # 4. Encode categorical features
        df, encoding_meta = self.encode_categorical_features(
            df,
            method=self.feature_config.get('categorical', {}).get('encoding', 'label'),
            min_frequency=self.feature_config.get('categorical', {}).get('min_frequency', 0.01)
        )
        
        # 5. Scale numeric features
        df, scaling_meta, scaler = self.scale_numeric_features(
            df,
            method=self.feature_config.get('numeric', {}).get('scaling', 'standard')
        )
        
        # 6. Feature selection (optional)
        if self.feature_config.get('selection', {}).get('enabled', False):
            df, selection_meta = self.select_features(
                df,
                method=self.feature_config.get('selection', {}).get('method', 'mutual_info'),
                k=self.feature_config.get('selection', {}).get('n_features')
            )
        else:
            selection_meta = {
                'method': 'none',
                'selected_features': [col for col in df.columns if col != target_column]
            }
        
        # 7. Build and save metadata
        feature_metadata = self.build_feature_metadata(
            df, imputation_meta, outlier_meta, encoding_meta, scaling_meta, selection_meta
        )
        
        # 8. Save artifacts
        self.save_feature_metadata()
        self.save_feature_types()
        self.save_processed_data(df)
        
        # Save scaler if created
        if scaler is not None:
            scaler_path = self.artifacts_path / 'scaler.pkl'
            joblib.dump(scaler, scaler_path)
            logger.info(f"Scaler saved to: {scaler_path}")
        
        # Print summary
        self._print_summary(df, feature_metadata)
        
        logger.info("="*60)
        logger.info("FEATURE ENGINEERING COMPLETE")
        logger.info("="*60)
        
        return df, feature_metadata
    
    def _print_summary(self, df: pd.DataFrame, metadata: Dict) -> None:
        """Print feature engineering summary."""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING SUMMARY")
        print("="*60)
        
        print(f"\n📊 Original Features: {len(metadata['original_features']['numeric']) + len(metadata['original_features']['categorical'])}")
        print(f"   - Numeric: {len(metadata['original_features']['numeric'])}")
        print(f"   - Categorical: {len(metadata['original_features']['categorical'])}")
        
        print(f"\n📊 Final Features: {len(metadata['final_features'])}")
        
        print("\n🔧 Transformations Applied:")
        print(f"   - Imputation: {metadata['transformations']['imputation']['numeric_strategy']} (numeric), "
              f"{metadata['transformations']['imputation']['categorical_strategy']} (categorical)")
        print(f"   - Outlier Handling: {metadata['transformations']['outlier_handling']['method']}")
        print(f"   - Encoding: {metadata['transformations']['encoding']['method']}")
        print(f"   - Scaling: {metadata['transformations']['scaling']['method']}")
        print(f"   - Feature Selection: {metadata['transformations']['feature_selection']['method']}")
        
        print(f"\n💾 Processed data saved to: {self.processed_path}")
        print(f"💾 Metadata saved to: {self.feature_metadata_path}")
        print("="*60)


def main():
    """Main entry point for feature engineering."""
    import yaml
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from ingestion.ingest import DataIngestion
    
    # Load configuration
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Run ingestion
    ingestion = DataIngestion(config)
    df, _ = ingestion.run(source='synthetic')
    
    # Run feature engineering
    engineer = FeatureEngineer(config)
    df_processed, metadata = engineer.run_feature_engineering(df, target_column='is_fraud')


if __name__ == '__main__':
    main()