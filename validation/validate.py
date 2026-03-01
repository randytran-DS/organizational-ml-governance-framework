"""
Data Validation Module
======================

Comprehensive data validation including:
- Schema enforcement
- Null threshold checks
- Range checks and outlier detection
- Type validation
- Duplicate detection
- Data Quality Score computation

Author: Randy Tran
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
import numpy as np
from scipy import stats

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataValidator:
    """
    Comprehensive data validation class.
    
    Attributes:
        config (Dict[str, Any]): Configuration dictionary
        report_path (Path): Path to save validation report
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DataValidator with configuration.
        
        Args:
            config: Configuration dictionary containing validation settings
        """
        self.config = config
        self.validation_config = config.get('validation', {})
        self.report_path = Path(self.validation_config.get('report_path', 'metadata/validation_report.json'))
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize validation results
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'checks': {},
            'warnings': [],
            'errors': [],
            'quality_score': None,
            'passed': False
        }
        
        logger.info("DataValidator initialized")
    
    def validate_schema(
        self, 
        df: pd.DataFrame, 
        expected_columns: Optional[List[str]] = None,
        expected_dtypes: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Validate dataframe schema against expected structure.
        
        Args:
            df: Input dataframe
            expected_columns: List of required column names
            expected_dtypes: Dictionary of column -> expected dtype
            
        Returns:
            Dict with validation results
        """
        logger.info("Running schema validation...")
        
        check_result = {
            'passed': True,
            'missing_columns': [],
            'extra_columns': [],
            'dtype_mismatches': [],
            'actual_dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
        }
        
        # Check for required columns
        if expected_columns:
            missing = set(expected_columns) - set(df.columns)
            if missing:
                check_result['missing_columns'] = list(missing)
                check_result['passed'] = False
                self.results['errors'].append(f"Missing columns: {missing}")
        
        # Check for unexpected columns
        if expected_columns:
            extra = set(df.columns) - set(expected_columns)
            if extra:
                check_result['extra_columns'] = list(extra)
                self.results['warnings'].append(f"Extra columns found: {extra}")
        
        # Check dtypes
        if expected_dtypes:
            for col, expected_dtype in expected_dtypes.items():
                if col in df.columns:
                    actual_dtype = str(df[col].dtype)
                    if expected_dtype not in actual_dtype:
                        check_result['dtype_mismatches'].append({
                            'column': col,
                            'expected': expected_dtype,
                            'actual': actual_dtype
                        })
                        check_result['passed'] = False
        
        self.results['checks']['schema'] = check_result
        logger.info(f"Schema validation: {'PASSED' if check_result['passed'] else 'FAILED'}")
        
        return check_result
    
    def check_null_thresholds(
        self, 
        df: pd.DataFrame,
        warning_threshold: float = 0.05,
        error_threshold: float = 0.20
    ) -> Dict[str, Any]:
        """
        Check null value percentages against thresholds.
        
        Args:
            df: Input dataframe
            warning_threshold: Proportion of nulls to trigger warning (default 5%)
            error_threshold: Proportion of nulls to trigger error (default 20%)
            
        Returns:
            Dict with null analysis results
        """
        logger.info("Checking null thresholds...")
        
        null_counts = df.isnull().sum()
        null_pcts = (null_counts / len(df) * 100).round(2)
        
        check_result = {
            'passed': True,
            'warning_threshold': warning_threshold,
            'error_threshold': error_threshold,
            'column_analysis': {},
            'columns_with_warnings': [],
            'columns_with_errors': []
        }
        
        for col in df.columns:
            null_pct = null_pcts[col]
            analysis = {
                'null_count': int(null_counts[col]),
                'null_percentage': float(null_pct),
                'status': 'ok'
            }
            
            if null_pct >= error_threshold * 100:
                analysis['status'] = 'error'
                check_result['columns_with_errors'].append(col)
                check_result['passed'] = False
                self.results['errors'].append(
                    f"Column '{col}' has {null_pct:.1f}% nulls (error threshold: {error_threshold*100}%)"
                )
            elif null_pct >= warning_threshold * 100:
                analysis['status'] = 'warning'
                check_result['columns_with_warnings'].append(col)
                self.results['warnings'].append(
                    f"Column '{col}' has {null_pct:.1f}% nulls (warning threshold: {warning_threshold*100}%)"
                )
            
            check_result['column_analysis'][col] = analysis
        
        # Overall null summary
        check_result['total_nulls'] = int(null_counts.sum())
        check_result['overall_null_pct'] = float((null_counts.sum() / (len(df) * len(df.columns)) * 100).round(2))
        
        self.results['checks']['null_thresholds'] = check_result
        logger.info(f"Null threshold check: {'PASSED' if check_result['passed'] else 'FAILED'}")
        
        return check_result
    
    def check_ranges_and_outliers(
        self, 
        df: pd.DataFrame,
        zscore_threshold: float = 3.0,
        iqr_multiplier: float = 1.5
    ) -> Dict[str, Any]:
        """
        Detect outliers using Z-score and IQR methods.
        
        Args:
            df: Input dataframe
            zscore_threshold: Z-score threshold for outlier detection
            iqr_multiplier: IQR multiplier for outlier bounds
            
        Returns:
            Dict with outlier analysis results
        """
        logger.info("Checking ranges and outliers...")
        
        check_result = {
            'passed': True,
            'zscore_threshold': zscore_threshold,
            'iqr_multiplier': iqr_multiplier,
            'numeric_columns': {},
            'columns_with_outliers': []
        }
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_data = df[col].dropna()
            
            if len(col_data) == 0:
                continue
            
            # Basic statistics
            stats_dict = {
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'mean': float(col_data.mean()),
                'std': float(col_data.std()),
                'median': float(col_data.median()),
                'q1': float(col_data.quantile(0.25)),
                'q3': float(col_data.quantile(0.75))
            }
            
            # Z-score outliers
            z_scores = np.abs(stats.zscore(col_data))
            zscore_outliers = int((z_scores > zscore_threshold).sum())
            
            # IQR outliers
            iqr = stats_dict['q3'] - stats_dict['q1']
            lower_bound = stats_dict['q1'] - iqr_multiplier * iqr
            upper_bound = stats_dict['q3'] + iqr_multiplier * iqr
            iqr_outliers = int(((col_data < lower_bound) | (col_data > upper_bound)).sum())
            
            outlier_pct = max(zscore_outliers, iqr_outliers) / len(col_data) * 100
            
            stats_dict.update({
                'zscore_outliers': zscore_outliers,
                'iqr_outliers': iqr_outliers,
                'outlier_percentage': round(outlier_pct, 2),
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound)
            })
            
            # Flag if significant outliers
            if outlier_pct > 5:  # More than 5% outliers
                check_result['columns_with_outliers'].append(col)
                self.results['warnings'].append(
                    f"Column '{col}' has {outlier_pct:.1f}% potential outliers"
                )
            
            check_result['numeric_columns'][col] = stats_dict
        
        self.results['checks']['range_outliers'] = check_result
        logger.info(f"Range/outlier check: {'PASSED' if check_result['passed'] else 'WARNING'}")
        
        return check_result
    
    def check_duplicates(
        self, 
        df: pd.DataFrame,
        subset: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Detect duplicate records in the dataframe.
        
        Args:
            df: Input dataframe
            subset: Columns to consider for duplicate detection (None = all columns)
            
        Returns:
            Dict with duplicate analysis results
        """
        logger.info("Checking for duplicates...")
        
        check_result = {
            'passed': True,
            'subset_columns': subset,
            'total_rows': len(df),
            'duplicate_rows': 0,
            'duplicate_percentage': 0.0,
            'unique_rows': len(df)
        }
        
        # Count duplicates
        duplicates = df.duplicated(subset=subset, keep='first')
        check_result['duplicate_rows'] = int(duplicates.sum())
        check_result['duplicate_percentage'] = round(
            (check_result['duplicate_rows'] / len(df)) * 100, 2
        )
        check_result['unique_rows'] = len(df) - check_result['duplicate_rows']
        
        # Flag if high duplicate rate
        if check_result['duplicate_percentage'] > 10:
            check_result['passed'] = False
            self.results['errors'].append(
                f"High duplicate rate: {check_result['duplicate_percentage']}%"
            )
        elif check_result['duplicate_percentage'] > 5:
            self.results['warnings'].append(
                f"Moderate duplicate rate: {check_result['duplicate_percentage']}%"
            )
        
        self.results['checks']['duplicates'] = check_result
        logger.info(f"Duplicate check: {'PASSED' if check_result['passed'] else 'FAILED'}")
        
        return check_result
    
    def check_data_types(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze and validate data types for each column.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict with data type analysis
        """
        logger.info("Analyzing data types...")
        
        check_result = {
            'passed': True,
            'columns': {}
        }
        
        for col in df.columns:
            col_data = df[col].dropna()
            
            if len(col_data) == 0:
                col_type = 'empty'
                type_score = 1.0
            elif df[col].dtype == 'object':
                # Check if it could be numeric
                try:
                    pd.to_numeric(col_data)
                    col_type = 'string_potentially_numeric'
                    type_score = 0.7
                    self.results['warnings'].append(
                        f"Column '{col}' is string but may be numeric"
                    )
                except (ValueError, TypeError):
                    # Check if it could be datetime
                    try:
                        pd.to_datetime(col_data)
                        col_type = 'string_potentially_datetime'
                        type_score = 0.8
                        self.results['warnings'].append(
                            f"Column '{col}' is string but may be datetime"
                        )
                    except (ValueError, TypeError):
                        col_type = 'string'
                        type_score = 1.0
            elif 'datetime' in str(df[col].dtype):
                col_type = 'datetime'
                type_score = 1.0
            elif 'int' in str(df[col].dtype):
                col_type = 'integer'
                type_score = 1.0
            elif 'float' in str(df[col].dtype):
                col_type = 'float'
                type_score = 1.0
            elif 'bool' in str(df[col].dtype):
                col_type = 'boolean'
                type_score = 1.0
            elif 'category' in str(df[col].dtype):
                col_type = 'categorical'
                type_score = 1.0
            else:
                col_type = str(df[col].dtype)
                type_score = 0.9
            
            check_result['columns'][col] = {
                'dtype': str(df[col].dtype),
                'inferred_type': col_type,
                'type_score': type_score,
                'unique_values': int(df[col].nunique()),
                'null_count': int(df[col].isnull().sum())
            }
        
        self.results['checks']['data_types'] = check_result
        logger.info("Data type analysis completed")
        
        return check_result
    
    def check_statistical_distribution(
        self, 
        df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Analyze statistical distribution of numeric features.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict with distribution analysis
        """
        logger.info("Analyzing statistical distributions...")
        
        check_result = {
            'numeric_columns': {}
        }
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_data = df[col].dropna()
            
            if len(col_data) < 10:
                continue
            
            # Calculate statistics
            stats_dict = {
                'count': int(len(col_data)),
                'mean': float(col_data.mean()),
                'std': float(col_data.std()),
                'min': float(col_data.min()),
                'q1': float(col_data.quantile(0.25)),
                'median': float(col_data.median()),
                'q3': float(col_data.quantile(0.75)),
                'max': float(col_data.max()),
                'skewness': float(col_data.skew()),
                'kurtosis': float(col_data.kurtosis()),
                'coefficient_of_variation': float(col_data.std() / col_data.mean() * 100) if col_data.mean() != 0 else None
            }
            
            # Interpret skewness
            if abs(stats_dict['skewness']) > 1:
                stats_dict['skewness_interpretation'] = 'highly_skewed'
            elif abs(stats_dict['skewness']) > 0.5:
                stats_dict['skewness_interpretation'] = 'moderately_skewed'
            else:
                stats_dict['skewness_interpretation'] = 'approximately_symmetric'
            
            check_result['numeric_columns'][col] = stats_dict
        
        self.results['checks']['statistical_distribution'] = check_result
        logger.info("Statistical distribution analysis completed")
        
        return check_result
    
    def compute_quality_score(
        self, 
        df: pd.DataFrame,
        weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Compute overall Data Quality Score (0-100).
        
        Components:
        - Completeness (40%): Missing values
        - Validity (30%): Type/range violations
        - Consistency (20%): Duplicates
        - Uniqueness (10%): Duplicate records
        
        Args:
            df: Input dataframe
            weights: Custom weights for each component
            
        Returns:
            Dict with quality score breakdown
        """
        logger.info("Computing Data Quality Score...")
        
        if weights is None:
            weights = self.validation_config.get('quality_score_weights', {
                'completeness': 0.40,
                'validity': 0.30,
                'consistency': 0.20,
                'uniqueness': 0.10
            })
        
        # 1. Completeness Score (inverse of null percentage)
        total_cells = df.shape[0] * df.shape[1]
        null_cells = df.isnull().sum().sum()
        completeness_score = ((total_cells - null_cells) / total_cells) * 100
        
        # 2. Validity Score (based on type consistency and range violations)
        validity_issues = 0
        total_checks = 0
        
        # Check for mixed types in object columns
        for col in df.select_dtypes(include=['object']).columns:
            total_checks += 1
            col_data = df[col].dropna()
            if len(col_data) > 0:
                # Check for mixed types
                types = col_data.apply(type).nunique()
                if types > 1:
                    validity_issues += 1
        
        # Check for infinite values in numeric columns
        for col in df.select_dtypes(include=[np.number]).columns:
            total_checks += 1
            if np.isinf(df[col]).sum() > 0:
                validity_issues += 1
        
        validity_score = ((total_checks - validity_issues) / max(total_checks, 1)) * 100
        
        # 3. Consistency Score (based on contradictions)
        # For simplicity, we'll use duplicate detection as a proxy
        consistency_score = 100  # Placeholder - could add more checks
        
        # 4. Uniqueness Score (inverse of duplicate percentage)
        duplicate_pct = (df.duplicated().sum() / len(df)) * 100
        uniqueness_score = 100 - duplicate_pct
        
        # Compute weighted overall score
        quality_score = (
            completeness_score * weights['completeness'] +
            validity_score * weights['validity'] +
            consistency_score * weights['consistency'] +
            uniqueness_score * weights['uniqueness']
        )
        
        # Determine quality grade
        if quality_score >= 90:
            grade = 'A'
            interpretation = 'Excellent - Ready for production'
        elif quality_score >= 80:
            grade = 'B'
            interpretation = 'Good - Minor issues to address'
        elif quality_score >= 70:
            grade = 'C'
            interpretation = 'Fair - Review recommended'
        elif quality_score >= 60:
            grade = 'D'
            interpretation = 'Poor - Significant issues'
        else:
            grade = 'F'
            interpretation = 'Critical - Data not suitable for ML'
        
        check_result = {
            'overall_score': round(quality_score, 2),
            'grade': grade,
            'interpretation': interpretation,
            'weights': weights,
            'components': {
                'completeness': {
                    'score': round(completeness_score, 2),
                    'weight': weights['completeness'],
                    'contribution': round(completeness_score * weights['completeness'], 2)
                },
                'validity': {
                    'score': round(validity_score, 2),
                    'weight': weights['validity'],
                    'contribution': round(validity_score * weights['validity'], 2)
                },
                'consistency': {
                    'score': round(consistency_score, 2),
                    'weight': weights['consistency'],
                    'contribution': round(consistency_score * weights['consistency'], 2)
                },
                'uniqueness': {
                    'score': round(uniqueness_score, 2),
                    'weight': weights['uniqueness'],
                    'contribution': round(uniqueness_score * weights['uniqueness'], 2)
                }
            }
        }
        
        self.results['quality_score'] = check_result
        self.results['passed'] = quality_score >= 70  # Pass if score >= 70
        
        logger.info(f"Quality Score: {quality_score:.2f} (Grade: {grade})")
        
        return check_result
    
    def generate_data_profile(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive data profile summary.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict with data profile
        """
        logger.info("Generating data profile...")
        
        profile = {
            'dataset_info': {
                'n_rows': len(df),
                'n_columns': len(df.columns),
                'memory_usage_mb': float(df.memory_usage(deep=True).sum() / 1024 / 1024),
            },
            'column_summary': {},
            'target_analysis': None
        }
        
        # Analyze each column
        for col in df.columns:
            col_profile = {
                'dtype': str(df[col].dtype),
                'non_null_count': int(df[col].count()),
                'null_count': int(df[col].isnull().sum()),
                'null_percentage': round((df[col].isnull().sum() / len(df)) * 100, 2),
            }
            
            if df[col].dtype in ['int64', 'float64']:
                col_profile.update({
                    'unique_values': int(df[col].nunique()),
                    'mean': float(df[col].mean()) if df[col].count() > 0 else None,
                    'std': float(df[col].std()) if df[col].count() > 0 else None,
                    'min': float(df[col].min()) if df[col].count() > 0 else None,
                    'max': float(df[col].max()) if df[col].count() > 0 else None,
                })
            else:
                col_profile.update({
                    'unique_values': int(df[col].nunique()),
                    'top_value': str(df[col].mode().iloc[0]) if df[col].count() > 0 else None,
                    'top_frequency': int(df[col].value_counts().iloc[0]) if df[col].count() > 0 else None,
                })
            
            profile['column_summary'][col] = col_profile
        
        # Target variable analysis (if 'is_fraud' exists)
        target_col = 'is_fraud'
        if target_col in df.columns:
            target_counts = df[target_col].value_counts()
            profile['target_analysis'] = {
                'column': target_col,
                'class_distribution': target_counts.to_dict(),
                'class_percentages': (target_counts / len(df) * 100).round(2).to_dict(),
                'imbalance_ratio': float(target_counts.min() / target_counts.max()) if len(target_counts) > 1 else 1.0,
                'is_imbalanced': (target_counts.min() / target_counts.max()) < 0.1
            }
        
        self.results['data_profile'] = profile
        return profile
    
    def save_report(self, path: Optional[str] = None) -> str:
        """
        Save validation report to JSON file.
        
        Args:
            path: Optional custom path for report
            
        Returns:
            str: Path to saved report
        """
        save_path = Path(path) if path else self.report_path
        
        with open(save_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info(f"Validation report saved to: {save_path}")
        return str(save_path)
    
    def run_full_validation(
        self, 
        df: pd.DataFrame,
        expected_columns: Optional[List[str]] = None,
        expected_dtypes: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Run complete validation pipeline.
        
        Args:
            df: Input dataframe
            expected_columns: Optional expected column names
            expected_dtypes: Optional expected data types
            
        Returns:
            Dict with complete validation results
        """
        logger.info("="*60)
        logger.info("STARTING FULL DATA VALIDATION")
        logger.info("="*60)
        
        # Run all checks
        self.validate_schema(df, expected_columns, expected_dtypes)
        self.check_null_thresholds(df)
        self.check_ranges_and_outliers(df)
        self.check_duplicates(df)
        self.check_data_types(df)
        self.check_statistical_distribution(df)
        self.compute_quality_score(df)
        self.generate_data_profile(df)
        
        # Save report
        self.save_report()
        
        # Print summary
        self._print_summary()
        
        logger.info("="*60)
        logger.info("VALIDATION COMPLETE")
        logger.info("="*60)
        
        return self.results
    
    def _print_summary(self) -> None:
        """Print validation summary to console."""
        print("\n" + "="*60)
        print("DATA VALIDATION SUMMARY")
        print("="*60)
        
        if self.results['quality_score']:
            qs = self.results['quality_score']
            print(f"\n📊 Quality Score: {qs['overall_score']}/100 (Grade: {qs['grade']})")
            print(f"   {qs['interpretation']}")
        
        print(f"\n✅ Checks Passed: {sum(1 for c in self.results['checks'].values() if c.get('passed', True))}")
        print(f"⚠️  Warnings: {len(self.results['warnings'])}")
        print(f"❌ Errors: {len(self.results['errors'])}")
        
        if self.results['warnings']:
            print("\n⚠️  WARNINGS:")
            for w in self.results['warnings'][:5]:  # Show first 5
                print(f"   - {w}")
        
        if self.results['errors']:
            print("\n❌ ERRORS:")
            for e in self.results['errors'][:5]:  # Show first 5
                print(f"   - {e}")
        
        print("\n" + "="*60)


def main():
    """Main entry point for data validation."""
    import yaml
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from ingestion.ingest import DataIngestion
    
    # Load configuration
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # First, run ingestion to get data
    ingestion = DataIngestion(config)
    df, _ = ingestion.run(source='synthetic')
    
    # Run validation
    validator = DataValidator(config)
    results = validator.run_full_validation(df)


if __name__ == '__main__':
    main()