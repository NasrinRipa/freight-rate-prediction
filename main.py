"""
Freight Rate Prediction - Main Pipeline Orchestrator

This script runs the complete ML pipeline:
1. Data loading and preprocessing
2. Feature engineering
3. Model training and selection
4. Inference on validation data
5. Output validation and scoring
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import subprocess
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.modeling import ModelTrainer
from src.inference import InferencePipeline


class FreightRatePipeline:
    """Main pipeline orchestrator for freight rate prediction"""
    
    def __init__(self, config=None):
        """
        Initialize pipeline with configuration
        
        Args:
            config: Dictionary with configuration parameters
        """
        self.config = config or self.default_config()
        self.setup_directories()
        self.logger = self.setup_logger()
        
    @staticmethod
    def default_config():
        """Default configuration"""
        return {
            'data_dir': 'data',
            'results_dir': 'results',
            'train_file': 'train_test.csv',
            'validation_file': 'validation.csv',
            'validation_template': 'validation_predictions_template.csv',
            'december_file': 'december_chart_inputs.csv',
            'test_size': 0.2,
            'random_state': 42,
            'verbose': True,
        }
    
    def setup_directories(self):
        """Create necessary directories"""
        Path(self.config['results_dir']).mkdir(parents=True, exist_ok=True)
        
    def setup_logger(self):
        """Setup logging"""
        class SimpleLogger:
            def __init__(self, verbose=True):
                self.verbose = verbose
                
            def log(self, message, level='INFO'):
                if self.verbose:
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    print(f"[{timestamp}] [{level}] {message}")
        
        return SimpleLogger(self.config['verbose'])
    
    def print_section(self, title):
        """Print formatted section header"""
        print("\n" + "="*80)
        print(f"  {title.upper()}")
        print("="*80 + "\n")
    
    def load_data(self):
        """Load training and validation data"""
        self.print_section("Phase 1: Loading Data")
        
        try:
            # Load training data
            train_path = os.path.join(self.config['data_dir'], self.config['train_file'])
            self.df_train = pd.read_csv(train_path)
            self.logger.log(f"Loaded training data: {self.df_train.shape}")
            
            # Load validation data
            val_path = os.path.join(self.config['data_dir'], self.config['validation_file'])
            self.df_validation = pd.read_csv(val_path)
            self.logger.log(f"Loaded validation data: {self.df_validation.shape}")
            
            # Load december reference data
            dec_path = os.path.join(self.config['data_dir'], self.config['december_file'])
            self.df_december = pd.read_csv(dec_path)
            self.logger.log(f"Loaded december reference data: {self.df_december.shape}")
            
            self.logger.log("✓ Data loading complete")
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error loading data: {str(e)}", level='ERROR')
            return False
    
    def preprocess_data(self):
        """Preprocess training data"""
        self.print_section("Phase 2: Data Preprocessing")
        
        try:
            # Initialize preprocessor
            self.preprocessor = DataPreprocessor()
            self.logger.log("DataPreprocessor initialized")
            
            # Apply preprocessing pipeline
            self.logger.log("Removing duplicates...")
            df_clean = self.preprocessor.remove_duplicates(self.df_train)
            
            self.logger.log("Handling missing values...")
            df_clean = self.preprocessor.handle_missing_values(df_clean)
            
            self.logger.log("Handling outliers...")
            df_clean = self.preprocessor.handle_outliers(df_clean)
            
            # Separate features and target
            self.X_train = df_clean.drop('posted_rate', axis=1)
            self.y_train = df_clean['posted_rate']
            
            self.logger.log(f"Features shape: {self.X_train.shape}")
            self.logger.log(f"Target shape: {self.y_train.shape}")
            self.logger.log("✓ Preprocessing complete")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error in preprocessing: {str(e)}", level='ERROR')
            return False
    
    def engineer_features(self):
        """Apply feature engineering"""
        self.print_section("Phase 3: Feature Engineering")
        
        try:
            # Initialize feature engineer
            self.fe = FeatureEngineer()
            self.logger.log("FeatureEngineer initialized")
            
            # Apply feature engineering pipeline
            self.X_train = self.fe.feature_engineering_pipeline(self.X_train, fit=True)
            
            self.logger.log(f"Engineered features shape: {self.X_train.shape}")
            self.logger.log("✓ Feature engineering complete")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error in feature engineering: {str(e)}", level='ERROR')
            return False
    
    def scale_features(self):
        """Scale numerical features"""
        self.print_section("Phase 4: Feature Scaling")
        
        try:
            self.logger.log("Fitting scaler on training data...")
            self.X_train = self.preprocessor.transform_data(self.X_train, fit=True)
            
            self.logger.log(f"Scaled features shape: {self.X_train.shape}")
            self.logger.log("✓ Feature scaling complete")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error in feature scaling: {str(e)}", level='ERROR')
            return False
    
    def split_data(self):
        """Split data into train and validation sets"""
        self.print_section("Phase 5: Train-Validation Split")
        
        try:
            from sklearn.model_selection import train_test_split
            
            self.X_train_split, self.X_val, self.y_train_split, self.y_val = train_test_split(
                self.X_train, 
                self.y_train,
                test_size=self.config['test_size'],
                random_state=self.config['random_state']
            )
            
            self.logger.log(f"Training set: {self.X_train_split.shape[0]} samples")
            self.logger.log(f"Validation set: {self.X_val.shape[0]} samples")
            self.logger.log("✓ Data split complete")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error in data split: {str(e)}", level='ERROR')
            return False
    
    def train_models(self):
        """Train multiple models and select best"""
        self.print_section("Phase 6: Model Training")
        
        try:
            # Initialize trainer
            self.trainer = ModelTrainer()
            self.logger.log("ModelTrainer initialized")
            
            # Train multiple models
            self.logger.log("Training multiple models...")
            models, results = self.trainer.train_multiple_models(
                self.X_train_split, 
                self.y_train_split,
                self.X_val, 
                self.y_val
            )
            
            # Compare models
            self.logger.log("Comparing models...")
            comparison_df = self.trainer.compare_models(metric='val_r2')
            
            # Select best model
            self.logger.log("Selecting best model...")
            best_model_name, best_model = self.trainer.select_best_model(metric='val_r2')
            
            # Hyperparameter tuning
            self.logger.log(f"Tuning {best_model_name}...")
            best_model_tuned = self.trainer.tune_best_model(
                self.X_train_split, 
                self.y_train_split,
                self.X_val, 
                self.y_val, 
                best_model_name
            )
            
            # Retrain on full data
            self.trainer.best_model = best_model_tuned
            self.logger.log("Retraining on full dataset...")
            self.final_model = self.trainer.retrain_on_full_data(self.X_train, self.y_train)
            
            self.logger.log(f"✓ Model training complete")
            self.logger.log(f"Best Model: {best_model_name}")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error in model training: {str(e)}", level='ERROR')
            return False
    
    def save_artifacts(self):
        """Save trained components"""
        self.print_section("Phase 7: Saving Artifacts")
        
        try:
            # Save preprocessor
            preprocessor_path = os.path.join(self.config['results_dir'], 'preprocessor.pkl')
            joblib.dump(self.preprocessor, preprocessor_path)
            self.logger.log(f"Saved preprocessor: {preprocessor_path}")
            
            # Save feature engineer
            fe_path = os.path.join(self.config['results_dir'], 'feature_engineer.pkl')
            joblib.dump(self.fe, fe_path)
            self.logger.log(f"Saved feature engineer: {fe_path}")
            
            # Save final model
            model_path = os.path.join(self.config['results_dir'], 'best_model.pkl')
            joblib.dump(self.final_model, model_path)
            self.logger.log(f"Saved best model: {model_path}")
            
            # Save scaler
            scaler_path = os.path.join(self.config['results_dir'], 'scaler.pkl')
            joblib.dump(self.preprocessor.scaler, scaler_path)
            self.logger.log(f"Saved scaler: {scaler_path}")
            
            self.logger.log("✓ Artifacts saved")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error saving artifacts: {str(e)}", level='ERROR')
            return False
    
    def generate_predictions(self):
        """Generate predictions on validation data"""
        self.print_section("Phase 8: Generating Predictions")
        
        try:
            # Create inference pipeline
            inference = InferencePipeline(self.preprocessor, self.fe, self.final_model)
            self.logger.log("InferencePipeline initialized")
            
            # Generate predictions
            self.logger.log("Generating predictions on validation data...")
            predictions_df = inference.predict(self.df_validation, load_id_col='load_id')
            
            # Validate output
            is_valid = inference.validate_output(predictions_df, expected_rows=12000)
            
            if not is_valid:
                self.logger.log("✗ Output validation failed", level='ERROR')
                return False
            
            # Save predictions
            output_path = os.path.join(self.config['data_dir'], 'validation_predictions.csv')
            inference.save_predictions(predictions_df, output_path)
            
            self.predictions_df = predictions_df
            self.logger.log("✓ Predictions generated and saved")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error generating predictions: {str(e)}", level='ERROR')
            return False
    
    def generate_december_predictions(self):
        """Generate predictions for december reference data"""
        self.print_section("Phase 9: December Reference Predictions")
        
        try:
            # Create inference pipeline
            inference = InferencePipeline(self.preprocessor, self.fe, self.final_model)
            
            # Prepare december data
            df_dec = self.df_december.copy()
            load_ids = df_dec['load_id'].values if 'load_id' in df_dec.columns else None
            
            # Drop non-feature columns
            df_dec_features = df_dec.drop([col for col in ['load_id', 'predicted_rate'] 
                                          if col in df_dec.columns], axis=1, errors='ignore')
            
            # Apply preprocessing
            self.logger.log("Preprocessing december data...")
            df_dec_features = self.preprocessor.handle_missing_values(df_dec_features)
            df_dec_features = self.preprocessor.handle_outliers(df_dec_features)
            
            # Apply feature engineering
            self.logger.log("Applying feature engineering...")
            categorical_cols = df_dec_features.select_dtypes(include=['object']).columns.tolist()
            if 'date' in categorical_cols:
                categorical_cols.remove('date')
            df_dec_features = self.fe.encode_categorical(df_dec_features, categorical_cols, fit=False)
            
            if 'date' in df_dec_features.columns:
                df_dec_features = self.fe.create_temporal_features(df_dec_features, date_col='date')
            
            # Create interactions
            if 'distance' in df_dec_features.columns and 'weight' in df_dec_features.columns:
                df_dec_features = self.fe.create_interaction_features(
                    df_dec_features, 
                    [('distance', 'weight')]
                )
            
            # Create polynomials
            if 'distance' in df_dec_features.columns:
                df_dec_features = self.fe.create_polynomial_features(
                    df_dec_features, 
                    ['distance'], 
                    degree=2
                )
            
            # Create log features
            if 'weight' in df_dec_features.columns:
                df_dec_features = self.fe.create_log_features(df_dec_features, ['weight'])
            
            # Scale
            self.logger.log("Scaling features...")
            df_dec_features = self.preprocessor.transform_data(df_dec_features, fit=False)
            
            # Generate predictions
            self.logger.log("Generating predictions...")
            dec_predictions = self.final_model.predict(df_dec_features)
            
            # Create output dataframe with original columns
            df_dec_output = self.df_december.copy()
            df_dec_output['predicted_rate'] = dec_predictions
            
            # Save december predictions
            dec_output_path = os.path.join(self.config['data_dir'], self.config['december_file'])
            df_dec_output.to_csv(dec_output_path, index=False)
            
            self.logger.log(f"Saved december predictions: {dec_output_path}")
            self.logger.log(f"December predictions - Min: ${dec_predictions.min():.2f}, Max: ${dec_predictions.max():.2f}")
            self.logger.log("✓ December predictions generated")
            
            return True
            
        except Exception as e:
            self.logger.log(f"✗ Error generating december predictions: {str(e)}", level='ERROR')
            return False
    
    def run_scorer(self):
        """Run score.py for validation and chart generation"""
        self.print_section("Phase 10: Running Scorer")
        
        try:
            # Check if score.py exists
            if not os.path.exists('score.py'):
                self.logger.log("score.py not found in current directory", level='WARNING')
                return False
            
            # Run score.py
            self.logger.log("Running score.py...")
            result = subprocess.run([
                sys.executable, 'score.py',
                '--predictions', os.path.join(self.config['data_dir'], 'validation_predictions.csv'),
                '--december-predictions', os.path.join(self.config['data_dir'], self.config['december_file']),
                '--output-dir', self.config['results_dir']
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                self.logger.log("Score output:")
                for line in result.stdout.split('\n'):
                    if line.strip():
                        self.logger.log(f"  {line}")
                self.logger.log("✓ Scorer validation passed")
                return True
            else:
                self.logger.log(f"Scorer error: {result.stderr}", level='ERROR')
                return False
                
        except Exception as e:
            self.logger.log(f"✗ Error running scorer: {str(e)}", level='ERROR')
            return False
    
    def print_summary(self):
        """Print pipeline summary"""
        self.print_section("Pipeline Summary")
        
        print(f"Training Data: {self.df_train.shape[0]:,} samples")
        print(f"Features: {self.X_train.shape[1]}")
        print(f"\nBest Model: {self.trainer.best_model_name}")
        print(f"Validation R²: {self.trainer.results[self.trainer.best_model_name]['val_r2']:.4f}")
        print(f"Validation RMSE: ${self.trainer.results[self.trainer.best_model_name]['val_rmse']:.2f}")
        print(f"\nPredictions Generated: {len(self.predictions_df)}")
        print(f"Output File: data/validation_predictions.csv")
        print(f"December Chart: results/candidate_december.png")
        print(f"\n✓ PIPELINE COMPLETE!")
    
    def run(self):
        """Run complete pipeline"""
        self.print_section("Freight Rate Prediction Pipeline")
        self.logger.log("Starting pipeline execution...")
        
        # Execute phases
        phases = [
            ("Loading Data", self.load_data),
            ("Preprocessing", self.preprocess_data),
            ("Feature Engineering", self.engineer_features),
            ("Feature Scaling", self.scale_features),
            ("Data Split", self.split_data),
            ("Model Training", self.train_models),
            ("Saving Artifacts", self.save_artifacts),
            ("Generating Predictions", self.generate_predictions),
            ("December Predictions", self.generate_december_predictions),
            ("Running Scorer", self.run_scorer),
        ]
        
        for phase_name, phase_func in phases:
            success = phase_func()
            if not success:
                self.logger.log(f"✗ Pipeline stopped at: {phase_name}", level='ERROR')
                return False
        
        self.print_summary()
        return True


def main():
    """Main entry point"""
    # Create and run pipeline
    pipeline = FreightRatePipeline()
    
    success = pipeline.run()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()