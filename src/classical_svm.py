import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
import joblib
from utils import ResultsLogger, calculate_metrics

class ClassicalSVM:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.logger = ResultsLogger()
        self.best_model = None
        self.best_params_ = None
        
    def train_with_hyperparameter_tuning(self, X_train, y_train):
        """Train SVM with hyperparameter tuning"""
        print("Training Classical SVM with Hyperparameter Tuning...")
        
        # Define parameter grid for different kernels
        param_grids = {
            'linear': {'C': [0.1, 1, 10, 100]},
            'rbf': {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.1, 0.01]},
            'poly': {'C': [0.1, 1, 10], 'degree': [2, 3], 'gamma': ['scale', 'auto']}
        }
        
        best_score = 0
        best_model = None
        best_kernel = None
        
        for kernel in ['linear', 'rbf', 'poly']:
            print(f"\nTraining SVM with {kernel} kernel...")
            
            svm = SVC(kernel=kernel, random_state=self.random_state)
            grid_search = GridSearchCV(
                svm, param_grids[kernel], cv=5, scoring='accuracy', n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            
            if grid_search.best_score_ > best_score:
                best_score = grid_search.best_score_
                best_model = grid_search.best_estimator_
                best_kernel = kernel
                self.best_params_ = grid_search.best_params_
                
            print(f"Best {kernel} SVM score: {grid_search.best_score_:.4f}")
            print(f"Best parameters: {grid_search.best_params_}")
        
        self.best_model = best_model
        print(f"\nOverall best kernel: {best_kernel}")
        print(f"Overall best parameters: {self.best_params_}")
        
        return best_model
    
    def train_simple(self, X_train, y_train, kernel='rbf', C=1.0, gamma='scale'):
        """Train SVM without hyperparameter tuning"""
        print(f"Training Classical SVM with {kernel} kernel...")
        
        self.best_model = SVC(
            kernel=kernel, C=C, gamma=gamma, random_state=self.random_state
        )
        self.best_model.fit(X_train, y_train)
        
        return self.best_model
    
    def evaluate(self, X_test, y_test, model_name="Classical_SVM"):
        """Evaluate the model and save results"""
        if self.best_model is None:
            raise ValueError("Model not trained yet. Call train_with_hyperparameter_tuning or train_simple first.")
        
        y_pred = self.best_model.predict(X_test)
        
        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred)
        
        # Print results
        print(f"\n{model_name} Results:")
        print("=" * 50)
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        
        # Save results
        self.logger.save_metrics(model_name, metrics)
        self.logger.plot_confusion_matrix(y_test, y_pred, model_name)
        
        # Save model
        joblib.dump(self.best_model, f'../results/models/{model_name}.pkl')
        
        return metrics, y_pred
    
    def predict(self, X):
        """Make predictions using trained model"""
        if self.best_model is None:
            raise ValueError("Model not trained yet.")
        return self.best_model.predict(X)