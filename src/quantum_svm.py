import numpy as np
from qiskit import Aer
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap, PauliFeatureMap
from qiskit_machine_learning.kernels import QuantumKernel
from qiskit_machine_learning.algorithms import QSVC
import warnings
warnings.filterwarnings('ignore')
from .utils import ResultsLogger, calculate_metrics

class QuantumSVM:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.logger = ResultsLogger()
        self.model = None
        self.feature_map = None
        self.kernel = None
        self.backend = Aer.get_backend('qasm_simulator')
        
    def create_feature_map(self, n_features, feature_map_type='zz', reps=2):
        """Create quantum feature map"""
        if feature_map_type.lower() == 'z':
            self.feature_map = ZFeatureMap(feature_dimension=n_features, reps=reps)
        elif feature_map_type.lower() == 'pauli':
            self.feature_map = PauliFeatureMap(feature_dimension=n_features, reps=reps, 
                                             paulis=['Z', 'Y', 'X'])
        else:  # Default to ZZFeatureMap
            self.feature_map = ZZFeatureMap(feature_dimension=n_features, reps=reps)
        
        print(f"Created {feature_map_type.upper()}FeatureMap with {n_features} qubits, reps={reps}")
        return self.feature_map
    
    def train(self, X_train, y_train, feature_map_type='zz', reps=2, sample_fraction=0.3):
        """Train Quantum SVM"""
        n_features = X_train.shape[1]
        
        # Create feature map
        self.create_feature_map(n_features, feature_map_type, reps)
        
        # Create quantum kernel
        self.kernel = QuantumKernel(feature_map=self.feature_map, quantum_instance=self.backend)
        
        # Use smaller subset for training due to computational constraints
        if sample_fraction < 1.0:
            n_samples = int(len(X_train) * sample_fraction)
            indices = np.random.choice(len(X_train), n_samples, replace=False)
            X_train_sub = X_train[indices]
            y_train_sub = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
            print(f"Using {n_samples} samples ({sample_fraction*100}%) for QSVM training")
        else:
            X_train_sub = X_train
            y_train_sub = y_train
        
        # Create and train QSVC
        print("Training Quantum SVM... (This may take a while)")
        self.model = QSVC(quantum_kernel=self.kernel)
        self.model.fit(X_train_sub, y_train_sub)
        
        print("Quantum SVM training completed!")
        return self.model
    
    def evaluate(self, X_test, y_test, model_name="Quantum_SVM"):
        """Evaluate the quantum model"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train method first.")
        
        print("Making predictions with Quantum SVM...")
        y_pred = self.model.predict(X_test)
        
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
        
        return metrics, y_pred
    
    def experiment_with_feature_maps(self, X_train, y_train, X_test, y_test, sample_fraction=0.3):
        """Experiment with different feature maps"""
        results = {}
        
        feature_maps = [
            ('zz', ZZFeatureMap),
            ('z', ZFeatureMap),
            ('pauli', PauliFeatureMap)
        ]
        
        for fm_name, fm_class in feature_maps:
            print(f"\n{'='*50}")
            print(f"Experimenting with {fm_name.upper()}FeatureMap")
            print(f"{'='*50}")
            
            try:
                # Train with current feature map
                self.train(X_train, y_train, feature_map_type=fm_name, 
                          sample_fraction=sample_fraction)
                
                # Evaluate
                metrics, _ = self.evaluate(X_test, y_test, f"QSVM_{fm_name.upper()}")
                results[f"QSVM_{fm_name.upper()}"] = metrics
                
            except Exception as e:
                print(f"Error with {fm_name} feature map: {e}")
                continue
        
        return results