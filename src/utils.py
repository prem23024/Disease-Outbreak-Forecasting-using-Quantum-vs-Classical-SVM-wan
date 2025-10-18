import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json
import os

class ResultsLogger:
    def __init__(self, results_dir='../results'):
        self.results_dir = results_dir
        os.makedirs(f'{results_dir}/metrics', exist_ok=True)
        os.makedirs(f'{results_dir}/plots', exist_ok=True)
        os.makedirs(f'{results_dir}/models', exist_ok=True)
    
    def save_metrics(self, model_name, metrics, filename=None):
        """Save metrics to JSON file"""
        if filename is None:
            filename = f'{self.results_dir}/metrics/{model_name}_metrics.json'
        
        with open(filename, 'w') as f:
            json.dump(metrics, f, indent=4)
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name, normalize=True):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                   xticklabels=['No Diabetes', 'Diabetes'],
                   yticklabels=['No Diabetes', 'Diabetes'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        filename = f'{self.results_dir}/plots/{model_name}_confusion_matrix.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_comparison(self, results_dict, metric='accuracy'):
        """Plot comparison of different models"""
        models = list(results_dict.keys())
        metrics_values = [results_dict[model][metric] for model in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, metrics_values, color=['skyblue', 'lightcoral', 'lightgreen'])
        plt.title(f'Model Comparison - {metric.capitalize()}')
        plt.ylabel(metric.capitalize())
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        filename = f'{self.results_dir}/plots/model_comparison_{metric}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

def calculate_metrics(y_true, y_pred):
    """Calculate comprehensive metrics"""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1_score': f1_score(y_true, y_pred, average='binary')
    }