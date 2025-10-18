import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        
    def load_diabetes_data(self):
        """Load and preprocess the diabetes dataset"""
        try:
            df = pd.read_csv('../data/diabetes.csv')
        except FileNotFoundError:
            print("Dataset not found. Please run download_data.py first")
            return None, None, None, None
            
        print(f"Dataset shape: {df.shape}")
        print(f"Class distribution:\n{df['Outcome'].value_counts()}")
        
        return self._preprocess_data(df)
    
    def _preprocess_data(self, df):
        """Preprocess the data: handle missing values, scale features"""
        # Replace zeros with NaN for certain columns (except Pregnancies and Outcome)
        columns_to_clean = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        df[columns_to_clean] = df[columns_to_clean].replace(0, np.nan)
        
        # Fill NaN values with median
        for column in columns_to_clean:
            df[column].fillna(df[column].median(), inplace=True)
        
        # Separate features and target
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Training set shape: {X_train_scaled.shape}")
        print(f"Test set shape: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def get_feature_names(self):
        """Return feature names"""
        return ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']