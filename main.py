import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import joblib
import os
warnings.filterwarnings('ignore')

def load_data_from_csv(csv_file_path):
    """
    Load data from CSV file
    """
    # Read CSV file
    df = pd.read_csv(csv_file_path)
    
    # Print column names to verify
    print("Columns in CSV file:")
    print(df.columns.tolist())
    print(f"\nDataset shape: {df.shape}")
    print(f"First few rows:\n{df.head()}")
    
    # Define features
    X = df[['Pitch', 'frequency']]
    
    # Define targets based on your column names
    insertion_loss = df[['SDD21', 'SDD43']]
    return_loss = df[['SDD11', 'SDD22', 'SDD33', 'SDD44']]
    next_loss = df[['SDC11', 'SDC22', 'SDC33', 'SDC44']]
    fext_loss = df[['SDC12', 'SDC34', 'SDD13', 'SDD14']]
    
    return X, insertion_loss, return_loss, next_loss, fext_loss, df

def train_model(X_train, X_test, y_train, y_test, loss_type):
    """
    Train multiple models and return the best one
    """
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models to try
    models = {
        'Random Forest': MultiOutputRegressor(RandomForestRegressor(
            n_estimators=100, 
            random_state=42,
            n_jobs=-1
        )),
        'Gradient Boosting': MultiOutputRegressor(GradientBoostingRegressor(
            n_estimators=100, 
            random_state=42
        )),
        'Neural Network': MultiOutputRegressor(MLPRegressor(
            hidden_layer_sizes=(100, 50, 25), 
            max_iter=1000, 
            random_state=42,
            early_stopping=True
        ))
    }
    
    best_model = None
    best_score = -np.inf
    best_model_name = ""
    best_scaler = None
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name} for {loss_type}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        print(f"  MSE: {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R² Score: {r2:.4f}")
        
        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = name
            best_scaler = scaler
    
    print(f"\n✓ Best model for {loss_type}: {best_model_name} (R²: {best_score:.4f})")
    
    return best_model, best_scaler, results

def predict_loss(model, scaler, pitch, frequency):
    """
    Predict losses for given pitch and frequency
    """
    # Handle single values or arrays
    if isinstance(pitch, (int, float)):
        pitch = [pitch]
        frequency = [frequency]
    
    X_new = np.column_stack((pitch, frequency))
    X_new_scaled = scaler.transform(X_new)
    predictions = model.predict(X_new_scaled)
    return predictions

def main():
    # Specify your CSV file name (since it's in the same folder)
    csv_file_name = 'loss_data.csv'  # Change this to your actual CSV filename
    
    # Get the current directory
    current_directory = os.getcwd()
    csv_file_path = os.path.join(current_directory, csv_file_name)
    
    print("="*60)
    print(f"Looking for CSV file at: {csv_file_path}")
    print("="*60)
    
    # Check if file exists
    if not os.path.exists(csv_file_path):
        print(f"❌ Error: CSV file '{csv_file_name}' not found in current directory!")
        print(f"Current directory: {current_directory}")
        print("\nFiles in current directory:")
        for file in os.listdir(current_directory):
            print(f"  - {file}")
        return
    
    try:
        # Load data from CSV
        print("Loading data from CSV file...")
        X, insertion_loss, return_loss, next_loss, fext_loss, df = load_data_from_csv(csv_file_path)
        
        # Split data (80% train, 20% test)
        print("\n" + "="*60)
        print("Splitting data into train and test sets...")
        print("="*60)
        
        X_train, X_test, y_ins_train, y_ins_test = train_test_split(
            X, insertion_loss, test_size=0.2, random_state=42
        )
        _, _, y_ret_train, y_ret_test = train_test_split(
            X, return_loss, test_size=0.2, random_state=42
        )
        _, _, y_next_train, y_next_test = train_test_split(
            X, next_loss, test_size=0.2, random_state=42
        )
        _, _, y_fext_train, y_fext_test = train_test_split(
            X, fext_loss, test_size=0.2, random_state=42
        )
        
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        
        # Train models for each loss type
        models = {}
        
        print("\n" + "="*60)
        print("Training Insertion Loss Model")
        print("="*60)
        ins_model, ins_scaler, ins_results = train_model(
            X_train, X_test, y_ins_train, y_ins_test, "Insertion Loss"
        )
        models['insertion_loss'] = {'model': ins_model, 'scaler': ins_scaler}
        
        print("\n" + "="*60)
        print("Training Return Loss Model")
        print("="*60)
        ret_model, ret_scaler, ret_results = train_model(
            X_train, X_test, y_ret_train, y_ret_test, "Return Loss"
        )
        models['return_loss'] = {'model': ret_model, 'scaler': ret_scaler}
        
        print("\n" + "="*60)
        print("Training NEXT Loss Model")
        print("="*60)
        next_model, next_scaler, next_results = train_model(
            X_train, X_test, y_next_train, y_next_test, "NEXT Loss"
        )
        models['next_loss'] = {'model': next_model, 'scaler': next_scaler}
        
        print("\n" + "="*60)
        print("Training FEXT Loss Model")
        print("="*60)
        fext_model, fext_scaler, fext_results = train_model(
            X_train, X_test, y_fext_train, y_fext_test, "FEXT Loss"
        )
        models['fext_loss'] = {'model': fext_model, 'scaler': fext_scaler}
        
        # Example predictions
        print("\n" + "="*60)
        print("Example Predictions for New Data")
        print("="*60)
        
        # Test values
        test_data = [
            {'pitch': 3.3, 'frequency': 0.005},
            {'pitch': 3.3, 'frequency': 0.010},
            {'pitch': 3.3, 'frequency': 0.015},
            {'pitch': 3.5, 'frequency': 0.008},
        ]
        
        for test in test_data:
            pitch = test['pitch']
            freq = test['frequency']
            print(f"\n📊 Predicting for Pitch={pitch}, Frequency={freq}:")
            
            # Predict all loss types
            ins_pred = predict_loss(ins_model, ins_scaler, pitch, freq)
            ret_pred = predict_loss(ret_model, ret_scaler, pitch, freq)
            next_pred = predict_loss(next_model, next_scaler, pitch, freq)
            fext_pred = predict_loss(fext_model, fext_scaler, pitch, freq)
            
            print(f"  📈 Insertion Loss (SDD21, SDD43): {ins_pred[0]}")
            print(f"  📉 Return Loss (SDD11, SDD22, SDD33, SDD44): {ret_pred[0]}")
            print(f"  🔄 NEXT Loss (SDC11, SDC22, SDC33, SDC44): {next_pred[0]}")
            print(f"  ⚡ FEXT Loss (SDC12, SDC34, SDD13, SDD14): {fext_pred[0]}")
        
        # Save all models
        print("\n" + "="*60)
        print("Saving models...")
        print("="*60)
        
        for loss_type, model_data in models.items():
            joblib.dump(model_data['model'], f'{loss_type}_model.pkl')
            joblib.dump(model_data['scaler'], f'{loss_type}_scaler.pkl')
            print(f"✓ Saved {loss_type}_model.pkl and {loss_type}_scaler.pkl")
        
        print("\n✅ All models saved successfully!")
        
        # Summary of model performance
        print("\n" + "="*60)
        print("Model Performance Summary")
        print("="*60)
        
        summary_data = []
        for loss_type, results in [('Insertion Loss', ins_results), 
                                   ('Return Loss', ret_results),
                                   ('NEXT Loss', next_results),
                                   ('FEXT Loss', fext_results)]:
            for model_name, metrics in results.items():
                summary_data.append({
                    'Loss Type': loss_type,
                    'Model': model_name,
                    'R² Score': f"{metrics['r2']:.4f}",
                    'RMSE': f"{metrics['rmse']:.4f}",
                    'MAE': f"{metrics['mae']:.4f}"
                })
        
        summary_df = pd.DataFrame(summary_data)
        print("\n", summary_df.to_string(index=False))
        
        # Find best overall model for each loss type
        print("\n" + "="*60)
        print("Best Model for Each Loss Type")
        print("="*60)
        best_models = summary_df.loc[summary_df.groupby('Loss Type')['R² Score'].idxmax()]
        print(best_models[['Loss Type', 'Model', 'R² Score']].to_string(index=False))
        
    except FileNotFoundError:
        print(f"❌ Error: CSV file not found at '{csv_file_path}'")
        print("Please update the 'csv_file_name' variable with the correct path to your CSV file.")
    except KeyError as e:
        print(f"❌ Error: Column '{e}' not found in CSV file.")
        print("Please check that your CSV file has the correct column names.")
    except Exception as e:
        print(f"❌ An error occurred: {e}")

if __name__ == "__main__":
    main()