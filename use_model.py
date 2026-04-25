import joblib
import numpy as np
import pandas as pd

def load_all_models():
    """Load all trained models"""
    models = {}
    
    # Load insertion loss model
    models['insertion'] = {
        'model': joblib.load('insertion_loss_model.pkl'),
        'scaler': joblib.load('insertion_loss_scaler.pkl')
    }
    
    # Load return loss model
    models['return'] = {
        'model': joblib.load('return_loss_model.pkl'),
        'scaler': joblib.load('return_loss_scaler.pkl')
    }
    
    # Load NEXT loss model
    models['next'] = {
        'model': joblib.load('next_loss_model.pkl'),
        'scaler': joblib.load('next_loss_scaler.pkl')
    }
    
    # Load FEXT loss model
    models['fext'] = {
        'model': joblib.load('fext_loss_model.pkl'),
        'scaler': joblib.load('fext_loss_scaler.pkl')
    }
    
    print("✅ All models loaded successfully!")
    return models

def predict_losses(models, pitch, frequency):
    """
    Predict all losses for given pitch and frequency
    
    Parameters:
    - models: loaded models dictionary
    - pitch: pitch value (e.g., 3.3)
    - frequency: frequency value (e.g., 0.005)
    
    Returns:
    - Dictionary with all predictions
    """
    X_new = np.array([[pitch, frequency]])
    
    results = {}
    
    # Predict Insertion Loss (SDD21, SDD43)
    X_scaled = models['insertion']['scaler'].transform(X_new)
    ins_pred = models['insertion']['model'].predict(X_scaled)[0]
    results['Insertion Loss'] = {
        'SDD21': ins_pred[0],
        'SDD43': ins_pred[1]
    }
    
    # Predict Return Loss (SDD11, SDD22, SDD33, SDD44)
    X_scaled = models['return']['scaler'].transform(X_new)
    ret_pred = models['return']['model'].predict(X_scaled)[0]
    results['Return Loss'] = {
        'SDD11': ret_pred[0],
        'SDD22': ret_pred[1],
        'SDD33': ret_pred[2],
        'SDD44': ret_pred[3]
    }
    
    # Predict NEXT Loss (SDC11, SDC22, SDC33, SDC44)
    X_scaled = models['next']['scaler'].transform(X_new)
    next_pred = models['next']['model'].predict(X_scaled)[0]
    results['NEXT Loss'] = {
        'SDC11': next_pred[0],
        'SDC22': next_pred[1],
        'SDC33': next_pred[2],
        'SDC44': next_pred[3]
    }
    
    # Predict FEXT Loss (SDC12, SDC34, SDD13, SDD14)
    X_scaled = models['fext']['scaler'].transform(X_new)
    fext_pred = models['fext']['model'].predict(X_scaled)[0]
    results['FEXT Loss'] = {
        'SDC12': fext_pred[0],
        'SDC34': fext_pred[1],
        'SDD13': fext_pred[2],
        'SDD14': fext_pred[3]
    }
    
    return results

def predict_batch(models, csv_file):
    """
    Make predictions for multiple pitch/frequency combinations from a CSV file
    
    Parameters:
    - models: loaded models
    - csv_file: CSV file with 'pitch' and 'frequency' columns
    
    Returns:
    - DataFrame with predictions
    """
    df = pd.read_csv(csv_file)
    predictions = []
    
    for _, row in df.iterrows():
        pitch = row['pitch']
        frequency = row['frequency']
        results = predict_losses(models, pitch, frequency)
        
        # Flatten results
        pred_row = {
            'pitch': pitch,
            'frequency': frequency,
            'pred_SDD21': results['Insertion Loss']['SDD21'],
            'pred_SDD43': results['Insertion Loss']['SDD43'],
            'pred_SDD11': results['Return Loss']['SDD11'],
            'pred_SDD22': results['Return Loss']['SDD22'],
            'pred_SDD33': results['Return Loss']['SDD33'],
            'pred_SDD44': results['Return Loss']['SDD44'],
            'pred_SDC11': results['NEXT Loss']['SDC11'],
            'pred_SDC22': results['NEXT Loss']['SDC22'],
            'pred_SDC33': results['NEXT Loss']['SDC33'],
            'pred_SDC44': results['NEXT Loss']['SDC44'],
            'pred_SDC12': results['FEXT Loss']['SDC12'],
            'pred_SDC34': results['FEXT Loss']['SDC34'],
            'pred_SDD13': results['FEXT Loss']['SDD13'],
            'pred_SDD14': results['FEXT Loss']['SDD14']
        }
        predictions.append(pred_row)
    
    return pd.DataFrame(predictions)

def main():
    print("="*60)
    print("LOSS PREDICTION TOOL")
    print("="*60)
    
    # Load models
    models = load_all_models()
    
    # Interactive prediction
    while True:
        print("\n" + "="*60)
        print("OPTIONS:")
        print("1. Make a single prediction")
        print("2. Batch predictions from CSV")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1/2/3): ")
        
        if choice == '1':
            # Single prediction
            try:
                pitch = float(input("Enter Pitch (e.g., 3.3): "))
                frequency = float(input("Enter Frequency (e.g., 0.005): "))
                
                results = predict_losses(models, pitch, frequency)
                
                print("\n" + "="*60)
                print(f"PREDICTIONS for Pitch={pitch}, Frequency={frequency}")
                print("="*60)
                
                print("\n📈 Insertion Loss:")
                print(f"   SDD21: {results['Insertion Loss']['SDD21']:.4f}")
                print(f"   SDD43: {results['Insertion Loss']['SDD43']:.4f}")
                
                print("\n📉 Return Loss:")
                for key, value in results['Return Loss'].items():
                    print(f"   {key}: {value:.4f}")
                
                print("\n🔄 NEXT Loss:")
                for key, value in results['NEXT Loss'].items():
                    print(f"   {key}: {value:.4f}")
                
                print("\n⚡ FEXT Loss:")
                for key, value in results['FEXT Loss'].items():
                    print(f"   {key}: {value:.4f}")
                
            except ValueError:
                print("❌ Please enter valid numbers!")
        
        elif choice == '2':
            # Batch predictions
            csv_file = input("Enter CSV filename (with pitch and frequency columns): ")
            try:
                predictions_df = predict_batch(models, csv_file)
                output_file = csv_file.replace('.csv', '_predictions.csv')
                predictions_df.to_csv(output_file, index=False)
                print(f"\n✅ Predictions saved to {output_file}")
                print("\nFirst few predictions:")
                print(predictions_df.head())
            except FileNotFoundError:
                print(f"❌ File {csv_file} not found!")
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == '3':
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice!")

if __name__ == "__main__":
    main()