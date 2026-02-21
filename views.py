import shutil
from django.shortcuts import render, redirect
from sklearn.model_selection import train_test_split



from .models import userRegisteredTable, validate_password
from django.core.exceptions import ValidationError
from django.contrib import messages
from django.contrib.auth.hashers import make_password, check_password


def userRegisterCheck(request):
    if request.method == "POST":
        name = request.POST.get("name")
        email = request.POST.get("email")
        username = request.POST.get("loginId")
        mobile = request.POST.get("mobile")
        password = request.POST.get("password")
        

        # Validate raw password using the validator defined in models
        try:
            validate_password(password)
        except ValidationError as ve:
            messages.error(request, ve.messages[0])
            return render(request, "userRegisterForm.html")

        # Create an instance but skip model-level password validation (we validated raw password above)
        user = userRegisteredTable(
            name=name,
            email=email,
            loginid=username,
            mobile=mobile,
            password='temporary',
        )

        try:
            # Run model validation excluding password field (we'll store the hashed version)
            user.full_clean(exclude=['password'])

            # Hash password and save
            user.password = make_password(password)
            user.save()
            messages.success(request, 'Registration successful — please wait for admin approval')
            return render(request, "userRegisterForm.html")

        except ValidationError as ve:
            error_messages = []
            for field, errors in ve.message_dict.items():
                for error in errors:
                    error_messages.append(f"{field.capitalize()}: {error}")
            return render(request, "userRegisterForm.html", {"messages": error_messages})

        except Exception as e:
            return render(request, "userRegisterForm.html", {"messages": [str(e)]})

    return render(request, "userRegisterForm.html")


def userLoginCheck(request):
    if request.method == 'POST':
        username = request.POST.get('userUsername', '').strip()
        password = request.POST.get('userPassword', '').strip()

        if not username or not password:
            messages.error(request, 'Please enter username and password')
            return render(request, 'userLoginForm.html')

        # Find user by login id first, then verify password
        user = userRegisteredTable.objects.filter(loginid=username).first()
        if user and check_password(password, user.password):
            if str(user.status).lower() == 'active':
                request.session['id'] = user.id
                request.session['name'] = user.name
                request.session['email'] = user.email
                return redirect('userHome')
            else:
                messages.error(request, 'Status not activated please wait for admin approval')
                return render(request, 'userLoginForm.html')

        messages.error(request, 'Invalid details please enter details carefully or Please Register')
        return render(request, 'userLoginForm.html')

    return render(request, 'userLoginForm.html')


def userHome(request):
    if not request.session.get('id'):
        return render(request,'userLoginForm.html')
    return render(request,'users/userHome.html')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.neural_network import MLPRegressor
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def training(request):
    

    
   
    # df = pd.read_csv('media\Synthetic_Groundwater_Dataset_Limited.csv')

    # # 2. Exploratory Data Analysis (EDA)
    # # Create a directory for plots
    # os.makedirs('plots', exist_ok=True)

    # # Scatter Plot: Latitude vs. Longitude with WATER_DEPTH as color
    # plt.figure(figsize=(10, 6))
    # scatter = plt.scatter(df['LONGITUDE'], df['LATITUDE'], c=df['WATER_DEPTH'], cmap='viridis', alpha=0.6)
    # plt.colorbar(scatter, label='Water Depth (m)')
    # plt.xlabel('Longitude')
    # plt.ylabel('Latitude')
    # plt.title('Groundwater Depth by Location')
    # plt.savefig('plots/scatter_lat_lon.png')
    # plt.close()

    # # Histograms: Distribution of numerical features
    # plt.figure(figsize=(15, 5))
    # for i, col in enumerate(['LATITUDE', 'LONGITUDE', 'WATER_DEPTH'], 1):
    #     plt.subplot(1, 3, i)
    #     sns.histplot(df[col], kde=True)
    #     plt.title(f'Distribution of {col}')
    #     plt.xlabel(col)
    #     plt.ylabel('Count')
    # plt.tight_layout()
    # plt.savefig('plots/histograms.png')
    # plt.close()

    # # Box Plot: WATER_DEPTH
    # plt.figure(figsize=(8, 6))
    # sns.boxplot(y=df['WATER_DEPTH'])
    # plt.title('Box Plot of Water Depth')
    # plt.ylabel('Water Depth (m)')
    # plt.savefig('plots/boxplot_water_depth.png')
    # plt.close()

    # # Correlation Heatmap
    # plt.figure(figsize=(8, 6))
    # sns.heatmap(df[['LATITUDE', 'LONGITUDE', 'WATER_DEPTH']].corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    # plt.title('Correlation Heatmap')
    # plt.savefig('plots/correlation_heatmap.png')
    # plt.close()

    # # Pair Plot
    # sns.pairplot(df[['LATITUDE', 'LONGITUDE', 'WATER_DEPTH']])
    # plt.savefig('plots/pairplot.png')
    # plt.close()

    # # 3. Preprocess dataset
    # features = ['LATITUDE', 'LONGITUDE']
    # target = 'WATER_DEPTH'
    # X = df[features]
    # y = df[target]

    # # Normalize features
    # scaler = StandardScaler()
    # X_scaled = scaler.fit_transform(X)
    # joblib.dump(scaler, 'media/scaler.pkl')

    # # Split data: 70% train, 15% validation, 15% test
    # X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
    # X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # # Prepare data for LSTM and CNN (reshape to 3D: [samples, timesteps, features])
    # X_train_lstm = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    # X_val_lstm = X_val.reshape((X_val.shape[0], 1, X_val.shape[1]))
    # X_test_lstm = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    # # 4. Define function to calculate metrics
    # def calculate_metrics(y_true, y_pred):
    #     mse = mean_squared_error(y_true, y_pred)
    #     rmse = np.sqrt(mse)
    #     mae = mean_absolute_error(y_true, y_pred)
    #     r2 = r2_score(y_true, y_pred)
    #     return mse, rmse, mae, r2

    # # 5. Initialize metrics storage
    # metrics = []

    # # 6. Train and save models, generate analysis plots
    # # Linear Regression
    # lr_model = LinearRegression()
    # lr_model.fit(X_train, y_train)
    # y_val_pred_lr = lr_model.predict(X_val)
    # y_test_pred_lr = lr_model.predict(X_test)
    # lr_metrics_val = calculate_metrics(y_val, y_val_pred_lr)
    # lr_metrics_test = calculate_metrics(y_test, y_test_pred_lr)
    # metrics.append(['Linear Regression', 'Validation'] + list(lr_metrics_val))
    # metrics.append(['Linear Regression', 'Test'] + list(lr_metrics_test))
    # joblib.dump(lr_model, 'media/lr_model.pkl')

    # # Actual vs. Predicted Plot: Linear Regression
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val, y_val_pred_lr, alpha=0.6, label='Validation')
    # plt.scatter(y_test, y_test_pred_lr, alpha=0.6, label='Test')
    # plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    # plt.xlabel('Actual Water Depth (m)')
    # plt.ylabel('Predicted Water Depth (m)')
    # plt.title('Linear Regression: Actual vs. Predicted')
    # plt.legend()
    # plt.savefig('plots/lr_actual_vs_predicted.png')
    # plt.close()

    # # Residual Plot: Linear Regression
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val_pred_lr, y_val - y_val_pred_lr, alpha=0.6, label='Validation')
    # plt.scatter(y_test_pred_lr, y_test - y_test_pred_lr, alpha=0.6, label='Test')
    # plt.axhline(0, color='r', linestyle='--')
    # plt.xlabel('Predicted Water Depth (m)')
    # plt.ylabel('Residuals (m)')
    # plt.title('Linear Regression: Residual Plot')
    # plt.legend()
    # plt.savefig('plots/lr_residuals.png')
    # plt.close()

    # # Random Forest
    # rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    # rf_model.fit(X_train, y_train)
    # y_val_pred_rf = rf_model.predict(X_val)
    # y_test_pred_rf = rf_model.predict(X_test)
    # rf_metrics_val = calculate_metrics(y_val, y_val_pred_rf)
    # rf_metrics_test = calculate_metrics(y_test, y_test_pred_rf)
    # metrics.append(['Random Forest', 'Validation'] + list(rf_metrics_val))
    # metrics.append(['Random Forest', 'Test'] + list(rf_metrics_test))
    # joblib.dump(rf_model, 'media/rf_model.pkl')

    # # Actual vs. Predicted Plot: Random Forest
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val, y_val_pred_rf, alpha=0.6, label='Validation')
    # plt.scatter(y_test, y_test_pred_rf, alpha=0.6, label='Test')
    # plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    # plt.xlabel('Actual Water Depth (m)')
    # plt.ylabel('Predicted Water Depth (m)')
    # plt.title('Random Forest: Actual vs. Predicted')
    # plt.legend()
    # plt.savefig('plots/rf_actual_vs_predicted.png')
    # plt.close()

    # # Residual Plot: Random Forest
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val_pred_rf, y_val - y_val_pred_rf, alpha=0.6, label='Validation')
    # plt.scatter(y_test_pred_rf, y_test - y_test_pred_rf, alpha=0.6, label='Test')
    # plt.axhline(0, color='r', linestyle='--')
    # plt.xlabel('Predicted Water Depth (m)')
    # plt.ylabel('Residuals (m)')
    # plt.title('Random Forest: Residual Plot')
    # plt.legend()
    # plt.savefig('plots/rf_residuals.png')
    # plt.close()

    # # MLP (ANN)
    # mlp_model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    # mlp_model.fit(X_train, y_train)
    # y_val_pred_mlp = mlp_model.predict(X_val)
    # y_test_pred_mlp = mlp_model.predict(X_test)
    # mlp_metrics_val = calculate_metrics(y_val, y_val_pred_mlp)
    # mlp_metrics_test = calculate_metrics(y_test, y_test_pred_mlp)
    # metrics.append(['MLP (ANN)', 'Validation'] + list(mlp_metrics_val))
    # metrics.append(['MLP (ANN)', 'Test'] + list(mlp_metrics_test))
    # joblib.dump(mlp_model, 'media/mlp_model.pkl')

    # # Actual vs. Predicted Plot: MLP
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val, y_val_pred_mlp, alpha=0.6, label='Validation')
    # plt.scatter(y_test, y_test_pred_mlp, alpha=0.6, label='Test')
    # plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    # plt.xlabel('Actual Water Depth (m)')
    # plt.ylabel('Predicted Water Depth (m)')
    # plt.title('MLP (ANN): Actual vs. Predicted')
    # plt.legend()
    # plt.savefig('plots/mlp_actual_vs_predicted.png')
    # plt.close()

    # # Residual Plot: MLP
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val_pred_mlp, y_val - y_val_pred_mlp, alpha=0.6, label='Validation')
    # plt.scatter(y_test_pred_mlp, y_test - y_test_pred_mlp, alpha=0.6, label='Test')
    # plt.axhline(0, color='r', linestyle='--')
    # plt.xlabel('Predicted Water Depth (m)')
    # plt.ylabel('Residuals (m)')
    # plt.title('MLP (ANN): Residual Plot')
    # plt.legend()
    # plt.savefig('plots/mlp_residuals.png')
    # plt.close()

    # # LSTM
    # lstm_model = Sequential([
    #     LSTM(50, activation='relu', input_shape=(1, X_train.shape[1]), return_sequences=False),
    #     Dense(1)
    # ])
    # lstm_model.compile(optimizer='adam', loss='mse')
    # lstm_model.fit(X_train_lstm, y_train, epochs=50, batch_size=32, verbose=0, validation_data=(X_val_lstm, y_val))
    # y_val_pred_lstm = lstm_model.predict(X_val_lstm, verbose=0).flatten()
    # y_test_pred_lstm = lstm_model.predict(X_test_lstm, verbose=0).flatten()
    # lstm_metrics_val = calculate_metrics(y_val, y_val_pred_lstm)
    # lstm_metrics_test = calculate_metrics(y_test, y_test_pred_lstm)
    # metrics.append(['LSTM', 'Validation'] + list(lstm_metrics_val))
    # metrics.append(['LSTM', 'Test'] + list(lstm_metrics_test))
    # lstm_model.save('media/lstm_model.keras')

    # # Actual vs. Predicted Plot: LSTM
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val, y_val_pred_lstm, alpha=0.6, label='Validation')
    # plt.scatter(y_test, y_test_pred_lstm, alpha=0.6, label='Test')
    # plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    # plt.xlabel('Actual Water Depth (m)')
    # plt.ylabel('Predicted Water Depth (m)')
    # plt.title('LSTM: Actual vs. Predicted')
    # plt.legend()
    # plt.savefig('plots/lstm_actual_vs_predicted.png')
    # plt.close()

    # # Residual Plot: LSTM
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val_pred_lstm, y_val - y_val_pred_lstm, alpha=0.6, label='Validation')
    # plt.scatter(y_test_pred_lstm, y_test - y_test_pred_lstm, alpha=0.6, label='Test')
    # plt.axhline(0, color='r', linestyle='--')
    # plt.xlabel('Predicted Water Depth (m)')
    # plt.ylabel('Residuals (m)')
    # plt.title('LSTM: Residual Plot')
    # plt.legend()
    # plt.savefig('plots/lstm_residuals.png')
    # plt.close()

    # # CNN
    # cnn_model = Sequential([
    #     Conv1D(filters=32, kernel_size=1, activation='relu', input_shape=(1, X_train.shape[1])),
    #     MaxPooling1D(pool_size=1),
    #     Flatten(),
    #     Dense(50, activation='relu'),
    #     Dense(1)
    # ])
    # cnn_model.compile(optimizer='adam', loss='mse')
    # cnn_model.fit(X_train_lstm, y_train, epochs=50, batch_size=32, verbose=0, validation_data=(X_val_lstm, y_val))
    # y_val_pred_cnn = cnn_model.predict(X_val_lstm, verbose=0).flatten()
    # y_test_pred_cnn = cnn_model.predict(X_test_lstm, verbose=0).flatten()
    # cnn_metrics_val = calculate_metrics(y_val, y_val_pred_cnn)
    # cnn_metrics_test = calculate_metrics(y_test, y_test_pred_cnn)
    # metrics.append(['CNN', 'Validation'] + list(cnn_metrics_val))
    # metrics.append(['CNN', 'Test'] + list(cnn_metrics_test))
    # cnn_model.save('media/cnn_model.keras')

    # # Actual vs. Predicted Plot: CNN
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val, y_val_pred_cnn, alpha=0.6, label='Validation')
    # plt.scatter(y_test, y_test_pred_cnn, alpha=0.6, label='Test')
    # plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    # plt.xlabel('Actual Water Depth (m)')
    # plt.ylabel('Predicted Water Depth (m)')
    # plt.title('CNN: Actual vs. Predicted')
    # plt.legend()
    # plt.savefig('plots/cnn_actual_vs_predicted.png')
    # plt.close()

    # # Residual Plot: CNN
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val_pred_cnn, y_val - y_val_pred_cnn, alpha=0.6, label='Validation')
    # plt.scatter(y_test_pred_cnn, y_test - y_test_pred_cnn, alpha=0.6, label='Test')
    # plt.axhline(0, color='r', linestyle='--')
    # plt.xlabel('Predicted Water Depth (m)')
    # plt.ylabel('Residuals (m)')
    # plt.title('CNN: Residual Plot')
    # plt.legend()
    # plt.savefig('plots/cnn_residuals.png')
    # plt.close()

    # # Ensemble (Stacking)
    # estimators = [
    #     ('lr', LinearRegression()),
    #     ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
    #     ('mlp', MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42))
    # ]
    # stacking_model = StackingRegressor(estimators=estimators, final_estimator=LinearRegression())
    # stacking_model.fit(X_train, y_train)
    # y_val_pred_stack = stacking_model.predict(X_val)
    # y_test_pred_stack = stacking_model.predict(X_test)
    # stack_metrics_val = calculate_metrics(y_val, y_val_pred_stack)
    # stack_metrics_test = calculate_metrics(y_test, y_test_pred_stack)
    # metrics.append(['Ensemble (Stacking)', 'Validation'] + list(stack_metrics_val))
    # metrics.append(['Ensemble (Stacking)', 'Test'] + list(stack_metrics_test))
    # joblib.dump(stacking_model, 'media/stacking_model.pkl')

    # # Actual vs. Predicted Plot: Ensemble
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val, y_val_pred_stack, alpha=0.6, label='Validation')
    # plt.scatter(y_test, y_test_pred_stack, alpha=0.6, label='Test')
    # plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    # plt.xlabel('Actual Water Depth (m)')
    # plt.ylabel('Predicted Water Depth (m)')
    # plt.title('Ensemble (Stacking): Actual vs. Predicted')
    # plt.legend()
    # plt.savefig('plots/ensemble_actual_vs_predicted.png')
    # plt.close()

    # # Residual Plot: Ensemble
    # plt.figure(figsize=(10, 6))
    # plt.scatter(y_val_pred_stack, y_val - y_val_pred_stack, alpha=0.6, label='Validation')
    # plt.scatter(y_test_pred_stack, y_test - y_test_pred_stack, alpha=0.6, label='Test')
    # plt.axhline(0, color='r', linestyle='--')
    # plt.xlabel('Predicted Water Depth (m)')
    # plt.ylabel('Residuals (m)')
    # plt.title('Ensemble (Stacking): Residual Plot')
    # plt.legend()
    # plt.savefig('plots/ensemble_residuals.png')
    # plt.close()

    # # Bar Plot: Model Comparison (MSE and R²)
    # metrics_df = pd.DataFrame(metrics, columns=['Model', 'Dataset', 'MSE', 'RMSE', 'MAE', 'R2'])
    # plt.figure(figsize=(12, 6))
    # plt.subplot(1, 2, 1)
    # sns.barplot(x='Model', y='MSE', hue='Dataset', data=metrics_df)
    # plt.title('Model Comparison: MSE')
    # plt.xticks(rotation=45)
    # plt.subplot(1, 2, 2)
    # sns.barplot(x='Model', y='R2', hue='Dataset', data=metrics_df)
    # plt.title('Model Comparison: R²')
    # plt.xticks(rotation=45)
    # plt.tight_layout()
    # plt.savefig('plots/model_comparison.png')
    # plt.close()

    # # 7. Save metrics to CSV
    # metrics_df.to_csv('model_metrics.csv', index=False)
    # print("Metrics saved to 'media/model_metrics.csv':")
    # print(metrics_df)

    # # 8. Print sample dataset
    # print("\nSample of generated dataset:")
    # print(df.head())
    results1=pd.read_csv(r'media/model_metrics.csv')
    dff=results1.to_html()
    # Pass DataFrame to template (convert to dict for easier rendering)
    return render(request, 'users/training.html', {
         
        'results_df':dff  # Convert DataFrame to list of dictionaries
    })
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from django.shortcuts import render
from django.views.decorators.csrf import csrf_protect

# Load models and scaler once (so they are reused across requests)
try:
    scaler = joblib.load('media/scaler.pkl')
    lr_model = joblib.load('media/lr_model.pkl')
    rf_model = joblib.load('media/rf_model.pkl')
    mlp_model = joblib.load('media/mlp_model.pkl')
    lstm_model = tf.keras.models.load_model('media/lstm_model.keras')
    cnn_model = tf.keras.models.load_model('media/cnn_model.keras')
    stacking_model = joblib.load('media/stacking_model.pkl')
    print("All models and scaler loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    scaler = lr_model = rf_model = mlp_model = lstm_model = cnn_model = stacking_model = None

@csrf_protect
def prediction(request):
    result = {}
    error = None

    if request.method == 'POST':
        try:
            if not all([scaler, lr_model, rf_model, mlp_model, lstm_model, cnn_model, stacking_model]):
                raise FileNotFoundError("One or more model files are missing or failed to load.")

            # Get user inputs
            latitude = float(request.POST.get('latitude'))
            longitude = float(request.POST.get('longitude'))

            
            # Preprocess input
            user_input = np.array([[latitude, longitude]])
            scaled_input = scaler.transform(user_input)
            lstm_cnn_input = scaled_input.reshape((scaled_input.shape[0], 1, scaled_input.shape[1]))

            # Make predictions
            predictions = {
                'Linear Regression': lr_model.predict(scaled_input)[0],
                'Random Forest': rf_model.predict(scaled_input)[0],
                'MLP (ANN)': mlp_model.predict(scaled_input)[0],
                'LSTM': lstm_model.predict(lstm_cnn_input, verbose=0)[0][0],
                'CNN': cnn_model.predict(lstm_cnn_input, verbose=0)[0][0],
                'Ensemble (Stacking)': stacking_model.predict(scaled_input)[0],
            }

            # Round predictions for readability
            result = {model: round(pred, 2) for model, pred in predictions.items()}

        except ValueError as e:
            error = f"Invalid input: {e}"
        except FileNotFoundError as e:
            error = str(e)
        except Exception as e:
            error = f"An error occurred: {e}"

    return render(request, 'users/prediction.html', {
        'result': result,
        'error': error,
    })
