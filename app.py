import os
import io
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

import streamlit as st

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# Helper funcs

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    denom = np.where(y_true == 0, 1e-8, y_true)
    return np.mean(np.abs((y_true - y_pred) / denom))


def create_sequences(arr, n_steps):
    X, y = [], []
    for i in range(len(arr) - n_steps):
        X.append(arr[i:i+n_steps, 0])
        y.append(arr[i+n_steps, 0])
    return np.array(X), np.array(y)


def read_data(path, date_col='Date'):
    df = pd.read_csv(path)
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df.set_index(date_col, inplace=True)
    else:
        # assume first col is date
        df.index = pd.to_datetime(df.iloc[:, 0], errors='coerce')
        df = df.iloc[:, 1:]
    df = df.sort_index()
    return df


# Streamlit UI
st.set_page_config(page_title='Stock Predictor', layout='wide')
st.title('Stock Price Prediction — LSTM & Baselines (Streamlit)')

st.sidebar.header('Configuration')
DATA_DEFAULT = os.path.join('data', 'MSFT.csv')
MODEL_DIR = os.path.join('models')

uploaded_csv = st.sidebar.file_uploader('Upload CSV (optional)', type=['csv'])
use_default_csv = st.sidebar.checkbox('Use default data/MSFT.csv (if available)', value=True)

train_ratio = st.sidebar.slider('Train ratio', 0.5, 0.95, 0.8, step=0.05)
N_STEPS = st.sidebar.number_input('N_STEPS (sequence length)', min_value=1, max_value=200, value=10)

# Baseline options
st.sidebar.markdown('---')
run_persistence = st.sidebar.checkbox('Include Persistence baseline', value=True)
run_sma = st.sidebar.checkbox('Include SMA baseline', value=True)
sma_window = st.sidebar.number_input('SMA window', min_value=2, max_value=365, value=50)
run_ema = st.sidebar.checkbox('Include EMA baseline', value=True)
ema_span = st.sidebar.number_input('EMA span', min_value=2, max_value=365, value=50)
run_prophet = st.sidebar.checkbox('Run Prophet (optional; may be slow)', value=False)

# List available models in models/
available_models = []
if os.path.isdir(MODEL_DIR):
    for f in os.listdir(MODEL_DIR):
        if f.endswith('.h5') or f.endswith('.hdf5'):
            available_models.append(f)

selected_model_name = st.sidebar.selectbox('Select LSTM model from models/ (optional)', ['(none)'] + available_models)
uploaded_model = st.sidebar.file_uploader('Or upload a Keras model (.h5)', type=['h5','hdf5'])

st.sidebar.markdown('---')
run_button = st.sidebar.button('Run prediction')

st.markdown('This app uses the same preprocessing logic as the project notebook: MinMaxScaler fit on the training portion only, and test sequences are created by prepending the last training window to the test set (no leakage).')

# Main
if run_button:
    # determine CSV path
    if uploaded_csv is not None:
        try:
            uploaded_csv.seek(0)
            df = read_data(uploaded_csv)
        except Exception as e:
            st.error(f'Failed to read uploaded CSV: {e}')
            st.stop()
    else:
        if use_default_csv and os.path.exists(DATA_DEFAULT):
            df = read_data(DATA_DEFAULT)
        else:
            st.error('No CSV provided and default CSV not found in data/MSFT.csv. Upload a CSV or enable default if present.')
            st.stop()

    CLOSE_COL = 'Close'
    if CLOSE_COL not in df.columns:
        st.error(f"Expected column '{CLOSE_COL}' in CSV. Available columns: {df.columns.tolist()}")
        st.stop()

    data = df[[CLOSE_COL]].copy()
    # Handle duplicate date indices which can break reindexing operations
    if data.index.duplicated().any():
        st.warning('Duplicate dates found in the dataset index. Keeping the last occurrence for each date to avoid reindex errors.')
        # keep the last occurrence for each duplicate date
        data = data[~data.index.duplicated(keep='last')]
    n_total = len(data)
    train_size = int(n_total * float(train_ratio))
    if train_size <= N_STEPS:
        st.error('Train size is too small for the chosen N_STEPS. Increase train_ratio or decrease N_STEPS.')
        st.stop()

    train_unscaled = data.iloc[:train_size].values
    test_unscaled = data.iloc[train_size:].values

    scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
    if os.path.exists(scaler_path):
        try:
            scaler = joblib.load(scaler_path)
            st.info(f'Loaded scaler from {scaler_path}')
        except Exception as e:
            st.warning(f'Failed to load scaler.pkl: {e} — re-fitting scaler on train data.')
            scaler = MinMaxScaler(feature_range=(0,1))
            scaler.fit(train_unscaled)
            os.makedirs(MODEL_DIR, exist_ok=True)
            joblib.dump(scaler, scaler_path)
    else:
        scaler = MinMaxScaler(feature_range=(0,1))
        scaler.fit(train_unscaled)
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(scaler, scaler_path)
        st.info(f'Fitted scaler on training data and saved to {scaler_path}')

    train_scaled = scaler.transform(train_unscaled)
    test_scaled = scaler.transform(test_unscaled)

    # create test sequences by prepending last training window
    last_train = train_scaled[-N_STEPS:]
    test_for_seq = np.vstack([last_train, test_scaled])
    X_test, y_test = create_sequences(test_for_seq, N_STEPS)
    if X_test.size == 0:
        st.error('Not enough test data to create sequences with the given N_STEPS.')
        st.stop()
    X_test = X_test.reshape((X_test.shape[0], N_STEPS, 1))
    results = pd.DataFrame(index=data.index[train_size:])
    # Assign Actual values safely. If reindexing fails due to unexpected duplicates,
    # fall back to positional assignment.
    try:
        results['Actual'] = data[CLOSE_COL].loc[results.index]
    except ValueError:
        # fallback: assign by positional slice (assumes chronological order)
        results['Actual'] = data[CLOSE_COL].iloc[train_size: train_size + len(results)].values

    # Baselines
    if run_persistence:
        persistence = data[CLOSE_COL].shift(1).reindex(results.index)
        results['Persistence'] = persistence

    if run_sma:
        sma = data[CLOSE_COL].rolling(window=sma_window).mean().shift(1).reindex(results.index)
        results['SMA'] = sma

    if run_ema:
        ema = data[CLOSE_COL].ewm(span=ema_span, adjust=False).mean().shift(1).reindex(results.index)
        results['EMA'] = ema

    # Prophet (optional)
    if run_prophet:
        try:
            from prophet import Prophet
            prophet_available = True
        except Exception:
            prophet_available = False
            st.warning('Prophet not installed. Install with: pip install prophet')

        if prophet_available:
            try:
                freq = pd.infer_freq(data.index) if pd.infer_freq(data.index) is not None else 'D'
                prophet_df = data.reset_index().rename(columns={data.index.name or 'index': 'ds', CLOSE_COL: 'y'})
                prophet_train = prophet_df.iloc[:train_size]
                m = Prophet(daily_seasonality=True)
                m.fit(prophet_train)
                future = m.make_future_dataframe(periods=len(prophet_df) - train_size, freq=freq)
                forecast = m.predict(future)
                fc_test = forecast.set_index('ds').reindex(results.index).ffill().bfill()
                results['Prophet'] = fc_test['yhat'].values
            except Exception as e:
                st.warning(f'Prophet failed during execution: {e}')

    # LSTM predictions (optional)
    lstm_used = False
    if uploaded_model is not None or (selected_model_name and selected_model_name != '(none)'):
        # decide model path
        if uploaded_model is not None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            tmp_model_path = os.path.join(MODEL_DIR, 'uploaded_model_temp.h5')
            with open(tmp_model_path, 'wb') as out:
                out.write(uploaded_model.read())
            model_path = tmp_model_path
        else:
            model_path = os.path.join(MODEL_DIR, selected_model_name)

        try:
            import tensorflow as tf
            from tensorflow.keras.models import load_model
        except Exception as e:
            st.warning(f'Failed to import TensorFlow/Keras: {e} — LSTM predictions will be skipped.')
            model_path = None

        if model_path:
            model = None
            # Try loading normally, then fall back to compile=False, then to custom_objects mapping
            try:
                model = load_model(model_path)
                st.info(f'Loaded LSTM model: {model_path}')
            except Exception as e1:
                st.warning(f'Primary model load failed: {e1}')
                try:
                    model = load_model(model_path, compile=False)
                    st.info('Loaded model with compile=False (optimizer/metrics skipped).')
                except Exception as e2:
                    st.warning(f'load_model(..., compile=False) also failed: {e2}')
                    # Try loading with common metric objects mapped
                    try:
                        import tensorflow as _tf
                        custom_objs = {
                            'mse': _tf.keras.losses.MeanSquaredError(),
                            'mae': _tf.keras.losses.MeanAbsoluteError(),
                            'keras.metrics.mse': _tf.keras.metrics.MeanSquaredError(),
                            'keras.metrics.mae': _tf.keras.metrics.MeanAbsoluteError(),
                        }
                        model = load_model(model_path, custom_objects=custom_objs)
                        st.info('Loaded model with custom_objects mapping for common metrics.')
                    except Exception as e3:
                        st.warning(f'All model load attempts failed: {e3}')

            if model is not None:
                try:
                    y_pred_scaled = model.predict(X_test)
                    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
                    y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
                    pred_dates = data.index[train_size: train_size + len(y_true)]
                    # align with results index (may be shorter if some rolling baselines had NaNs)
                    pred_ser = pd.Series(y_pred, index=pred_dates)
                    results.loc[pred_ser.index, 'LSTM'] = pred_ser
                    lstm_used = True
                except Exception as e_pred:
                    st.warning(f'Model prediction failed after loading: {e_pred}')

    # Drop rows where Actual is NaN (shouldn't happen) and optionally where all model predictions are NaN
    results = results.dropna(subset=['Actual'])

    # Compute metrics for available models and show head
    metrics = {}
    st.subheader('Prediction results (head)')
    st.write(results.head(10))

    for col in results.columns:
        if col == 'Actual':
            continue
        valid = results[['Actual', col]].dropna()
        if len(valid) > 0:
            metrics[col] = {'RMSE': rmse(valid['Actual'].values, valid[col].values),
                            'MAPE': mape(valid['Actual'].values, valid[col].values)}

    if metrics:
        st.subheader('Metrics')
        for mname, vals in metrics.items():
            st.metric(f'{mname} RMSE', f"{vals['RMSE']:.4f}")
            st.metric(f'{mname} MAPE', f"{vals['MAPE']*100:.2f}%")

    # Plot selected series (Actual overlaid with predictions)
    st.subheader('Actual vs Predictions')
    plot_options = list(results.columns)
    # default selection: prefer model prediction columns (everything except 'Actual')
    prediction_cols = [c for c in results.columns if c != 'Actual']
    if prediction_cols:
        default = prediction_cols
    else:
        default = ['Actual']
    selected_for_plot = st.multiselect('Select prediction series to plot (models recommended)', options=plot_options, default=default)

    # Ensure 'Actual' is always plotted (pinned) and include any user-selected prediction series
    # selected_for_plot contains prediction columns recommended by default; Actual will be added
    plot_selection = selected_for_plot if selected_for_plot else []
    # Build final plot columns with Actual first, then the selected prediction series (no duplicates)
    plot_cols = ['Actual'] + [c for c in plot_selection if c != 'Actual']
    plot_df = results.reindex(columns=plot_cols).dropna(how='all')
    if plot_df.empty:
        st.warning('No data available for the selected series after dropping NaNs.')
    else:
            # Plot mode: overlay or separate subplots
            plot_mode = st.radio('Plot mode', ['Overlay', 'Separate subplots'], index=0)

            if plot_mode == 'Overlay':
                fig, ax = plt.subplots(figsize=(12, 6))
                for col in plot_df.columns:
                    if col == 'Actual':
                        ax.plot(plot_df.index, plot_df[col], label=col, linewidth=3.0, color='black', zorder=5)
                    else:
                        ax.plot(plot_df.index, plot_df[col], label=col, linewidth=1.5, alpha=0.85)
                ax.set_title('Actual vs Predictions (Overlay)')
                ax.set_xlabel('Date')
                ax.set_ylabel('Price')
                # Legend to distinguish series
                ax.legend(title='Series')
                ax.grid(True)
                st.pyplot(fig)
            else:
                # Separate subplots stacked vertically
                n = len(plot_df.columns)
                fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(12, 3*n), sharex=True)
                # If only one axis returned, make it iterable
                if n == 1:
                    axes = [axes]
                for ax, col in zip(axes, plot_df.columns):
                    if col == 'Actual':
                        ax.plot(plot_df.index, plot_df[col], label=col, linewidth=3.0, color='black')
                    else:
                        ax.plot(plot_df.index, plot_df[col], label=col, linewidth=1.5)
                    ax.set_ylabel(col)
                    ax.legend(loc='upper left', title='Series')
                    ax.grid(True)
                axes[-1].set_xlabel('Date')
                fig.suptitle('Actual and Predictions (Separate subplots)')
                st.pyplot(fig)

    # Download
    csv = results.to_csv().encode('utf-8')
    st.download_button('Download consolidated predictions CSV', data=csv, file_name='predictions_consolidated.csv', mime='text/csv')

    st.success('Done — computed baselines and any available model predictions.')

else:
    st.info('Configure options in the sidebar and click "Run prediction" to execute.')
