# 📈 Stock Price Prediction — Multi-Model Streamlit App

A production-ready Streamlit web application for stock price forecasting using **LSTM neural networks** with baseline comparisons (Persistence, SMA, EMA, Prophet).

---

## 🚀 Features

- **Multiple Forecasting Models**
  - 🧠 **LSTM** (best deep learning model)
  - 📊 **SMA** (Simple Moving Average)
  - 📈 **EMA** (Exponential Moving Average)
  - 🔮 **Prophet** (Facebook's time series forecasting)
  - ⏸️ **Persistence** (naive baseline)

- **Interactive Visualization**
  - Overlay or separate subplot modes
  - Toggle series on/off with multiselect
  - Actual values prominently displayed (thicker line)
  - Download predictions as CSV

- **Flexible Configuration**
  - Adjustable train/test split ratio
  - Configurable sequence length (N_STEPS)
  - Support for custom CSV uploads
  - Model selection or upload

- **Robust Error Handling**
  - Automatic duplicate date detection & removal
  - LSTM model load with TensorFlow version fallbacks
  - Safe scaler persistence & recovery

---

## 📋 Requirements

- Python 3.8+
- See `requirements.txt` for full dependencies

---

## 🔧 Quick Start (Windows PowerShell)

### 1. Set Up Environment

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

- Place your CSV in `data/` folder (default: `data/MSFT.csv`)
- CSV must have columns: `Date` and `Close`
- Run the notebook first to generate `models/lstm_best.h5` and `models/scaler.pkl`

### 3. Run the App

```powershell
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📁 Project Structure

```
Stock_Price_Prediction/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/
│   └── MSFT.csv         # Stock price data (Date, Close columns)
└── models/
    ├── lstm_best.h5     # Trained LSTM model
    ├── lstm_tuned.h5    # Optional: hyperparameter-tuned model
    └── scaler.pkl       # MinMaxScaler for preprocessing
```

---

## 🎮 How to Use the App

1. **Configure in Sidebar:**
   - Upload a CSV or use default `data/MSFT.csv`
   - Set train ratio (0.5–0.95, default 0.8)
   - Set sequence length (default 10)
   - Enable/disable baseline models (Persistence, SMA, EMA)
   - Adjust SMA window and EMA span
   - Optionally enable Prophet (slower)
   - Select or upload LSTM model

2. **Click "Run Prediction"**
   - Preprocessing (scaling, sequence creation)
   - Baseline computations
   - LSTM inference (if model selected)
   - Metrics calculation (RMSE, MAPE)

3. **View Results:**
   - Results table (head 10 rows)
   - Performance metrics per model
   - Interactive plot (select series with multiselect)
   - Choose plot mode: Overlay or Separate Subplots
   - Download consolidated predictions CSV

---

## 📊 Model Details

### LSTM (Best Performer)
- 2-layer LSTM (64 → 32 units)
- Dropout regularization
- MinMaxScaler (0–1 range)
- No data leakage: scaler fitted on training only
- Test sequences: last N_STEPS of training + test data

### Baselines
- **Persistence:** Previous day's close (naive)
- **SMA:** Rolling average (customizable window)
- **EMA:** Exponential weighted moving average
- **Prophet:** Seasonal time series model (optional)

---

## ⚙️ Configuration

Edit `app.py` sidebar defaults:

```python
train_ratio = st.sidebar.slider('Train ratio', 0.5, 0.95, 0.8, step=0.05)
N_STEPS = st.sidebar.number_input('N_STEPS (sequence length)', min_value=1, max_value=200, value=10)
sma_window = st.sidebar.number_input('SMA window', min_value=2, max_value=365, value=50)
ema_span = st.sidebar.number_input('EMA span', min_value=2, max_value=365, value=50)
```

---

## 🐛 Troubleshooting

### "Could not deserialize 'keras.metrics.mse'" 
- **Solution:** App auto-handles this with fallback loads (compile=False, custom_objects mapping)

### "ValueError: cannot reindex on an axis with duplicate labels"
- **Solution:** App detects & removes duplicate dates automatically (keeps last occurrence)

### "Actual not showing on graph"
- **Solution:** Actual is pinned to always display (thicker black line)

### Prophet slow or failing
- **Solution:** Disable Prophet checkbox; it's optional
- **Install:** `pip install prophet`

### Model not loading
- Ensure `models/lstm_best.h5` exists and TensorFlow is installed
- Try uploading a different `.h5` file via sidebar

---

## 📈 Example Workflow

```
1. Run notebook (Stock_fixed_notebook.ipynb) to train models and generate:
   - models/lstm_best.h5
   - models/scaler.pkl

2. Launch app:
   streamlit run app.py

3. Configure sidebar:
   ✓ Use default MSFT.csv
   ✓ Train ratio: 0.8
   ✓ N_STEPS: 10
   ✓ Enable SMA, EMA, Persistence
   ✓ Select models/lstm_best.h5

4. Click "Run prediction"

5. View and download results
```

---

## 📦 Dependencies

- `streamlit` — web app framework
- `pandas` — data manipulation
- `numpy` — numerical computing
- `scikit-learn` — preprocessing (MinMaxScaler)
- `tensorflow` — LSTM model inference
- `matplotlib` — plotting
- `prophet` — optional, Facebook's forecasting
- `joblib` — scaler serialization

Install all: `pip install -r requirements.txt`

---

## 📝 Notes

- **No Data Leakage:** Scaler is fitted on training data only
- **Reproducible:** Uses random seeds for TensorFlow/NumPy
- **Production Ready:** Error handling for missing files, bad data, version mismatches
- **Extensible:** Add custom models by editing `app.py` baseline sections

---

## 🤝 Contributing

To extend the app:
1. Add new baseline model computation in the main prediction loop
2. Add toggle in sidebar config
3. Append series to `results` DataFrame
4. Metrics & plotting handle new columns automatically

---

## 📄 License

This project is for educational purposes.

---

## 🔗 References

- [Streamlit Documentation](https://docs.streamlit.io)
- [TensorFlow LSTM Guide](https://www.tensorflow.org/guide/keras/rnn)
- [Scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Facebook Prophet](https://facebook.github.io/prophet/)
