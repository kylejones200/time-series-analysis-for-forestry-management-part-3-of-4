"""
forestry_time_series_analysis.py

Complete implementation for Part 3 of the forestry time series series:
Time Series Analysis for Forestry Management (Part 3 of 4) — Advanced Techniques.

Covers:
  - ARIMA biomass forecasting
  - Random Forest fire risk classification
  - Isolation Forest anomaly detection
  - Preprocessing utilities (alignment, imputation, scaling, splitting)

Usage
-----
    pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
    python forestry_time_series_analysis.py

Output
------
    forestry_outputs/arima_biomass_forecast.png
    forestry_outputs/fire_risk_feature_importance.png
    forestry_outputs/anomaly_detection_temperature.png
"""

import logging

def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / 'config.yaml'
    if not config_path.exists():
        return {}
    with open(config_path) as _f:
        import yaml as _yaml
        return _yaml.safe_load(_f) or {}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
def align_temporal_data(df_dict, target_freq='D'):
    """
    Align multiple time series to common frequency
    
    Parameters:
    df_dict: Dict of {name: DataFrame} with datetime index
    target_freq: 'D' (daily), 'W' (weekly), 'M' (monthly)
    
    Returns:
    DataFrame with aligned series
    """
    aligned = {}
    for name, df in df_dict.items():
        # Resample to target frequency
        if target_freq == 'D':
            aligned[name] = df.resample('D').mean()
        elif target_freq == 'W':
            aligned[name] = df.resample('W').mean()
        elif target_freq == 'M':
            aligned[name] = df.resample('MS').mean()
    
    # Merge on datetime index
    result = pd.concat(aligned.values(), axis=1, keys=aligned.keys())
    return result


def handle_missing_values(series, method='interpolate', max_gap=7):
    """
    Handle missing values in time series
    
    Parameters:
    series: pandas Series with datetime index
    method: 'forward', 'interpolate', 'seasonal', 'drop'
    max_gap: Maximum consecutive missing values to fill
    
    Returns:
    Series with missing values handled
    """
    if method == 'forward':
        return series.fillna(method='ffill', limit=max_gap)
    elif method == 'interpolate':
        return series.interpolate(method='linear', limit=max_gap)
    elif method == 'seasonal':
        # Use same period from previous year
        return series.fillna(series.shift(365))
    elif method == 'drop':
        return series.dropna()


def detect_outliers(series, method='iqr', threshold=3):
    """
    Detect outliers in time series
    
    Parameters:
    series: pandas Series
    method: 'iqr' (interquartile range) or 'zscore'
    threshold: IQR multiplier or z-score cutoff
    
    Returns:
    Boolean mask of outliers
    """
    if method == 'iqr':
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - threshold * IQR
        upper = Q3 + threshold * IQR
        return (series < lower) | (series > upper)
    elif method == 'zscore':
        z_scores = np.abs((series - series.mean()) / series.std())
        return z_scores > threshold


from sklearn.preprocessing import StandardScaler, MinMaxScaler

def scale_features(df, method='standard', feature_cols=None):
    """
    Normalize features for modeling
    
    Parameters:
    df: DataFrame with features
    method: 'standard' (mean=0, std=1) or 'minmax' (range [0,1])
    feature_cols: Columns to scale (None = all numeric)
    
    Returns:
    Scaled DataFrame and fitted scaler object
    """
    if feature_cols is None:
        feature_cols = df.select_dtypes(include=[np.number]).columns
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    return df_scaled, scaler


def temporal_split(series, train_frac=0.8):
    """
    Split time series maintaining temporal order
    
    Parameters:
    series: pandas Series or DataFrame with datetime index
    train_frac: Fraction for training (0-1)
    
    Returns:
    train, test splits
    """
    split_idx = int(len(series) * train_frac)
    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]
    return train, test


from dataclasses import dataclass
from pathlib import Path

@dataclass
class ForestryConfig:
    """Configuration for forestry time series analysis"""
    
    # Data paths
    data_path: str = "forest_data.csv"
    output_dir: str = "forestry_outputs"
    
    # Time series parameters
    time_col: str = "date"
    freq: str = "D"  # Daily
    train_split: float = 0.8
    
    # ARIMA parameters
    arima_order: tuple = (1, 1, 1)
    seasonal_order: tuple = (0, 0, 0, 0)  # (P, D, Q, s)
    
    # Random Forest parameters
    rf_n_estimators: int = 100
    rf_max_depth: int = None
    rf_random_state: int = 42
    
    # Isolation Forest parameters
    if_contamination: float = 0.1
    if_n_estimators: int = 100
    if_random_state: int = 42
    
    # Visualization parameters
    fig_dpi: int = 300
    fig_format: str = "png"


import pandas as pd
import numpy as np

def load_forestry_data(cfg: ForestryConfig) -> pd.DataFrame:
    """
    Load and preprocess forestry time series data
    
    If data file doesn't exist, generate synthetic data for demonstration
    """
    data_path = Path(cfg.data_path)
    
    if not data_path.exists():
        logger.info(f"NOTE: {cfg.data_path} not found. Generating synthetic data.")
        return generate_synthetic_forest_data(cfg)
    
    # Load real data
    df = pd.read_csv(data_path)
    df[cfg.time_col] = pd.to_datetime(df[cfg.time_col])
    df = df.sort_values(cfg.time_col).reset_index(drop=True)
    df = df.set_index(cfg.time_col)
    
    # Handle missing values
    df = df.interpolate(method='linear', limit=7)
    
    return df

def generate_synthetic_forest_data(cfg: ForestryConfig) -> pd.DataFrame:
    """
    Generate synthetic forest time series for demonstration
    
    Simulates 5 years of daily observations including:
    - Tree growth (cumulative with seasonal pattern)
    - Biomass accumulation
    - Temperature (seasonal cycle + noise)
    - Humidity (inverse seasonal cycle)
    - Wind speed (random)
    - Fire risk (derived from climate variables)
    """
    np.random.seed(config.get('data', {}).get('seed', 42))
    
    # Generate 5 years of daily data
    dates = pd.date_range('2020-01-01', '2024-12-31', freq='D')
    n = len(dates)
    
    # Day of year for seasonality
    doy = np.array([d.timetuple().tm_yday for d in dates])
    
    # Tree growth: cumulative with seasonal acceleration in summer
    seasonal_growth = 0.05 + 0.03 * np.sin(2 * np.pi * doy / 365)
    tree_growth = np.cumsum(seasonal_growth + np.random.randn(n) * 0.01)
    
    # Biomass: accumulation with seasonal pattern
    biomass = 1000 + np.cumsum(2 + 3 * np.sin(2 * np.pi * doy / 365) + 
                                np.random.randn(n) * 0.5)
    
    # Temperature: seasonal cycle (summer peak ~30°C, winter low ~10°C)
    temperature = 20 + 10 * np.sin(2 * np.pi * (doy - 80) / 365) + \
                  np.random.randn(n) * 2
    
    # Humidity: inverse seasonal (low in summer heat, high in winter)
    humidity = 60 + 10 * np.cos(2 * np.pi * (doy - 80) / 365) + \
               np.random.randn(n) * 3
    
    # Wind speed: random with slight summer increase
    wind_speed = 5 + 2 * np.sin(2 * np.pi * doy / 365) + \
                 np.abs(np.random.randn(n) * 2)
    
    # NDVI: vegetation index (high in summer, low in winter for deciduous)
    ndvi = 0.6 + 0.3 * np.sin(2 * np.pi * (doy - 80) / 365) + \
           np.random.randn(n) * 0.05
    ndvi = np.clip(ndvi, 0, 1)
    
    # Fire risk: logical combination of climate factors
    # High risk when: hot (>28°C), dry (<50% humidity), windy (>6 m/s)
    fire_risk = ((temperature > 28) & (humidity < 50) & (wind_speed > 6)).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'tree_growth': tree_growth,
        'biomass': biomass,
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'ndvi': ndvi,
        'fire_risk': fire_risk
    })
    
    df = df.set_index('date')
    
    return df


from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

def arima_forecast(series: pd.Series, cfg: ForestryConfig) -> dict:
    """
    ARIMA forecasting for forestry time series
    
    Parameters:
    series: Time series to forecast (e.g., biomass)
    cfg: Configuration object
    
    Returns:
    Dictionary with forecast, metrics, and fitted model
    """
    # Split data
    train_size = int(len(series) * cfg.train_split)
    train = series.iloc[:train_size]
    test = series.iloc[train_size:]
    
    # Fit ARIMA model
    model = ARIMA(train, 
                  order=cfg.arima_order,
                  seasonal_order=cfg.seasonal_order)
    fitted_model = model.fit()
    
    # Forecast
    forecast = fitted_model.forecast(steps=len(test))
    
    # Calculate metrics
    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    mape = np.mean(np.abs((test - forecast) / test)) * 100
    
    return {
        'train': train,
        'test': test,
        'forecast': forecast,
        'model': fitted_model,
        'mae': mae,
        'rmse': rmse,
        'mape': mape
    }


from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def random_forest_classification(df: pd.DataFrame, 
                                  target_col: str,
                                  feature_cols: list,
                                  cfg: ForestryConfig) -> dict:
    """
    Random Forest classification for fire risk or other categorical prediction
    
    Parameters:
    df: DataFrame with features and target
    target_col: Name of target column (e.g., 'fire_risk')
    feature_cols: List of feature column names
    cfg: Configuration object
    
    Returns:
    Dictionary with model, predictions, and metrics
    """
    # Prepare data
    X = df[feature_cols].values
    y = df[target_col].values
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1-cfg.train_split, shuffle=False, random_state=cfg.rf_random_state
    )
    
    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=cfg.rf_n_estimators,
        max_depth=cfg.rf_max_depth,
        random_state=cfg.rf_random_state
    )
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return {
        'model': model,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm,
        'feature_importance': feature_importance
    }


from sklearn.ensemble import IsolationForest

def isolation_forest_anomaly_detection(df: pd.DataFrame,
                                        feature_cols: list,
                                        cfg: ForestryConfig) -> dict:
    """
    Isolation Forest for detecting anomalous forest conditions
    
    Parameters:
    df: DataFrame with features
    feature_cols: List of feature columns to use
    cfg: Configuration object
    
    Returns:
    Dictionary with anomaly labels, scores, and statistics
    """
    # Prepare features
    X = df[feature_cols].values
    
    # Train Isolation Forest
    model = IsolationForest(
        contamination=cfg.if_contamination,
        n_estimators=cfg.if_n_estimators,
        random_state=cfg.if_random_state
    )
    
    # Predict anomalies (-1 = anomaly, 1 = normal)
    predictions = model.fit_predict(X)
    
    # Anomaly scores (lower = more anomalous)
    scores = model.decision_function(X)
    
    # Add to DataFrame
    df_result = df.copy()
    df_result['anomaly'] = predictions
    df_result['anomaly_score'] = scores
    
    # Statistics
    n_anomalies = np.sum(predictions == -1)
    anomaly_rate = n_anomalies / len(predictions)
    
    return {
        'model': model,
        'predictions': predictions,
        'scores': scores,
        'df_with_anomalies': df_result,
        'n_anomalies': n_anomalies,
        'anomaly_rate': anomaly_rate
    }


import matplotlib.pyplot as plt
import seaborn as sns
import yaml

# Configure matplotlib for publication-quality figures
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300
})

def plot_arima_forecast(results: dict, output_path: str, plot: bool = False):
    """Plot ARIMA forecast results"""
    if plot:
        fig, ax = plt.subplots(figsize=tuple(config.get('output', {}).get('figsize', [12, 6])))
    
    # Plot training data
        ax.plot(results['train'].index, results['train'].values, 
                label='Training Data', color='black', linewidth=1)
    
    # Plot test data
        ax.plot(results['test'].index, results['test'].values,
                label='Actual', color='forestgreen', linewidth=1.5)
    
    # Plot forecast
        ax.plot(results['test'].index, results['forecast'].values,
                label='ARIMA Forecast', color='red', linestyle='--', linewidth=1.5)
    
        ax.set_xlabel('Date')
        ax.set_ylabel('Biomass (Mg/ha)')
        ax.set_title(f'ARIMA Biomass Forecast (MAE: {results["mae"]:.2f}, MAPE: {results["mape"]:.2f}%)')
        ax.legend(frameon=False)
    
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

def plot_feature_importance(feature_importance: pd.DataFrame, output_path: str, plot: bool = False):
    """Plot Random Forest feature importance"""
    if plot:
        fig, ax = plt.subplots(figsize=(8, 6))
    
        ax.barh(feature_importance['feature'], feature_importance['importance'], 
                color='steelblue')
        ax.set_xlabel('Importance')
        ax.set_title('Feature Importance for Fire Risk Prediction')
        ax.invert_yaxis()
    
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

def plot_anomalies(df_with_anomalies: pd.DataFrame, 
                   value_col: str,
                   output_path: str):
    """Plot time series with anomalies highlighted"""
                   if plot:
        fig, ax = plt.subplots(figsize=(14, 6))
    
    # Normal points
        normal = df_with_anomalies[df_with_anomalies['anomaly'] == 1]
        ax.plot(normal.index, normal[value_col], 
                color='black', linewidth=0.8, label='Normal')
    
    # Anomalies
        anomalies = df_with_anomalies[df_with_anomalies['anomaly'] == -1]
        ax.scatter(anomalies.index, anomalies[value_col],
                   color='red', s=30, zorder=5, label='Anomaly')
    
        ax.set_xlabel('Date')
        ax.set_ylabel(value_col.replace('_', ' ').title())
        ax.set_title(f'Anomaly Detection in {value_col.replace("_", " ").title()} (n={len(anomalies)})')
        ax.legend(frameon=False)
    
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Main analysis pipeline"""
    
    # Configuration
    cfg = ForestryConfig()
    
    # Create output directory
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    logger.info("Loading forestry data...")
    df = load_forestry_data(cfg)
    logger.info(f"Loaded {len(df)} observations from {df.index.min().date()} to {df.index.max().date()}")
    
    # 1. ARIMA Forecasting for Biomass
    logger.info("\n1. ARIMA Biomass Forecasting...")
    arima_results = arima_forecast(df['biomass'], cfg)
    logger.info(f"   MAE: {arima_results['mae']:.2f} Mg/ha")
    logger.info(f"   RMSE: {arima_results['rmse']:.2f} Mg/ha")
    logger.info(f"   MAPE: {arima_results['mape']:.2f}%")
    plot_arima_forecast(arima_results, output_dir / 'arima_biomass_forecast.png')
    
    # 2. Random Forest Fire Risk Classification
    logger.info("\n2. Random Forest Fire Risk Prediction...")
    rf_features = ['temperature', 'humidity', 'wind_speed']
    rf_results = random_forest_classification(df, 'fire_risk', rf_features, cfg)
    logger.info(f"   Accuracy: {rf_results['accuracy']:.2f}")
    logger.info("\n   Feature Importance:")
    logger.info(rf_results['feature_importance'])
    plot_feature_importance(rf_results['feature_importance'], 
                           output_dir / 'fire_risk_feature_importance.png')
    
    # 3. Isolation Forest Anomaly Detection
    logger.info("\n3. Isolation Forest Anomaly Detection...")
    if_features = ['temperature', 'humidity', 'wind_speed', 'ndvi']
    if_results = isolation_forest_anomaly_detection(df, if_features, cfg)
    logger.info(f"   Detected {if_results['n_anomalies']} anomalies ({if_results['anomaly_rate']:.1%} of data)")
    plot_anomalies(if_results['df_with_anomalies'], 'temperature', 
                   output_dir / 'anomaly_detection_temperature.png')
    
    logger.info(f"\nAll outputs saved to {output_dir}/")
    logger.info("Analysis complete.")

if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
