DATABASE_PATH = 'data/f1_data.db'
INPUT_CSV = 'data/lap_times.csv'
OUTPUT_MODEL = 'models/position_predictor.pkl'
OUTPUT_RESULTS = 'outputs/model_results.csv'
OUTPUT_PREDICTIONS = 'outputs/predictions.csv'

ROLLING_WINDOW_SMALL = 3
ROLLING_WINDOW_LARGE = 5
PREDICTION_LAP_THRESHOLD = 10  # Predict from lap 10 onwards

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100
