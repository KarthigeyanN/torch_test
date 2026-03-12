# PyTorch Regression with Molecular Fingerprints

A comprehensive Python toolkit for molecular property prediction using PyTorch regression models trained on RDKit Morgan fingerprints.

## Features

- **SDF File Processing**: Read molecular structures from SDF files using RDKit
- **Morgan Fingerprints**: Generate high-dimensional molecular fingerprints (configurable radius and bit size)
- **PyTorch Regression**: Train linear regression models with automatic feature scaling and train/test splitting
- **Professional Visualization**: Plot training loss curves and prediction accuracy with publication-quality graphics
- **Command-Line Interface**: Easy-to-use CLI for end-to-end workflows

## Installation

### Prerequisites
- Python 3.7+
- pip or conda

### Setup

1. Clone or download this repository
2. Navigate to the project directory:
   ```bash
   cd torch_test
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Command-Line Interface

Run the complete pipeline from SDF file to trained model and plots:

```bash
python pytorch_regression.py molecules.sdf --target activity --epochs 100
```

#### Arguments

- `sdf` (required): Path to the input SDF file
- `--target`: Property name to use as regression target (must exist in the SDF as a molecule property)
- `--radius`: Fingerprint radius (default: 2)
- `--bits`: Number of fingerprint bits (default: 2048)
- `--test_size`: Proportion of data for testing (default: 0.2)
- `--epochs`: Number of training epochs (default: 100)
- `--lr`: Learning rate for the optimizer (default: 0.01)

#### Examples

Generate fingerprints only (no regression):
```bash
python pytorch_regression.py molecules.sdf
```

Train with custom fingerprint and training parameters:
```bash
python pytorch_regression.py molecules.sdf --target logP --radius 3 --bits 1024 --epochs 200 --lr 0.001
```

### Python API

Use the functions directly in your own scripts:

```python
from pytorch_regression import (
    read_sdf_and_generate_fingerprints,
    prepare_and_train_regression,
    plot_training_loss,
    plot_predictions
)

# Load and generate fingerprints
df = read_sdf_and_generate_fingerprints(
    'molecules.sdf',
    radius=2,
    n_bits=2048,
    include_properties=['activity']
)

# Train regression model
result = prepare_and_train_regression(
    df,
    feature_cols=[col for col in df.columns if col.startswith('bit_')],
    target_col='activity',
    epochs=100,
    learning_rate=0.01
)

# Visualize results
plot_training_loss(result['train_losses'])
plot_predictions(result['y_test'], result['test_predictions'])
```

## Functions

### `read_sdf_and_generate_fingerprints(sdf_file_path, radius=2, n_bits=2048, include_properties=None)`

Reads an SDF file and generates Morgan fingerprints for each molecule.

**Parameters:**
- `sdf_file_path` (str): Path to the SDF file
- `radius` (int): Radius for Morgan fingerprint generation
- `n_bits` (int): Number of bits in the fingerprint
- `include_properties` (list): Property names to extract from molecules

**Returns:**
- pandas.DataFrame: Columns for each fingerprint bit, optional properties, and `mol_index`

### `prepare_and_train_regression(df, feature_cols, target_col, test_size=0.2, epochs=100, learning_rate=0.01)`

Trains a PyTorch linear regression model on fingerprint features.

**Parameters:**
- `df` (pd.DataFrame): Input DataFrame with features and target
- `feature_cols` (list): Column names to use as features
- `target_col` (str): Target column name
- `test_size` (float): Test set proportion
- `epochs` (int): Number of training epochs
- `learning_rate` (float): Optimizer learning rate

**Returns:**
- dict: Contains `model`, `train_losses`, `test_predictions`, `y_test`, and `scaler`

### `plot_training_loss(train_losses, title="Training Loss over Epochs", figsize=(8,5))`

Plots training loss over epochs.

### `plot_predictions(y_true, y_pred, title="Actual vs Predicted", figsize=(6,6))`

Creates a scatter plot of actual vs. predicted values with a reference line.

## Running Tests

Execute the unit test suite:

```bash
python -m unittest test_pytorch_regression.py
```

Run tests for a specific class:
```bash
python -m unittest test_pytorch_regression.TestPrepareAndTrainRegression
```

## Project Structure

```
torch_test/
├── pytorch_regression.py          # Main module with all functions
├── test_pytorch_regression.py     # Unit tests
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── .gitignore                     # Git ignore patterns
```

## Dependencies

- **pandas**: Data manipulation and DataFrame operations
- **torch**: PyTorch framework for model training
- **scikit-learn**: Preprocessing and train/test splitting
- **rdkit**: Molecular structure handling and fingerprint generation
- **matplotlib**: Plotting functionality
- **seaborn**: Enhanced visualization styling
- **numpy**: Numerical operations

## Notes

- Missing values in features and targets are imputed with column means
- Features are automatically standardized using StandardScaler
- The model uses a simple linear architecture (`nn.Linear`)
- Loss function: Mean Squared Error (MSE)
- Optimizer: Stochastic Gradient Descent (SGD)

## License

This project is provided as-is for research and educational purposes.

## Support

For issues or questions, please refer to the test file for usage examples or review function docstrings in `pytorch_regression.py`.
