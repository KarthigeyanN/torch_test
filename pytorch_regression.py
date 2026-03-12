import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

# configure seaborn for professional plots
sns.set(style="whitegrid", context="notebook")

class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)

def prepare_and_train_regression(df, feature_cols, target_col, test_size=0.2, epochs=100, learning_rate=0.01):
    """
    Prepares data from a DataFrame for regression and trains a simple linear regression model using PyTorch.

    Args:
    df (pd.DataFrame): The input DataFrame.
    feature_cols (list): List of column names to use as features.
    target_col (str): Column name for the target variable.
    test_size (float): Proportion of data to use for testing (default 0.2).
    epochs (int): Number of training epochs (default 100).
    learning_rate (float): Learning rate for the optimizer (default 0.01).

    Returns:
    dict: A dictionary containing the trained model, training loss history, and test predictions.
    """
    # Extract features and target
    X = df[feature_cols].values
    y = df[target_col].values.reshape(-1, 1)

    # Handle missing values (simple imputation with mean)
    X = pd.DataFrame(X).fillna(pd.DataFrame(X).mean()).values
    y = pd.DataFrame(y).fillna(pd.DataFrame(y).mean()).values

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Standardize the features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    # Define the model
    input_dim = X_train.shape[1]
    model = LinearRegressionModel(input_dim)

    # Define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    # Training loop
    train_losses = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        test_predictions = model(X_test_tensor).numpy()

    return {
        'model': model,
        'train_losses': train_losses,
        'test_predictions': test_predictions,
        'y_test': y_test,
        'scaler': scaler
    }

def read_sdf_and_generate_fingerprints(sdf_file_path, radius=2, n_bits=2048, include_properties=None):
    """
    Reads an SDF file using RDKit and generates Morgan fingerprints for each molecule.
    
    Args:
    sdf_file_path (str): Path to the SDF file.
    radius (int): Radius for Morgan fingerprint generation (default 2).
    n_bits (int): Number of bits for the fingerprint (default 2048).
    include_properties (list): List of property names to include from the SDF file (optional).
    
    Returns:
    pd.DataFrame: DataFrame containing fingerprints as columns and optional molecular properties.
    """
    suppl = Chem.SDMolSupplier(sdf_file_path)
    
    fingerprints = []
    properties_list = []
    valid_indices = []
    
    for idx, mol in enumerate(suppl):
        if mol is None:
            continue  # Skip invalid molecules
        
        # Generate Morgan fingerprint
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        fingerprints.append(list(fp))
        valid_indices.append(idx)
        
        # Extract properties if specified
        if include_properties:
            props = {}
            for prop in include_properties:
                try:
                    props[prop] = mol.GetProp(prop)
                except KeyError:
                    props[prop] = None
            properties_list.append(props)
    
    # Create DataFrame with fingerprints
    fp_columns = [f'bit_{i}' for i in range(n_bits)]
    df = pd.DataFrame(fingerprints, columns=fp_columns)
    
    # Add properties if they were extracted
    if include_properties and properties_list:
        properties_df = pd.DataFrame(properties_list)
        df = pd.concat([df, properties_df], axis=1)
    
    # Add molecule index
    df['mol_index'] = valid_indices
    
    return df


def plot_training_loss(train_losses, title="Training Loss over Epochs", figsize=(8,5)):
    """
    Plots training loss over epochs with a professional appearance.

    Args:
        train_losses (list): List of loss values recorded during training.
        title (str): Title for the plot.
        figsize (tuple): Figure size.
    """
    plt.figure(figsize=figsize)
    epochs = list(range(1, len(train_losses) + 1))
    sns.lineplot(x=epochs, y=train_losses, marker="o", color="b")
    plt.title(title, fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.xticks(epochs)
    plt.tight_layout()
    plt.show()


def plot_predictions(y_true, y_pred, title="Actual vs Predicted", figsize=(6,6)):
    """
    Scatter plot comparing true and predicted values with a 45-degree reference line.

    Args:
        y_true (array-like): True target values.
        y_pred (array-like): Predicted values from the model.
        title (str): Title for the plot.
        figsize (tuple): Figure size.
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    plt.figure(figsize=figsize)
    sns.scatterplot(x=y_true, y=y_pred, s=50, edgecolor="k", alpha=0.7)
    max_val = max(y_true.max(), y_pred.max())
    min_val = min(y_true.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], "r--")
    plt.title(title, fontsize=14)
    plt.xlabel("Actual", fontsize=12)
    plt.ylabel("Predicted", fontsize=12)
    plt.tight_layout()
    plt.show()


def main():
    """
    Main entry point for the script. Parses command-line arguments and runs the
    entire pipeline from SDF file to trained model and plots.

    Args:
        sdf (str): Path to the input SDF file
        --target (str): Property name to use as regression target (must exist in SDF)
        --radius (int): Fingerprint radius (default 2)
        --bits (int): Number of fingerprint bits (default 2048)
        --test_size (float): Proportion of data for testing (default 0.2)
        --epochs (int): Training epochs (default 100)
        --lr (float): Learning rate (default 0.01)

    Returns:
        None
    """
     parser = argparse.ArgumentParser(description="Process an SDF file, generate fingerprints, run regression, and plot results.")
    parser.add_argument("sdf", help="Path to the input SDF file")
    parser.add_argument("--target", help="Property name to use as regression target (must exist in SDF)", default=None)
    parser.add_argument("--radius", type=int, help="Fingerprint radius", default=2)
    parser.add_argument("--bits", type=int, help="Number of fingerprint bits", default=2048)
    parser.add_argument("--test_size", type=float, help="Proportion of data for testing", default=0.2)
    parser.add_argument("--epochs", type=int, help="Training epochs", default=100)
    parser.add_argument("--lr", type=float, help="Learning rate", default=0.01)
    args = parser.parse_args()

    print(f"Reading SDF from {args.sdf}")
    df_fp = read_sdf_and_generate_fingerprints(
        args.sdf, radius=args.radius, n_bits=args.bits,
        include_properties=[args.target] if args.target else None
    )

    if args.target:
        if args.target not in df_fp.columns:
            raise ValueError(f"Target property '{args.target}' not found in fingerprint DataFrame")

        # prepare data for regression
        feature_cols = [col for col in df_fp.columns if col.startswith('bit_')]
        target_col = args.target
        print("Training regression model...")
        result = prepare_and_train_regression(
            df_fp, feature_cols, target_col,
            test_size=args.test_size,
            epochs=args.epochs,
            learning_rate=args.lr
        )

        # plotting results
        print("Plotting training loss...")
        plot_training_loss(result['train_losses'])
        print("Plotting predictions...")
        plot_predictions(result['y_test'], result['test_predictions'])
    else:
        print("No target specified; only fingerprints generated.")
        print(df_fp.head())


if __name__ == '__main__':
    main()
