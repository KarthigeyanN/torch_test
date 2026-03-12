import unittest
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from pytorch_regression import LinearRegressionModel, prepare_and_train_regression, read_sdf_and_generate_fingerprints
from tempfile import NamedTemporaryFile
from rdkit import Chem
from rdkit.Chem import AllChem


class TestLinearRegressionModel(unittest.TestCase):
    """Test cases for LinearRegressionModel"""

    def test_model_initialization(self):
        """Test that the model initializes correctly"""
        input_dim = 10
        model = LinearRegressionModel(input_dim)
        self.assertIsInstance(model, nn.Module)
        self.assertEqual(model.linear.in_features, input_dim)
        self.assertEqual(model.linear.out_features, 1)

    def test_forward_pass(self):
        """Test forward pass with correct tensor shape"""
        input_dim = 10
        batch_size = 5
        model = LinearRegressionModel(input_dim)
        
        # Create dummy input
        x = torch.randn(batch_size, input_dim)
        output = model(x)
        
        # Check output shape
        self.assertEqual(output.shape, (batch_size, 1))

    def test_forward_pass_single_sample(self):
        """Test forward pass with a single sample"""
        input_dim = 10
        model = LinearRegressionModel(input_dim)
        
        x = torch.randn(1, input_dim)
        output = model(x)
        
        self.assertEqual(output.shape, (1, 1))


class TestPrepareAndTrainRegression(unittest.TestCase):
    """Test cases for prepare_and_train_regression function"""

    def setUp(self):
        """Set up test data"""
        np.random.seed(42)
        # Create a simple synthetic dataset
        n_samples = 100
        n_features = 5
        self.X = np.random.randn(n_samples, n_features)
        self.y = 2 * self.X[:, 0] + 3 * self.X[:, 1] + np.random.randn(n_samples) * 0.1
        self.df = pd.DataFrame(self.X, columns=[f'feature_{i}' for i in range(n_features)])
        self.df['target'] = self.y

    def test_function_returns_dictionary(self):
        """Test that the function returns a dictionary"""
        result = prepare_and_train_regression(
            self.df, 
            feature_cols=[f'feature_{i}' for i in range(5)],
            target_col='target',
            epochs=10
        )
        self.assertIsInstance(result, dict)

    def test_return_dict_keys(self):
        """Test that the returned dictionary contains expected keys"""
        result = prepare_and_train_regression(
            self.df,
            feature_cols=[f'feature_{i}' for i in range(5)],
            target_col='target',
            epochs=10
        )
        expected_keys = {'model', 'train_losses', 'test_predictions', 'y_test', 'scaler'}
        self.assertEqual(set(result.keys()), expected_keys)

    def test_model_training_reduces_loss(self):
        """Test that training reduces loss over epochs"""
        result = prepare_and_train_regression(
            self.df,
            feature_cols=[f'feature_{i}' for i in range(5)],
            target_col='target',
            epochs=50,
            learning_rate=0.01
        )
        train_losses = result['train_losses']
        # Check that loss generally decreases (allow some variance)
        self.assertGreater(train_losses[0], train_losses[-1])

    def test_test_predictions_shape(self):
        """Test that test predictions have correct shape"""
        result = prepare_and_train_regression(
            self.df,
            feature_cols=[f'feature_{i}' for i in range(5)],
            target_col='target',
            test_size=0.2,
            epochs=10
        )
        predictions = result['test_predictions']
        y_test = result['y_test']
        self.assertEqual(predictions.shape[0], y_test.shape[0])

    def test_missing_values_handling(self):
        """Test that missing values are handled correctly"""
        df_with_missing = self.df.copy()
        df_with_missing.loc[0:5, 'feature_0'] = np.nan
        df_with_missing.loc[10:15, 'target'] = np.nan
        
        # Should not raise an error
        result = prepare_and_train_regression(
            df_with_missing,
            feature_cols=[f'feature_{i}' for i in range(5)],
            target_col='target',
            epochs=10
        )
        self.assertIsNotNone(result)

    def test_custom_epochs_and_learning_rate(self):
        """Test with custom epochs and learning rate"""
        epochs = 20
        result = prepare_and_train_regression(
            self.df,
            feature_cols=[f'feature_{i}' for i in range(5)],
            target_col='target',
            epochs=epochs,
            learning_rate=0.05
        )
        self.assertEqual(len(result['train_losses']), epochs)

    def test_scaler_returned(self):
        """Test that scaler is returned"""
        result = prepare_and_train_regression(
            self.df,
            feature_cols=[f'feature_{i}' for i in range(5)],
            target_col='target',
            epochs=10
        )
        from sklearn.preprocessing import StandardScaler
        self.assertIsInstance(result['scaler'], StandardScaler)


class TestReadSdfAndGenerateFingerprints(unittest.TestCase):
    """Test cases for read_sdf_and_generate_fingerprints function"""

    @staticmethod
    def create_test_sdf(filename, num_molecules=5):
        """Create a test SDF file with sample molecules"""
        writer = Chem.SDWriter(filename)
        smiles_list = [
            'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
            'c1ccccc1',  # Benzene
            'CCO',  # Ethanol
            'CC(C)Cc1ccc(cc1)C(C)C(O)=O',  # Ibuprofen
            'CN1C=NC2=C1C(=O)N(C(=O)N2C)C'  # Caffeine
        ]
        for i, smiles in enumerate(smiles_list[:num_molecules]):
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                mol.SetProp("mol_id", f"mol_{i}")
                mol.SetProp("activity", str(np.random.rand()))
                writer.write(mol)
        writer.close()

    def test_function_returns_dataframe(self):
        """Test that the function returns a DataFrame"""
        with NamedTemporaryFile(suffix='.sdf', delete=False) as temp_file:
            self.create_test_sdf(temp_file.name)
            df = read_sdf_and_generate_fingerprints(temp_file.name)
            self.assertIsInstance(df, pd.DataFrame)

    def test_fingerprint_dimensions(self):
        """Test that fingerprints have correct dimensions"""
        with NamedTemporaryFile(suffix='.sdf', delete=False) as temp_file:
            self.create_test_sdf(temp_file.name, num_molecules=3)
            n_bits = 1024
            df = read_sdf_and_generate_fingerprints(temp_file.name, n_bits=n_bits)
            
            # Should have n_bits + mol_index column
            self.assertEqual(df.shape[1], n_bits + 1)

    def test_fingerprint_columns_naming(self):
        """Test that fingerprint columns are named correctly"""
        with NamedTemporaryFile(suffix='.sdf', delete=False) as temp_file:
            self.create_test_sdf(temp_file.name, num_molecules=2)
            n_bits = 512
            df = read_sdf_and_generate_fingerprints(temp_file.name, n_bits=n_bits)
            
            expected_columns = [f'bit_{i}' for i in range(n_bits)] + ['mol_index']
            self.assertEqual(list(df.columns), expected_columns)

    def test_with_properties_extraction(self):
        """Test that properties are extracted correctly"""
        with NamedTemporaryFile(suffix='.sdf', delete=False) as temp_file:
            self.create_test_sdf(temp_file.name, num_molecules=3)
            df = read_sdf_and_generate_fingerprints(
                temp_file.name,
                n_bits=512,
                include_properties=['mol_id', 'activity']
            )
            
            # Check that properties columns are present
            self.assertIn('mol_id', df.columns)
            self.assertIn('activity', df.columns)

    def test_invalid_radius_parameter(self):
        """Test with different radius values"""
        with NamedTemporaryFile(suffix='.sdf', delete=False) as temp_file:
            self.create_test_sdf(temp_file.name, num_molecules=2)
            
            # Test radius = 1
            df1 = read_sdf_and_generate_fingerprints(temp_file.name, radius=1, n_bits=512)
            self.assertEqual(df1.shape[1], 512 + 1)  # fingerprints + mol_index
            
            # Test radius = 3
            df3 = read_sdf_and_generate_fingerprints(temp_file.name, radius=3, n_bits=512)
            self.assertEqual(df3.shape[1], 512 + 1)

    def test_number_of_molecules_processed(self):
        """Test that all valid molecules are processed"""
        with NamedTemporaryFile(suffix='.sdf', delete=False) as temp_file:
            num_mols = 5
            self.create_test_sdf(temp_file.name, num_molecules=num_mols)
            df = read_sdf_and_generate_fingerprints(temp_file.name)
            
            # Should have 5 rows (one per molecule)
            self.assertEqual(df.shape[0], num_mols)

    def test_fingerprints_are_binary(self):
        """Test that fingerprints contain only binary values"""
        with NamedTemporaryFile(suffix='.sdf', delete=False) as temp_file:
            self.create_test_sdf(temp_file.name, num_molecules=3)
            df = read_sdf_and_generate_fingerprints(temp_file.name, n_bits=512)
            
            # Get fingerprint columns (exclude mol_index)
            fp_cols = [col for col in df.columns if col.startswith('bit_')]
            fp_data = df[fp_cols].values
            
            # Check all values are 0 or 1
            self.assertTrue(np.all((fp_data == 0) | (fp_data == 1)))


if __name__ == '__main__':
    unittest.main()
