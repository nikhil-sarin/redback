"""
Comprehensive regression tests for ALL redback models.

Tests all models against reference data stored in a single compressed file.
Investigate failures before deliberately updating reference data with:
    python test/reference_results/generate_all_model_ref_data.py
"""

import importlib
import os
import unittest
import numpy as np
import redback
import pickle
import gzip
import warnings
from unittest.mock import Mock, patch

import pytest

from test.reference_results.generate_all_model_ref_data import (
    FINITE_CASE_REPLACEMENTS, generate_ref_data_for_model,
)

_dirname = os.path.dirname(__file__)
REFERENCE_FILE = os.path.join(_dirname, "reference_results", "all_models_reference.pkl.gz")


class TestAllModelsRegression(unittest.TestCase):
    """Test all models against comprehensive reference data."""
    
    @classmethod
    def setUpClass(cls):
        """Load all reference data once."""
        if not os.path.exists(REFERENCE_FILE):
            raise FileNotFoundError(
                f"Reference data not found at {REFERENCE_FILE}. "
                "Generate it with: python test/reference_results/generate_all_model_ref_data.py"
            )
        
        with gzip.open(REFERENCE_FILE, 'rb') as f:
            cls.reference_data = pickle.load(f)
        
        print(f"\nLoaded reference data for {len(cls.reference_data)} models")
    
    def _test_model(self, model_key):
        """Generic test method for any model."""
        # Parse model key
        category, model_name = model_key.split('.')
        
        # Get model function
        module_map = {
            'kilonova': redback.transient_models.kilonova_models,
            'supernova': redback.transient_models.supernova_models,
            'magnetar': redback.transient_models.magnetar_driven_ejecta_models,
            'tde': redback.transient_models.tde_models,
            'afterglow': redback.transient_models.afterglow_models,
            'shock_powered': redback.transient_models.shock_powered_models,
        }
        
        model_func = getattr(module_map[category], model_name)
        
        # Get reference data
        ref_data = self.reference_data[model_key]
        params_list = ref_data['params']
        results_list = ref_data['results']
        metadata = ref_data['metadata']

        self.assertEqual(len(params_list), len(results_list), model_key)
        for index, ref_result in enumerate(results_list):
            self.assertTrue(np.all(np.isfinite(ref_result)),
                            f"{model_key} case {index}: nonfinite reference values")
        
        # Test each parameter combination (should be 3)
        for params, ref_result in zip(params_list, results_list):
            current_kwargs = {
                'time': metadata['time_array'],
                **metadata['eval_kwargs'],
                **params
            }
            
            for dep in metadata.get('optional_dependencies', []):
                try:
                    importlib.import_module(dep)
                except ImportError:
                    self.skipTest(f"Optional dependency '{dep}' not installed")
                    return

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = model_func(**current_kwargs)

            self.assertTrue(np.all(np.isfinite(result)),
                            f"{model_key}: nonfinite actual values for params {params}")
            
            # Compare results
            try:
                np.testing.assert_allclose(
                    result, ref_result,
                    rtol=metadata.get('rtol', 1e-5), atol=1e-12, equal_nan=False)
            except AssertionError as e:
                self.fail(
                    f"{model_key} output changed for params {params}\n"
                    f"Max difference: {np.max(np.abs(result - ref_result))}\n"
                    f"Original error: {e}"
                )


# Dynamically create test methods for each model
def _create_test_methods():
    """Create a test method for each model in the reference data."""
    # Load reference data to get model list
    if os.path.exists(REFERENCE_FILE):
        with gzip.open(REFERENCE_FILE, 'rb') as f:
            reference_data = pickle.load(f)
        
        # Create a test method for each model
        for model_key in reference_data.keys():
            test_name = f"test_{model_key.replace('.', '_')}"
            
            # Create test method
            def make_test(key):
                def test_method(self):
                    self._test_model(key)
                return test_method
            
            # Add to test class
            setattr(TestAllModelsRegression, test_name, make_test(model_key))
        
        print(f"Created {len(reference_data)} test methods")


# Create test methods when module is imported
_create_test_methods()


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('side', ['actual', 'reference', 'both'])
def test_regression_rejects_nonfinite_values(bad, side):
    reference = [bad if side in ('reference', 'both') else 1.0]
    actual = [bad if side in ('actual', 'both') else 1.0]
    case = TestAllModelsRegression()
    case.reference_data = {'supernova.arnett': {
        'params': [{}], 'results': [reference],
        'metadata': {'time_array': [1.0], 'eval_kwargs': {}},
    }}
    with patch.object(redback.transient_models.supernova_models, 'arnett', return_value=actual):
        with pytest.raises(AssertionError, match='nonfinite'):
            case._test_model('supernova.arnett')


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('index', [0, 1, 2])
def test_generator_rejects_any_nonfinite_case(bad, index):
    outputs = [np.ones(3) for _ in range(3)]
    outputs[index][1] = bad
    with patch('redback.priors.get_priors', return_value={}):
        success, error, data = generate_ref_data_for_model(
            'supernova', 'arnett', Mock(side_effect=outputs), np.array([1., 10., 100.]))
    assert not success
    assert 'Nonfinite output for supernova.arnett' in error
    assert data is None


def _reference_case(model_key, index):
    with gzip.open(REFERENCE_FILE, 'rb') as stream:
        data = pickle.load(stream)[model_key]
    audit = next(entry for entry in data['metadata']['finite_case_replacements']
                 if entry['case_index'] == index)
    return data, audit


@pytest.mark.parametrize('model_key,index', [
    (key, index) for key, cases in FINITE_CASE_REPLACEMENTS.items() for index in cases
])
def test_replacement_audit_and_constraints(model_key, index):
    data, audit = _reference_case(model_key, index)
    overrides, reason = FINITE_CASE_REPLACEMENTS[model_key][index]
    assert audit['replacement_params'] == data['params'][index]
    assert data['params'][index] == {**audit['original_params'], **overrides}
    assert audit['reason'] == reason
    assert audit['nonfinite_indices'] == ([[2]] if index == 2 else [[0], [1], [2]])
    assert np.all(np.isfinite(data['results'][index]))
    name = model_key.split('.')[1]
    if 'ejecta_relation' in name or name == 'slsn':
        priors = redback.priors.get_priors(name, constraint=True)
        assert priors.evaluate_constraints(data['params'][index]) == 1
        if 'ejecta_relation' in name:
            assert priors.evaluate_constraints(audit['original_params']) == 0
    else:
        assert 0 < data['params'][index]['shocked_fraction'] <= 1


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'shocked_fraction=0 is a physical zero-cocoon limit, but _shocked_cocoon '
    'divides by zero diffusion time; expected flux is the baseline kilonova.'))
def test_zero_cocoon_matches_baseline_kilonova():
    data, audit = _reference_case('kilonova.two_component_kilonova_with_cocoon', 0)
    kwargs = {'time': data['metadata']['time_array'],
              **data['metadata']['eval_kwargs'], **audit['original_params']}
    models = redback.transient_models.kilonova_models
    baseline = models.two_component_kilonova_model(**kwargs)
    assert np.all(np.isfinite(baseline))
    actual = models.two_component_kilonova_with_cocoon(**kwargs)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, baseline, rtol=1e-5, atol=1e-12, equal_nan=False)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'theta_pb=0 is a physical zero-power engine; SLSN CutoffBlackbody '
    'normalizes zero luminosity by zero radius squared, yielding nonfinite flux.'))
def test_aligned_slsn_engine_has_zero_flux():
    data, audit = _reference_case('supernova.slsn', 0)
    actual = redback.transient_models.supernova_models.slsn(
        time=data['metadata']['time_array'], **data['metadata']['eval_kwargs'],
        **audit['original_params'])
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, 0.0, rtol=0, atol=0, equal_nan=False)


if __name__ == '__main__':
    unittest.main()
