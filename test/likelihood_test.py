import bilby.core.prior
import numpy as np
import unittest
import redback
from unittest import mock

from redback import likelihoods
from redback.utils import calc_flux_density_from_ABmag


class ModelExceptionPropagationTest(unittest.TestCase):
    def test_model_errors_propagate(self):
        for likelihood_class in (
                likelihoods.GaussianLikelihood,
                likelihoods.GaussianLikelihoodOnMagnitudeFlux,
                likelihoods.GaussianLikelihoodWithUpperLimits,
                likelihoods.GaussianLikelihoodQuadratureNoise,
                likelihoods.GaussianLikelihoodWithFractionalNoise,
                likelihoods.GaussianLikelihoodWithSystematicNoise,
                likelihoods.MixtureGaussianLikelihood,
                likelihoods.StudentTLikelihood,
                likelihoods.GaussianLikelihoodUniformXErrors):
            for exception in (ValueError, RuntimeError):
                def model(time, **kwargs):
                    raise exception('deliberate model failure')
                kwargs = dict(x=np.array([1.]), y=np.array([20.]), sigma=.1, function=model)
                if likelihood_class is likelihoods.GaussianLikelihoodWithUpperLimits:
                    kwargs.update(detections=np.array([False]), data_mode='magnitude')
                if likelihood_class in (likelihoods.GaussianLikelihoodQuadratureNoise,
                                        likelihoods.GaussianLikelihoodWithFractionalNoise,
                                        likelihoods.GaussianLikelihoodWithSystematicNoise):
                    kwargs['sigma_i'] = kwargs.pop('sigma')
                if likelihood_class is likelihoods.GaussianLikelihoodUniformXErrors:
                    kwargs['bin_size'] = np.array([.1])
                likelihood = likelihood_class(**kwargs)
                if likelihood_class is likelihoods.StudentTLikelihood:
                    likelihood.parameters['nu'] = 3.
                with self.subTest(likelihood=likelihood_class, exception=exception):
                    with self.assertRaises(exception):
                        likelihood.log_likelihood()


class NonFiniteLikelihoodTest(unittest.TestCase):
    def test_nan_parameter_regions_never_outrank_finite_models(self):
        classes = (
            likelihoods.GaussianLikelihood, likelihoods.GaussianLikelihoodOnMagnitudeFlux,
            likelihoods.GaussianLikelihoodWithUpperLimits, likelihoods.StudentTLikelihood,
            likelihoods.MixtureGaussianLikelihood, likelihoods.GaussianLikelihoodQuadratureNoise,
            likelihoods.GaussianLikelihoodWithFractionalNoise,
            likelihoods.GaussianLikelihoodWithSystematicNoise,
            likelihoods.GaussianLikelihoodUniformXErrors,
            likelihoods.GaussianLikelihoodQuadratureNoiseNonDetections)
        for cls in classes:
            def model(time, amplitude, **kwargs):
                result = np.asarray(time, dtype=float).copy()
                if amplitude < 0:
                    result[-1] = np.nan
                return result
            kwargs = dict(x=np.array([1., 2., 3.]), y=np.array([1., 2., 3.]),
                          sigma=2., function=model)
            if cls in (likelihoods.GaussianLikelihoodQuadratureNoise,
                       likelihoods.GaussianLikelihoodWithFractionalNoise,
                       likelihoods.GaussianLikelihoodWithSystematicNoise,
                       likelihoods.GaussianLikelihoodQuadratureNoiseNonDetections):
                kwargs['sigma_i'] = kwargs.pop('sigma')
            if cls is likelihoods.GaussianLikelihoodUniformXErrors:
                kwargs['bin_size'] = 1.
            if cls is likelihoods.GaussianLikelihoodWithUpperLimits:
                kwargs['detections'] = np.array([True, True, False])
            if cls is likelihoods.GaussianLikelihoodQuadratureNoiseNonDetections:
                kwargs['upperlimit_kwargs'] = {'flux': 10.}
            with self.subTest(likelihood=cls):
                likelihood = cls(**kwargs)
                likelihood.parameters.update(amplitude=1., sigma=2.)
                good = likelihood.log_likelihood()
                self.assertTrue(np.isfinite(good))
                bad = likelihood.log_likelihood({'amplitude': -1.})
                self.assertEqual(bad, -np.inf)
                self.assertLess(bad, good)

    def test_nonfinite_scalar_results_are_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            self.assertEqual(likelihoods._finite_log_likelihood(value), -np.inf)
        self.assertEqual(likelihoods._finite_log_likelihood(3.), 3.)

    def test_poisson_preserves_valid_zero_rates_and_rejects_nan(self):
        def model(time, amplitude, **kwargs):
            return np.full_like(time, amplitude)
        likelihood = likelihoods.PoissonLikelihood(
            time=np.array([1., 2.]), counts=np.array([0., 0.]),
            function=model, dt=1.)
        likelihood.parameters.update(amplitude=0., background_rate=0.)
        self.assertEqual(likelihood.log_likelihood(), 0.)
        self.assertEqual(likelihood.log_likelihood({'amplitude': np.nan}), -np.inf)
        self.assertEqual(likelihood.log_likelihood({'amplitude': np.inf}), -np.inf)
        likelihood.y = np.array([0., 1.])
        self.assertEqual(likelihood.log_likelihood({'amplitude': 0.}), -np.inf)


class AsymmetricGaussianLikelihoodTest(unittest.TestCase):
    def test_split_normal_selects_correct_side_and_normalisation(self):
        def model(time, prediction):
            return np.full_like(time, prediction)

        likelihood = likelihoods.GaussianLikelihood(
            x=np.array([0.]), y=np.array([10.]),
            sigma=np.array([[4.], [1.]]), function=model)
        # Check each side separately so opposite residuals cannot hide a swap.
        for prediction, expected in (
                (12., np.log(np.sqrt(2 / np.pi) / 5) - .5 * (2 / 4) ** 2),
                (8., np.log(np.sqrt(2 / np.pi) / 5) - .5 * (2 / 1) ** 2),
                (10., np.log(np.sqrt(2 / np.pi) / 5))):
            with self.subTest(prediction=prediction):
                self.assertAlmostEqual(
                    likelihood.log_likelihood({'prediction': prediction}), expected)

    def test_equal_sides_reduce_to_one_gaussian(self):
        from scipy.stats import norm
        res = np.array([-1., 0., 2.])
        widths = np.array([2., 3., 4.])
        result = likelihoods.GaussianLikelihood._gaussian_log_likelihood(res, np.stack([widths, widths]))
        self.assertAlmostEqual(result, np.sum(norm.logpdf(res, scale=widths)))

    def test_split_normal_integrates_to_one_and_is_continuous(self):
        from scipy.integrate import quad
        widths = np.array([[4.], [1.]])
        def density(prediction):
            return np.exp(likelihoods.GaussianLikelihood._gaussian_log_likelihood(np.array([-prediction]), widths))
        area = quad(density, -np.inf, 0.)[0] + quad(density, 0., np.inf)[0]
        self.assertAlmostEqual(area, 1., places=10)
        self.assertAlmostEqual(density(-1e-8), density(1e-8), places=12)

    def test_upper_limits_slice_asymmetric_errors_along_observation_axis(self):
        def model(time, **kwargs):
            return np.array([2., 2., 2.])
        sigma = np.array([[2., np.nan, 3.], [1., np.nan, 1.]])
        likelihood = likelihoods.GaussianLikelihoodWithUpperLimits(
            x=np.arange(3), y=np.array([1., 3., 4.]), sigma=sigma,
            function=model, detections=np.array([True, False, True]))
        expected = likelihoods.GaussianLikelihood._gaussian_log_likelihood(
            np.array([-1., 2.]), sigma[:, [0, 2]])
        expected += likelihood._upper_limit_log_likelihood(likelihood.y, model(None))
        self.assertAlmostEqual(likelihood.log_likelihood(), expected)
        self.assertTrue(np.isfinite(likelihood.noise_log_likelihood()))


class GaussianLikelihoodTest(unittest.TestCase):

    def setUp(self):
        self.x = np.array([0, 1, 2])
        self.y = np.array([0, 1, 2])
        self.sigma = 1

        def func(x, param_1, param_2, **kwargs):
            return x

        self.function = func
        self.kwargs = dict(kwarg_1='test_kwarg')
        self.likelihood = likelihoods.GaussianLikelihood(
            x=self.x, y=self.y, sigma=self.sigma, function=self.function, kwargs=self.kwargs)

    def tearDown(self):
        del self.x
        del self.y
        del self.sigma
        del self.function
        del self.kwargs
        del self.likelihood

    def test_set_x(self):
        self.assertTrue(np.array_equal(self.x, self.likelihood.x))

    def test_set_y(self):
        self.assertTrue(np.array_equal(self.y, self.likelihood.y))

    def test_set_sigma_float(self):
        self.assertEqual(self.sigma, self.likelihood.sigma)

    def test_set_function(self):
        self.assertEqual(self.function, self.likelihood.function)

    def test_set_kwargs(self):
        self.assertDictEqual(self.kwargs, self.likelihood.kwargs)

    def test_set_kwargs_None(self):
        self.likelihood.kwargs = None
        self.assertDictEqual(dict(), self.likelihood.kwargs)

    def test_set_likelihood_parameters(self):
        self.assertListEqual(['param_1', 'param_2'], list(self.likelihood.parameters.keys()))

    def test_set_sigma_parameter(self):
        self.likelihood = likelihoods.GaussianLikelihood(
            x=self.x, y=self.y, sigma=None, function=self.function, kwargs=self.kwargs)
        self.assertListEqual(sorted(['param_1', 'param_2', 'sigma']),
                             sorted(list(self.likelihood.parameters.keys())))

    def test_N(self):
        self.assertEqual(3, self.likelihood.n)

    def test_log_l_value(self):
        expected = -3 * np.log(2 * np.pi * self.sigma ** 2) / 2
        self.assertEqual(expected, self.likelihood.log_likelihood())

    def test_noise_log_l_value(self):
        expected = np.sum(- (self.y / self.sigma) ** 2 / 2 - np.log(2 * np.pi * self.sigma ** 2) / 2)
        self.assertEqual(expected, self.likelihood.noise_log_likelihood())

    def test_residual(self):
        expected = self.x - self.y
        self.assertTrue(np.array_equal(expected, self.likelihood.residual))


class GaussianLikelihoodOnMagnitudeFluxTest(unittest.TestCase):

    def setUp(self):
        self.x = np.array([0.0, 1.0, 2.0])
        self.magnitudes = np.array([20.0, 20.5, 21.0])
        self.magnitude_errors = np.array([0.1, 0.2, 0.15])

        def function(x, offset, **kwargs):
            return self.magnitudes + offset

        self.function = function
        self.likelihood = likelihoods.GaussianLikelihoodOnMagnitudeFlux(
            x=self.x, y=self.magnitudes, sigma=self.magnitude_errors,
            function=self.function)
        self.likelihood.parameters['offset'] = 0.0

    def test_converts_data_and_model_to_ab_flux_density(self):
        expected_flux_density = calc_flux_density_from_ABmag(self.magnitudes).value
        expected_sigma = (
            np.log(10.0) / 2.5 * expected_flux_density * self.magnitude_errors)

        np.testing.assert_allclose(self.likelihood.y, expected_flux_density)
        np.testing.assert_allclose(self.likelihood.sigma, expected_sigma)
        np.testing.assert_allclose(self.likelihood.model_output, expected_flux_density)

    def test_matches_gaussian_likelihood_on_converted_flux_density(self):
        self.likelihood.parameters['offset'] = 0.2
        control = likelihoods.GaussianLikelihood(
            x=self.x, y=self.likelihood.y, sigma=self.likelihood.sigma,
            function=lambda x: self.likelihood.model_output)

        self.assertAlmostEqual(
            self.likelihood.log_likelihood(), control.log_likelihood())

    def test_scalar_magnitude_error(self):
        likelihood = likelihoods.GaussianLikelihoodOnMagnitudeFlux(
            x=self.x, y=self.magnitudes, sigma=0.1, function=self.function)

        expected = np.log(10.0) / 2.5 * likelihood.y * 0.1
        np.testing.assert_allclose(likelihood.sigma, expected)

    def test_rejects_invalid_data_uncertainties(self):
        for sigma in (0.0, -0.1, np.nan, np.inf):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                likelihoods.GaussianLikelihoodOnMagnitudeFlux(
                    x=self.x, y=self.magnitudes, sigma=sigma,
                    function=self.function)

    def test_non_finite_model_returns_negative_infinity(self):
        def invalid_function(x, offset, **kwargs):
            return np.full_like(x, np.nan)

        likelihood = likelihoods.GaussianLikelihoodOnMagnitudeFlux(
            x=self.x, y=self.magnitudes, sigma=self.magnitude_errors,
            function=invalid_function)
        likelihood.parameters['offset'] = 0.0

        self.assertEqual(likelihood.log_likelihood(), -np.inf)


class GaussianLikelihoodUniformXErrorsTest(unittest.TestCase):

    def setUp(self):
        self.x = np.array([0, 1, 2])
        self.y = np.array([0, 1, 2])
        self.bin_size = 1
        self.sigma = 1

        def func(x, param_1, param_2, **kwargs):
            return x

        self.function = func
        self.kwargs = dict(kwarg_1='test_kwarg')
        self.likelihood = likelihoods.GaussianLikelihoodUniformXErrors(
            x=self.x, y=self.y, sigma=self.sigma, bin_size=self.bin_size, function=self.function, kwargs=self.kwargs)

    def tearDown(self):
        del self.x
        del self.y
        del self.sigma
        del self.bin_size
        del self.function
        del self.kwargs
        del self.likelihood

    def test_xerr(self):
        expected = np.array([1, 1, 1])
        self.assertTrue(np.array_equal(expected, self.likelihood.xerr))

    def test_log_l_value(self):
        expected_x = 0
        expected_y = -3 * np.log(2 * np.pi * self.sigma ** 2) / 2
        expected = expected_x + expected_y
        self.assertEqual(expected, self.likelihood.log_likelihood())
        self.assertEqual(expected_x, self.likelihood.log_likelihood_x())
        self.assertEqual(expected_y, self.likelihood.log_likelihood_y())

    def test_noise_log_l_value(self):
        with mock.patch("redback.likelihoods.GaussianLikelihood._gaussian_log_likelihood") as m:
            m.return_value = 0
            self.assertEqual(0, self.likelihood.noise_log_likelihood())


class GaussianLikelihoodQuadratureNoiseTest(unittest.TestCase):

    def setUp(self):
        self.x = np.array([0, 1, 2])
        self.y = np.array([0, 1, 2])
        self.bin_size = 1
        self.sigma_i = 1

        def func(x, param_1, param_2, **kwargs):
            return x

        self.function = func
        self.kwargs = dict(kwarg_1='test_kwarg')
        self.likelihood = likelihoods.GaussianLikelihoodQuadratureNoise(
            x=self.x, y=self.y, sigma_i=self.sigma_i, function=self.function, kwargs=self.kwargs)
        self.likelihood.parameters['sigma'] = 1

    def tearDown(self):
        del self.x
        del self.y
        del self.sigma_i
        del self.bin_size
        del self.function
        del self.kwargs
        del self.likelihood

    def test_sigma_i(self):
        self.assertEqual(self.sigma_i, self.likelihood.sigma_i)

    def test_full_sigma(self):
        self.assertEqual(np.sqrt(2), self.likelihood.full_sigma)

    def test_log_l_value(self):
        expected = -3 * np.log(2 * np.pi * np.sqrt(2) ** 2) / 2
        self.assertAlmostEqual(expected, self.likelihood.log_likelihood(), places=12)

    def test_noise_log_l_value(self):
        with mock.patch("redback.likelihoods.GaussianLikelihood._gaussian_log_likelihood") as m:
            m.return_value = 0
            self.assertEqual(0, self.likelihood.noise_log_likelihood())


class GaussianLikelihoodQuadratureNoiseNonDetectionsTest(unittest.TestCase):

    def setUp(self):
        self.x = np.array([0, 1, 2])
        self.y = np.array([0, 1, 2])
        self.bin_size = 1
        self.sigma_i = 1
        self.upperlimit_kwargs = dict(upperlimit_kwarg_1='test', flux=1)

        def func(x, param_1, param_2, **kwargs):
            return x

        self.function = func
        self.kwargs = dict(kwarg_1='test_kwarg')
        self.likelihood = likelihoods.GaussianLikelihoodQuadratureNoiseNonDetections(
            x=self.x, y=self.y, sigma_i=self.sigma_i, function=self.function,
            kwargs=self.kwargs, upperlimit_kwargs=self.upperlimit_kwargs)
        self.likelihood.parameters['sigma'] = 1

    def tearDown(self):
        del self.x
        del self.y
        del self.sigma_i
        del self.bin_size
        del self.function
        del self.kwargs
        del self.likelihood

    def test_upper_limit_kwargs(self):
        self.assertDictEqual(self.upperlimit_kwargs, self.likelihood.upperlimit_kwargs)

    def test_upperlimit_flux(self):
        self.assertEqual(self.upperlimit_kwargs['flux'], self.likelihood.upperlimit_flux)

    def test_log_likelihood_y_value(self):
        expected = -3 * np.log(2 * np.pi * np.sqrt(2) ** 2) / 2
        self.assertAlmostEqual(expected, self.likelihood.log_likelihood_y(), places=12)

    def test_log_likelihood_upper_limit_exceed(self):
        self.assertEqual(-np.inf, self.likelihood.log_likelihood_upper_limit())

    def test_log_likelihood_upper_limit(self):
        new_upper_limit = 5
        self.likelihood.upperlimit_kwargs['flux'] = new_upper_limit
        expected = -3*np.log(new_upper_limit)
        self.assertEqual(expected, self.likelihood.log_likelihood_upper_limit())

    def test_log_likelihood_exceed(self):
        self.assertEqual(-np.inf, self.likelihood.log_likelihood())

    def test_log_likelihood(self):
        new_upper_limit = 5
        self.likelihood.upperlimit_kwargs['flux'] = new_upper_limit
        expected_y = -3 * np.log(2 * np.pi * np.sqrt(2) ** 2) / 2
        expected_upper_limit = -3*np.log(new_upper_limit)
        expected = expected_y + expected_upper_limit
        self.assertAlmostEqual(expected, self.likelihood.log_likelihood(), places=12)


class GRBGaussianLikelihoodTest(unittest.TestCase):

    def setUp(self):
        self.x = np.array([0, 1, 2])
        self.y = np.array([0, 1, 2])
        self.sigma = 1

        def func(x, param_1, param_2, **kwargs):
            return x

        self.function = func
        self.kwargs = dict(kwarg_1='test_kwarg')
        self.likelihood = likelihoods.GRBGaussianLikelihood(
            x=self.x, y=self.y, sigma=self.sigma, function=self.function, kwargs=self.kwargs)

    def tearDown(self):
        del self.x
        del self.y
        del self.sigma
        del self.function
        del self.kwargs
        del self.likelihood


class PoissonLikelihoodTest(unittest.TestCase):

    def setUp(self):
        self.time = np.array([1, 2, 3])
        self.counts = np.array([1, 2, 3])

        def func(x, param_1, param_2, **kwargs):
            return x

        self.function = func
        self.dt = 3
        self.kwargs = dict(dt=self.dt)
        self.integrated_rate_function = True
        self.likelihood = likelihoods.PoissonLikelihood(
            time=self.time, counts=self.counts, function=self.function,
            integrated_rate_function=self.integrated_rate_function, dt=self.dt, kwargs=self.kwargs)

    def tearDown(self):
        del self.time
        del self.counts
        del self.function
        del self.dt
        del self.kwargs
        del self.integrated_rate_function
        del self.likelihood

    def test_set_time(self):
        self.assertTrue(np.array_equal(self.time, self.likelihood.time))

    def test_counts(self):
        self.assertTrue(np.array_equal(self.counts, self.likelihood.counts))

    def test_dt(self):
        self.assertEqual(self.dt, self.likelihood.dt)

    def test_dt_no_dt_given(self):
        self.likelihood.dt = None
        expected = self.time[1] - self.time[0]
        self.assertEqual(expected, self.likelihood.dt)

    def test_background_rate(self):
        self.assertEqual(0, self.likelihood.background_rate)

    def test_noise_log_likelihood(self):
        with mock.patch("redback.likelihoods.PoissonLikelihood._poisson_log_likelihood") as m:
            expected = 0
            m.return_value = expected
            actual = self.likelihood.noise_log_likelihood()
            self.assertEqual(expected, actual)
            m.assert_called_with(rate=0)

    def test_log_likelihood_integrated_rate_function(self):
        with mock.patch("redback.likelihoods.PoissonLikelihood._poisson_log_likelihood") as m:
            expected = 0
            m.return_value = expected
            actual = self.likelihood.log_likelihood()
            self.assertEqual(expected, actual)
            self.assertTrue(np.array_equal(np.array([1, 2, 3]), m.call_args[1]['rate']))

    def test_log_likelihood_not_integrated_rate_function(self):
        self.likelihood.integrated_rate_function = False
        with mock.patch("redback.likelihoods.PoissonLikelihood._poisson_log_likelihood") as m:
            expected = 0
            m.return_value = expected
            actual = self.likelihood.log_likelihood()
            self.assertEqual(expected, actual)
            self.assertTrue(np.array_equal(np.array([3, 6, 9]), m.call_args[1]['rate']))

    def test_log_likelihood_value(self):
        expected = -6 + np.log(9)
        actual = self.likelihood.log_likelihood()
        self.assertEqual(expected, actual)

class MaximumLikelihoodTest(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0, 10, 50)

        def func(x, m, c, **kwargs):
            return m*x + c

        self.m = 2
        self.c = 3
        ytrue = func(self.x, self.m, self.c)
        self.sigma = 0.2
        noise = np.random.normal(0, self.sigma, len(self.x))
        self.yobs = ytrue + noise
        self.function = func
        self.kwargs = dict(kwarg_1='test_kwarg')

        priors = bilby.core.prior.PriorDict()
        priors['m'] = bilby.core.prior.Uniform(minimum=0, maximum=10, name='m')
        priors['c'] = bilby.core.prior.Uniform(minimum=0, maximum=10, name='c')
        fid = priors.sample()

        self.likelihood = likelihoods.GaussianLikelihood(
            x=self.x, y=self.yobs, sigma=self.sigma, function=self.function, kwargs=self.kwargs, priors=priors,
            fiducial_parameters=fid)

    def tearDown(self):
        del self.x
        del self.yobs
        del self.sigma
        del self.function
        del self.kwargs
        del self.m
        del self.c
        del self.likelihood

    def test_maximum_likelihood(self):
        with self.assertWarnsRegex(FutureWarning, "fit_method='mle'"):
            maxl_parameters = self.likelihood.find_maximum_likelihood_parameters()
        self.assertAlmostEqual(maxl_parameters['m'], self.m, places=0)
        self.assertAlmostEqual(maxl_parameters['c'], self.c, places=0)

class GaussianLikelihoodWithUpperLimitsTest(unittest.TestCase):
    """Test GaussianLikelihoodWithUpperLimits class"""

    def setUp(self):
        self.x = np.array([0, 1, 2, 3, 4])
        self.y = np.array([0.5, 1.2, 2.1, 3.5, 4.8])
        self.sigma = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        self.detections = np.array([True, True, True, False, False])
        self.upper_limit_sigma = 2.0

        def func(x, param_1, **kwargs):
            return x * param_1

        self.function = func
        self.kwargs = {}
        self.likelihood = likelihoods.GaussianLikelihoodWithUpperLimits(
            x=self.x, y=self.y, sigma=self.sigma, function=self.function,
            detections=self.detections, upper_limit_sigma=self.upper_limit_sigma,
            kwargs=self.kwargs)

    def test_initialization(self):
        """Test basic initialization"""
        self.assertEqual(len(self.likelihood.x), 5)
        self.assertTrue(hasattr(self.likelihood, 'detections'))
        self.assertEqual(self.likelihood.upper_limit_sigma, 2.0)

    def test_detections_setter_validation(self):
        """Test that detections setter validates length"""
        with self.assertRaises(ValueError):
            self.likelihood.detections = np.array([True, False])  # Wrong length

    def test_upper_limit_sigma_setter_scalar(self):
        """Test upper_limit_sigma setter with scalar"""
        self.likelihood.upper_limit_sigma = 3.0
        result = self.likelihood.get_upper_limit_sigma_values()
        np.testing.assert_array_equal(result, np.array([3.0, 3.0]))

    def test_upper_limit_sigma_setter_array(self):
        """Test upper_limit_sigma setter with array"""
        self.likelihood.upper_limit_sigma = np.array([2.0, 3.0])
        result = self.likelihood.get_upper_limit_sigma_values()
        np.testing.assert_array_equal(result, np.array([2.0, 3.0]))

    def test_upper_limit_sigma_wrong_length(self):
        """Test upper_limit_sigma with wrong length raises error"""
        with self.assertRaises(ValueError):
            self.likelihood.upper_limit_sigma = np.array([1.0, 2.0, 3.0])

    def test_nonfinite_upper_limit_rejected(self):
        """NaN and infinite upper-limit values cannot define a likelihood CDF."""
        for invalid_value in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid_value=invalid_value):
                y_with_invalid_limit = self.y.copy()
                y_with_invalid_limit[-1] = invalid_value
                with self.assertRaisesRegex(ValueError, 'upper limit.*non-finite|non-finite.*upper limit'):
                    likelihoods.GaussianLikelihoodWithUpperLimits(
                        x=self.x, y=y_with_invalid_limit, sigma=self.sigma,
                        function=self.function, detections=self.detections,
                        upper_limit_sigma=self.upper_limit_sigma, kwargs=self.kwargs)

    def test_upper_limit_sigma_rejects_nonfinite_or_nonpositive_values(self):
        invalid_values = (
            0.0, -1.0, np.nan, np.inf, -np.inf,
            np.array([2.0, 0.0]), np.array([2.0, -1.0]),
            np.array([2.0, np.nan]), np.array([2.0, np.inf]),
        )
        for invalid_value in invalid_values:
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaisesRegex(ValueError, 'finite, positive'):
                    self.likelihood.upper_limit_sigma = invalid_value

    def test_nonfinite_measurement_errors_are_ignored_for_upper_limits(self):
        """Upper-limit uncertainty comes from the limit and upper_limit_sigma."""
        sigma = self.sigma.copy()
        sigma[~self.detections] = [np.nan, np.inf]
        likelihood = likelihoods.GaussianLikelihoodWithUpperLimits(
            x=self.x, y=self.y, sigma=sigma, function=self.function,
            detections=self.detections, upper_limit_sigma=self.upper_limit_sigma,
            kwargs=self.kwargs)
        control_sigma = self.sigma.copy()
        control_sigma[~self.detections] = 1.0
        control = likelihoods.GaussianLikelihoodWithUpperLimits(
            x=self.x, y=self.y, sigma=control_sigma, function=self.function,
            detections=self.detections, upper_limit_sigma=self.upper_limit_sigma,
            kwargs=self.kwargs)

        log_likelihood = likelihood.log_likelihood({'param_1': 1.0})
        control_log_likelihood = control.log_likelihood({'param_1': 1.0})
        noise_log_likelihood = likelihood.noise_log_likelihood()
        control_noise_log_likelihood = control.noise_log_likelihood()
        self.assertTrue(np.isfinite(log_likelihood))
        self.assertTrue(np.isfinite(noise_log_likelihood))
        self.assertAlmostEqual(log_likelihood, control_log_likelihood)
        self.assertAlmostEqual(noise_log_likelihood, control_noise_log_likelihood)

    def test_data_mode_validation(self):
        """Test that data_mode setter validates allowed values"""
        self.likelihood.data_mode = 'flux_density'
        self.assertEqual(self.likelihood.data_mode, 'flux_density')
        self.likelihood.data_mode = 'luminosity'
        self.assertEqual(self.likelihood.data_mode, 'luminosity')
        self.likelihood.data_mode = 'mag'
        self.assertEqual(self.likelihood.data_mode, 'magnitude')
        with self.assertRaises(ValueError):
            self.likelihood.data_mode = 'invalid_mode'

    def test_magnitude_upper_limit_uncertainty_uses_sigma_level(self):
        """Magnitude upper-limit likelihood should depend on upper_limit_sigma."""
        self.likelihood.data_mode = 'magnitude'
        model = self.y.copy()
        model[self.likelihood.upper_limits] = self.y[self.likelihood.upper_limits] + 0.2

        self.likelihood.upper_limit_sigma = 3.0
        log_l_3sigma = self.likelihood._upper_limit_log_likelihood(
            observed=self.y, model=model)

        self.likelihood.upper_limit_sigma = 5.0
        log_l_5sigma = self.likelihood._upper_limit_log_likelihood(
            observed=self.y, model=model)

        self.assertNotEqual(log_l_3sigma, log_l_5sigma)

    def test_magnitude_upper_limit_uncertainty_matches_sigma_conversion(self):
        """Magnitude limits use sigma_m = (2.5 / ln(10)) / upper_limit_sigma."""
        detections = np.array([True, False])
        likelihood = likelihoods.GaussianLikelihoodWithUpperLimits(
            x=np.array([0.0, 1.0]),
            y=np.array([20.0, 22.0]),
            sigma=np.array([0.1, 0.1]),
            function=self.function,
            detections=detections,
            upper_limit_sigma=5.0,
            data_mode='magnitude',
            kwargs=self.kwargs)
        model = np.array([20.0, 22.2])
        sigma_measurement = (2.5 / np.log(10.0)) / 5.0
        standardized = (22.0 - 22.2) / sigma_measurement
        expected = np.log(1.0 - likelihood._normal_cdf(standardized))

        result = likelihood._upper_limit_log_likelihood(
            observed=likelihood.y, model=model)

        self.assertAlmostEqual(result, expected)


class MixtureGaussianLikelihoodTest(unittest.TestCase):
    """Test MixtureGaussianLikelihood class for outlier detection"""

    def setUp(self):
        self.x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        # Add one outlier at index 5
        self.y = np.array([0.1, 1.0, 2.1, 2.9, 4.1, 15.0, 6.0, 7.1, 7.9, 9.0])
        self.sigma = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])

        def func(x, param_1, **kwargs):
            return x * param_1

        self.function = func
        self.kwargs = {}
        self.likelihood = likelihoods.MixtureGaussianLikelihood(
            x=self.x, y=self.y, sigma=self.sigma, function=self.function,
            kwargs=self.kwargs)

    def test_initialization(self):
        """Test that object can be instantiated"""
        self.assertEqual(len(self.likelihood.x), 10)
        # Test that p_in and p_out methods exist
        self.assertTrue(hasattr(self.likelihood, 'p_in'))
        self.assertTrue(hasattr(self.likelihood, 'p_out'))


class StudentTLikelihoodTest(unittest.TestCase):
    """Test StudentTLikelihood class for robust fitting with heavy-tailed noise"""

    def setUp(self):
        self.x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        self.y = np.array([0.1, 1.0, 2.0, 3.1, 15.0])  # last point is outlier
        self.sigma = 0.2

        def func(x, slope, **kwargs):
            return x * slope

        self.function = func
        self.likelihood = likelihoods.StudentTLikelihood(
            x=self.x, y=self.y, sigma=self.sigma, function=self.function)
        self.likelihood.parameters['slope'] = 1.0

    def test_default_nu(self):
        self.assertEqual(self.likelihood.parameters['nu'], 3.0)

    def test_log_likelihood_matches_scipy(self):
        from scipy import stats
        for nu in [1.0, 3.0, 30.0]:
            self.likelihood.parameters['nu'] = nu
            expected = np.sum(stats.t.logpdf(self.y - self.x, df=nu, scale=self.sigma))
            self.assertAlmostEqual(self.likelihood.log_likelihood(), expected, places=10)

    def test_log_likelihood_with_array_sigma(self):
        from scipy import stats
        sigma = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        lik = likelihoods.StudentTLikelihood(
            x=self.x, y=self.y, sigma=sigma, function=self.function)
        lik.parameters['slope'] = 1.0
        expected = np.sum(stats.t.logpdf(self.y - self.x, df=3.0, scale=sigma))
        self.assertAlmostEqual(lik.log_likelihood(), expected, places=10)

    def test_log_likelihood_accepts_parameters(self):
        ll_direct = self.likelihood.log_likelihood()
        self.likelihood.parameters['slope'] = 5.0
        ll_passed = self.likelihood.log_likelihood(parameters={'slope': 1.0})
        self.assertAlmostEqual(ll_direct, ll_passed)
        self.assertEqual(self.likelihood.parameters['slope'], 1.0)

    def test_nu_not_passed_to_model_function(self):
        """Models without **kwargs work, since nu is a likelihood parameter rather than a model parameter."""
        from scipy import stats

        def strict_func(x, slope):
            return x * slope

        lik = likelihoods.StudentTLikelihood(
            x=self.x, y=self.y, sigma=self.sigma, function=strict_func)
        ll = lik.log_likelihood(parameters={'slope': 1.0, 'nu': 5.0})
        self.assertEqual(lik.parameters['nu'], 5.0)
        expected = np.sum(stats.t.logpdf(self.y - self.x, df=5.0, scale=self.sigma))
        self.assertAlmostEqual(ll, expected, places=10)

    def test_approaches_gaussian_for_large_nu(self):
        y = np.array([0.1, 1.0, 2.0, 3.1, 3.9])  # no outlier
        student_t = likelihoods.StudentTLikelihood(
            x=self.x, y=y, sigma=self.sigma, function=self.function)
        student_t.parameters.update(slope=1.0, nu=1e8)
        gaussian = likelihoods.GaussianLikelihood(
            x=self.x, y=y, sigma=self.sigma, function=self.function)
        gaussian.parameters['slope'] = 1.0
        self.assertAlmostEqual(student_t.log_likelihood(), gaussian.log_likelihood(), places=5)

    def test_more_robust_to_outlier_than_gaussian(self):
        """The outlier costs much less log-likelihood under a Student-t than a Gaussian."""
        gaussian = likelihoods.GaussianLikelihood(
            x=self.x, y=self.y, sigma=self.sigma, function=self.function)
        gaussian.parameters['slope'] = 1.0
        self.assertGreater(self.likelihood.log_likelihood(), gaussian.log_likelihood())

    def test_non_positive_nu_returns_minus_inf(self):
        for nu in [0.0, -1.0]:
            self.likelihood.parameters['nu'] = nu
            self.assertEqual(self.likelihood.log_likelihood(), -np.inf)

    def test_noise_log_likelihood_is_constant_in_nu(self):
        """The noise log-likelihood is cached so the log-likelihood ratio is not biased when sampling nu."""
        from scipy import stats
        nll = self.likelihood.noise_log_likelihood()
        self.assertAlmostEqual(nll, np.sum(stats.t.logpdf(self.y, df=3.0, scale=self.sigma)), places=10)
        self.likelihood.parameters['nu'] = 10.0
        self.assertEqual(self.likelihood.noise_log_likelihood(), nll)
        self.likelihood.parameters['nu'] = 2.0
        ratio = self.likelihood.log_likelihood_ratio()
        self.assertAlmostEqual(ratio, self.likelihood.log_likelihood() - nll)

    def test_sampling_recovers_heavy_tails(self):
        """Sampling nu jointly with the model recovers heavy tails from Student-t noise."""
        rng = np.random.default_rng(1)
        x = np.linspace(0, 10, 40)
        y = 2 * x + 0.5 * rng.standard_t(2, size=len(x))
        lik = likelihoods.StudentTLikelihood(x=x, y=y, sigma=0.5, function=self.function)
        priors = bilby.core.prior.PriorDict(dict(
            slope=bilby.core.prior.Uniform(0, 5, 'slope'),
            nu=bilby.core.prior.LogUniform(0.5, 100, 'nu')))
        samples = priors.sample(20000)
        log_l = np.array([
            lik.log_likelihood_ratio({'slope': s, 'nu': n}) for s, n in zip(samples['slope'], samples['nu'])])
        weights = np.exp(log_l - log_l.max())
        weights /= weights.sum()
        nu_mean = np.sum(weights * samples['nu'])
        slope_mean = np.sum(weights * samples['slope'])
        self.assertLess(nu_mean, 10)
        self.assertAlmostEqual(slope_mean, 2.0, delta=0.1)


class GaussianLikelihoodWithFractionalNoiseTest(unittest.TestCase):
    """Test GaussianLikelihoodWithFractionalNoise class"""

    def setUp(self):
        self.x = np.array([0, 1, 2, 3, 4])
        self.y = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
        self.sigma_i = np.array([0.1, 0.2, 0.4, 0.8, 1.6])

        def func(x, param_1, **kwargs):
            return 2.0 ** x

        self.function = func
        self.kwargs = {}
        self.likelihood = likelihoods.GaussianLikelihoodWithFractionalNoise(
            x=self.x, y=self.y, sigma_i=self.sigma_i, function=self.function,
            kwargs=self.kwargs)

    def test_initialization_has_sigma_i(self):
        """Test that sigma_i is stored"""
        self.assertTrue(hasattr(self.likelihood, 'sigma_i'))
        np.testing.assert_array_equal(self.likelihood.sigma_i, self.sigma_i)


class GaussianLikelihoodWithSystematicNoiseTest(unittest.TestCase):
    """Test GaussianLikelihoodWithSystematicNoise class"""

    def setUp(self):
        self.x = np.array([0, 1, 2, 3, 4])
        self.y = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
        self.sigma_i = np.array([0.1, 0.1, 0.1, 0.1, 0.1])

        def func(x, param_1, **kwargs):
            return x + param_1

        self.function = func
        self.kwargs = {}
        self.likelihood = likelihoods.GaussianLikelihoodWithSystematicNoise(
            x=self.x, y=self.y, sigma_i=self.sigma_i, function=self.function,
            kwargs=self.kwargs)

    def test_initialization_has_sigma_i(self):
        """Test that sigma_i is stored"""
        self.assertTrue(hasattr(self.likelihood, 'sigma_i'))
        np.testing.assert_array_equal(self.likelihood.sigma_i, self.sigma_i)


class GaussianLikelihoodValidationTest(unittest.TestCase):
    """Test validation and error handling in likelihood classes"""

    def setUp(self):
        self.x = np.array([0, 1, 2])
        self.y = np.array([0, 1, 2])

        def func(x, param_1, **kwargs):
            return x * param_1

        self.function = func
        self.kwargs = {}

    def test_sigma_2d_wrong_shape(self):
        """Test that 2D sigma with wrong shape raises ValueError"""
        wrong_sigma = np.array([[1, 0], [0, 1]])  # 2x2 instead of 3x3
        with self.assertRaises(ValueError):
            likelihood = likelihoods.GaussianLikelihood(
                x=self.x, y=self.y, sigma=wrong_sigma, function=self.function,
                kwargs=self.kwargs)

    def test_model_output_property(self):
        """Test model_output property"""
        likelihood = likelihoods.GaussianLikelihood(
            x=self.x, y=self.y, sigma=1.0, function=self.function,
            kwargs=self.kwargs)
        
        # Set parameters
        likelihood.parameters = {'param_1': 2.0}
        model_output = likelihood.model_output
        expected = self.x * 2.0
        np.testing.assert_array_almost_equal(model_output, expected)


class MixtureGaussianLikelihoodExtendedTest(unittest.TestCase):
    """Extended tests for MixtureGaussianLikelihood covering untested methods."""

    def setUp(self):
        self.x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        self.y = np.array([0.1, 1.0, 2.0, 3.1, 15.0])  # last point is outlier
        self.sigma = 0.2

        def func(x, slope, **kwargs):
            return x * slope

        self.function = func
        self.likelihood = likelihoods.MixtureGaussianLikelihood(
            x=self.x, y=self.y, sigma=self.sigma, function=self.function)
        self.likelihood.parameters['slope'] = 1.0

    def test_log_likelihood_finite(self):
        ll = self.likelihood.log_likelihood()
        self.assertFalse(np.isnan(ll))
        self.assertFalse(np.isposinf(ll))

    def test_log_likelihood_is_scalar(self):
        ll = self.likelihood.log_likelihood()
        self.assertIsInstance(float(ll), float)

    def test_p_in_positive(self):
        r = np.array([0.0, 0.1, -0.1])
        p = self.likelihood.p_in(r)
        self.assertTrue(np.all(p > 0))

    def test_p_out_positive(self):
        r = np.array([0.0, 5.0, -5.0])
        p = self.likelihood.p_out(r)
        self.assertTrue(np.all(p > 0))

    def test_p_in_peaks_at_zero(self):
        """p_in is maximised when residual is zero."""
        p0 = self.likelihood.p_in(np.array([0.0]))[0]
        p1 = self.likelihood.p_in(np.array([1.0]))[0]
        self.assertGreater(p0, p1)

    def test_calculate_outlier_posteriors_shape(self):
        model_pred = self.x * 1.0
        posteriors = self.likelihood.calculate_outlier_posteriors(model_pred)
        self.assertEqual(len(posteriors), len(self.x))

    def test_calculate_outlier_posteriors_range(self):
        """Posterior probabilities are in [0, 1]."""
        model_pred = self.x * 1.0
        posteriors = self.likelihood.calculate_outlier_posteriors(model_pred)
        self.assertTrue(np.all(posteriors >= 0.0))
        self.assertTrue(np.all(posteriors <= 1.0))

    def test_calculate_outlier_posteriors_detects_outlier(self):
        """The clear outlier (last point) should have a higher outlier probability."""
        model_pred = self.x * 1.0
        posteriors = self.likelihood.calculate_outlier_posteriors(model_pred)
        self.assertGreater(posteriors[-1], posteriors[0])

    def test_default_alpha_in_parameters(self):
        self.assertIn('alpha', self.likelihood.parameters)

    def test_default_sigma_out_scalar_sigma(self):
        """When sigma is a scalar, sigma_out defaults to sigma * 10."""
        self.assertAlmostEqual(
            self.likelihood.parameters['sigma_out'], self.sigma * 10, places=10)

    def test_default_sigma_out_non_scalar_sigma(self):
        """When sigma is an array, sigma_out defaults to 10.0."""
        arr_sigma = np.full(5, 0.2)
        lik = likelihoods.MixtureGaussianLikelihood(
            x=self.x, y=self.y, sigma=arr_sigma, function=self.function)
        self.assertAlmostEqual(lik.parameters['sigma_out'], 10.0)

    def test_log_likelihood_sensitive_to_slope(self):
        """Likelihood is not flat: different slopes give different values."""
        self.likelihood.parameters['slope'] = 1.0
        ll1 = self.likelihood.log_likelihood()
        self.likelihood.parameters['slope'] = 100.0
        ll2 = self.likelihood.log_likelihood()
        self.assertNotAlmostEqual(ll1, ll2, places=3)


class GaussianLikelihoodWithUpperLimitsSummaryTest(unittest.TestCase):
    """Tests for the summary() method on GaussianLikelihoodWithUpperLimits."""

    def setUp(self):
        self.x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.y = np.array([10.0, 20.0, 5.0, 8.0, 15.0])
        self.sigma = np.array([1.0, 2.0, 0.5, 0.8, 1.5])
        detections = np.array([1, 1, 0, 1, 0])  # two upper limits

        def func(x, amp, **kwargs):
            return x * amp

        self.likelihood = likelihoods.GaussianLikelihoodWithUpperLimits(
            x=self.x, y=self.y, sigma=self.sigma, function=func,
            detections=detections, upper_limit_sigma=3.0, data_mode='flux')

    def test_summary_returns_dict(self):
        s = self.likelihood.summary()
        self.assertIsInstance(s, dict)

    def test_summary_total_data_points(self):
        s = self.likelihood.summary()
        self.assertEqual(s['total_data_points'], 5)

    def test_summary_detections_count(self):
        s = self.likelihood.summary()
        self.assertEqual(s['detections'], 3)

    def test_summary_upper_limits_count(self):
        s = self.likelihood.summary()
        self.assertEqual(s['upper_limits'], 2)

    def test_summary_data_mode(self):
        s = self.likelihood.summary()
        self.assertEqual(s['data_mode'], 'flux')

    def test_summary_includes_sigma_levels_when_limits_present(self):
        s = self.likelihood.summary()
        self.assertIsNotNone(s['upper_limit_sigma_levels'])

    def test_summary_no_sigma_levels_when_no_limits(self):
        """When all points are detections, sigma_levels entry is None."""
        detections_all = np.ones(5, dtype=bool)

        def func(x, amp, **kwargs):
            return x * amp

        lik = likelihoods.GaussianLikelihoodWithUpperLimits(
            x=self.x, y=self.y, sigma=self.sigma, function=func,
            detections=detections_all)
        s = lik.summary()
        self.assertIsNone(s['upper_limit_sigma_levels'])


class PoissonLikelihoodBackgroundTest(unittest.TestCase):

    def test_background_only_model_equals_noise_model(self):
        time = np.arange(6.)
        dt = np.array([0.1, 1., 0.1, 1., 0.1, 1.])
        counts = np.array([10, 98, 11, 103, 9, 100])

        def no_source(time, **kwargs):
            return np.zeros(len(time))

        for integrated in [True, False]:
            likelihood = redback.likelihoods.PoissonLikelihood(
                time=time, counts=counts, function=no_source, dt=dt, integrated_rate_function=integrated)
            value = likelihood.log_likelihood(dict(background_rate=100.))
            self.assertAlmostEqual(value, likelihood.noise_log_likelihood())
            self.assertGreater(value, likelihood.log_likelihood(dict(background_rate=50.)))

    def test_unit_dt_unchanged(self):
        time = np.arange(6.)
        counts = np.array([15, 25, 35, 30, 20, 15])
        source = np.array([5., 15., 25., 20., 10., 5.])

        def constant_source(time, **kwargs):
            return source * kwargs.get('dt', 1.)

        def rate_source(time, **kwargs):
            return source

        for dt in [1.0, np.ones(len(time))]:
            for integrated, func in [(True, constant_source), (False, rate_source)]:
                likelihood = redback.likelihoods.PoissonLikelihood(
                    time=time, counts=counts, function=func, dt=dt, integrated_rate_function=integrated)
                value = likelihood.log_likelihood(dict(background_rate=10.))
                expected = likelihood._poisson_log_likelihood(rate=source + 10.)
                self.assertAlmostEqual(value, expected)


if __name__ == '__main__':
    unittest.main()
