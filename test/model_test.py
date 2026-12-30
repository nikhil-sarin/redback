import unittest
import os
from os import listdir
from os.path import dirname
from unittest import mock
from unittest.mock import patch, MagicMock

import astropy.units as uu
from collections import namedtuple
from scipy.interpolate import interp1d
import bilby
import numpy as np
try:
    import pytest
    PYTEST_AVAILABLE = True
except ImportError:
    PYTEST_AVAILABLE = False
    # Create a mock pytest module with mark.ci decorator
    class MockMark:
        @staticmethod
        def ci(func):
            return func

    class MockPytest:
        mark = MockMark()

        @staticmethod
        def fixture(func):
            return func

    pytest = MockPytest()
import astropy.units as uu
from redback.photosphere import TemperatureFloor
from redback.transient_models.supernova_models import arnett_with_features, csm_interaction_bolometric, csm_nickel_bolometric
import requests


def _network_available():
    """Check if network access is available for sncosmo filter data."""
    try:
        response = requests.get("https://www.google.com/", timeout=5)
        return response.status_code != 403
    except Exception:
        return False


import redback.model_library
from redback.transient_models.supernova_models import sncosmo_models
from redback.utils import nu_to_lambda

_dirname = dirname(__file__)


class TestSapirWaxmanArnettDispatch(unittest.TestCase):

    def test_flux_and_magnitude_match_bolometric_photosphere_sed_composition(self):
        from astropy.cosmology import Planck18
        from redback import sed
        from redback.utils import get_optimal_time_array, lambda_to_nu
        from redback.transient_models import supernova_models as sn
        p = dict(v_shock=1e4, m_env=.1, mej=3., f_rho=1., f_nickel=.05,
                 radius=5., kappa=.1, kappa_gamma=.03, temperature_floor=5000.)
        time = np.array([.5, 1., 2., 5., 10., 20.])
        redshift = .1
        distance = Planck18.luminosity_distance(redshift).cgs.value
        for mode in ('flux_density', 'magnitude'):
            source_time = time / (1 + redshift) if mode == 'flux_density' else get_optimal_time_array(.1, 3000., 300)
            luminosity = sn.shockcooling_sapirwaxman_and_arnett_bolometric(source_time, **p)
            photo = TemperatureFloor(time=source_time, luminosity=luminosity,
                                     vej=p['v_shock'], temperature_floor=p['temperature_floor'])
            wavelength = np.geomspace(100., 60000., 100)
            frequency = 5e14 * (1 + redshift) if mode == 'flux_density' else lambda_to_nu(wavelength)[:, None] * (1 + redshift)
            blackbody = sed.Blackbody(temperature=photo.photosphere_temperature,
                                     r_photosphere=photo.r_photosphere,
                                     frequency=frequency, luminosity_distance=distance)
            if mode == 'flux_density':
                expected = blackbody.flux_density.to(uu.mJy).value * (1 + redshift)
            else:
                spectra = sed.flux_density_to_spectrum(blackbody.flux_density.T, redshift, wavelength)
                expected = sed.get_correct_output_format_from_spectra(
                    time, source_time * (1 + redshift), spectra, wavelength,
                    output_format='magnitude', bands='ztfr')
            actual = sn.shockcooling_sapirwaxman_and_arnett(
                time, redshift=redshift, **p, output_format=mode, frequency=5e14, bands='ztfr')
            morag = sn.shockcooling_morag_and_arnett(
                time, redshift=redshift, **p, output_format=mode, frequency=5e14, bands='ztfr')
            np.testing.assert_allclose(actual, expected, rtol=1e-12)
            self.assertFalse(np.allclose(actual, morag, rtol=1e-3, atol=0.))

    def test_photometry_uses_sum_of_sapir_waxman_and_nickel(self):
        from redback.transient_models import supernova_models as sn
        from redback.transient_models.shock_powered_models import (
            shockcooling_sapirandwaxman_bolometric,
        )

        parameters = dict(v_shock=1e4, m_env=0.1, mej=3.0, f_rho=1.0,
                          f_nickel=0.05, radius=5.0, kappa=0.1,
                          kappa_gamma=0.03, temperature_floor=5000.0)
        time = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
        for output_format in ('flux_density', 'spectra'):
            with self.subTest(output_format=output_format):
                with patch.object(sn.photosphere, 'TemperatureFloor',
                                  wraps=TemperatureFloor) as photo:
                    sn.shockcooling_sapirwaxman_and_arnett(
                        time, redshift=0.1, output_format=output_format,
                        frequency=5e14, **parameters)
                source_time = photo.call_args.kwargs['time']
                expected = shockcooling_sapirandwaxman_bolometric(
                    source_time, v_shock=1e4, m_env=0.1, f_rho_m=3.0,
                    radius=5.0, kappa=0.1)
                expected += sn.arnett_bolometric(
                    source_time, f_nickel=0.05, mej=3.0, vej=1e4,
                    kappa=0.1, kappa_gamma=0.03)
                np.testing.assert_allclose(
                    photo.call_args.kwargs['luminosity'], expected, rtol=1e-12)
                if output_format == 'flux_density':
                    np.testing.assert_allclose(source_time, time / 1.1)


class TestPhysicsCorrections(unittest.TestCase):

    def test_afterglow_spreading_converges_with_angular_resolution(self):
        from redback.transient_models.afterglow_models import tophat_redback
        kwargs = dict(redshift=.1, thv=0., loge0=50., thc=.05, logn0=0.,
                      p=2.9, logepse=-1., logepsb=-2., g0=60., xiN=.1,
                      output_format='flux_density', frequency=2e17)
        time = np.array([1., 10., 30.])
        coarse = tophat_redback(time, res=50, **kwargs)
        fine = tophat_redback(time, res=100, **kwargs)
        np.testing.assert_allclose(coarse, fine, rtol=.005, atol=0)

    def test_afterglow_helper_requires_positive_opening_angle(self):
        import inspect
        from redback.transient_models.afterglow_models.base_models import calc_afterglow_step1_numba
        function = getattr(calc_afterglow_step1_numba, 'py_func', calc_afterglow_step1_numba)
        signature = inspect.signature(function)
        self.assertIs(signature.parameters['thj'].default, inspect.Parameter.empty)
        self.assertIs(signature.parameters['legacy_numerics'].default, False)
        with self.assertRaisesRegex(ValueError, 'thj must be positive'):
            function(np.ones(2), *([None] * 16), thj=0.)

    def test_magnetar_default_tolerance_converges(self):
        from redback.transient_models.supernova_models import general_magnetar_driven_supernova
        time = np.geomspace(.1, 300., 30)
        for l0, tau, mass in ((1e43, 1e3, 17.), (1e45, 1e6, 5.), (1e47, 1e4, 1.)):
            kwargs = dict(redshift=.1, mej=mass, E_sn=1e51, kappa=.1,
                          l0=l0, tau_sd=tau, nn=3., kappa_gamma=.1,
                          f_nickel=.01, temperature_floor=4000.,
                          frequency=5e14, output_format='flux_density')
            flux = general_magnetar_driven_supernova(time, **kwargs)
            reference = general_magnetar_driven_supernova(time, dynamics_rtol=1e-10, **kwargs)
            self.assertLess(np.max(np.abs(2.5 * np.log10(flux / reference))), .005)

    def test_magnetar_band_magnitudes_meet_numerical_budget_without_retry(self):
        from scipy.integrate import solve_ivp
        from redback.transient_models.supernova_models import general_magnetar_driven_supernova
        # A short-lived, energetic engine from a deterministic constrained-prior
        # sweep; this is more demanding than the fiducial engine above.
        parameters = dict(
            redshift=1.1614116929726537, l0=1.6685023646374765e47,
            tau_sd=137.79151425589083, nn=3.179861618145081,
            f_nickel=.0010018635666449486, mej=.33224622464612324,
            E_sn=1.3628705680680271e51, kappa=.15033415494733365,
            kappa_gamma=1319.4907870428228, temperature_floor=16637.664002556467)
        bands = np.repeat(['ztfg', 'ztfr', 'ztfi'], 40)
        epochs = np.tile(np.geomspace(.1, 300., 40), 3)
        reference = general_magnetar_driven_supernova(
            epochs, **parameters, output_format='magnitude', bands=bands, dynamics_rtol=1e-10)
        with patch('redback.transient_models.magnetar_driven_ejecta_models.solve_ivp',
                   wraps=solve_ivp) as solver:
            result = general_magnetar_driven_supernova(
                epochs, **parameters, output_format='magnitude', bands=bands)
        self.assertEqual(solver.call_count, 1)
        self.assertEqual(solver.call_args.kwargs['rtol'], 3e-8)
        reference = np.asarray(reference).reshape(3, -1)
        result = np.asarray(result).reshape(3, -1)
        mask = reference < reference.min(axis=1)[:, None] + 7.5
        self.assertLess(np.max(np.abs((result - reference)[mask])), .005)

    def test_piro_photosphere_has_optical_depth_two_thirds(self):
        from redback.transient_models.shock_powered_models import _shock_cooling
        from redback import constants as c
        for delta in (1., 1.00000001, 1.1, 1.5):
            mass, energy, n = .01 * c.solar_mass, 1e49, 10.
            K = (n - 3) * (3 - delta) / (4 * np.pi * (n - delta))
            vt = np.sqrt((n - 5) * (5 - delta) / ((n - 3) * (3 - delta)) * 2 * energy / mass)
            tph = np.sqrt(3 * .2 * K * mass / (2 * (n - 1) * vt ** 2))
            time = tph * np.array([.1, .99, 1., 1.01, 2.])
            result = _shock_cooling(time, .01, 3e12, energy, delta=delta)
            x = result.r_photosphere / (vt * time)
            # Integrate the broken power-law density from the returned radius
            # to infinity, independently of the photosphere inversion.
            column = np.empty_like(x)
            outer = x >= 1
            column[outer] = x[outer] ** (1 - n) / (n - 1)
            inner = (-np.log(x[~outer]) if delta == 1 else
                     np.expm1((1 - delta) * np.log(x[~outer])) / (delta - 1))
            column[~outer] = inner + 1 / (n - 1)
            tau = .2 * K * mass / (vt * time) ** 2 * column
            np.testing.assert_allclose(tau, 2 / 3, rtol=1e-12)
            transition = _shock_cooling(tph * np.array([1 - 1e-8, 1., 1 + 1e-8]),
                                        .01, 3e12, energy, delta=delta)
            np.testing.assert_allclose(transition.r_photosphere, vt * tph, rtol=2e-8)
        time = np.geomspace(1e3, 1e6, 50)
        limit = _shock_cooling(time, .01, 3e12, 1e49, delta=1.)
        near_limit = _shock_cooling(time, .01, 3e12, 1e49, delta=1. + 1e-8)
        np.testing.assert_allclose(near_limit.r_photosphere, limit.r_photosphere, rtol=1e-5)

    def test_extinguished_shock_cooling_is_dark_without_invalid_temperature(self):
        from redback.transient_models.shock_powered_models import _shock_cooling, shock_cooling
        with np.errstate(invalid='raise', divide='raise'):
            result = _shock_cooling(np.array([30., 100.]) * 86400,
                                    .001, 3e12, 1e49, delta=1.)
            flux = shock_cooling(np.array([30., 100.]), redshift=.01,
                                 log10_mass=-3., log10_radius=np.log10(3e12),
                                 log10_energy=49., delta=1.,
                                 output_format='flux_density', frequency=5e14)
            spectra = shock_cooling(np.array([30.]), redshift=.01,
                                    log10_mass=-3., log10_radius=np.log10(3e12),
                                    log10_energy=49., delta=1., output_format='spectra')
        np.testing.assert_array_equal(result.lbol, 0.)
        np.testing.assert_array_equal(result.temperature, 0.)
        np.testing.assert_array_equal(flux, 0.)
        self.assertTrue(np.all(np.isfinite(spectra.spectra)))
        np.testing.assert_array_equal(spectra.spectra[-1].value, 0.)

    def test_mergernova_trapping_uses_cgs(self):
        from redback.transient_models.magnetar_driven_ejecta_models import _general_metzger_magnetar_driven_kilonova_model
        from redback import constants as c
        time = np.geomspace(.01, 1e6, 2000)
        result = _general_metzger_magnetar_driven_kilonova_model(
            time, .05, .2, 3., 1., np.full_like(time, 1e42), True,
            kappa_gamma=.1, pair_cascade_switch=False, neutron_precursor_switch=False)
        A = 3 * .1 * .05 * c.solar_mass / (4 * np.pi * (.2 * c.speed_of_light) ** 2)
        np.testing.assert_allclose(result.thermalisation_efficiency,
                                   -np.expm1(-A / time ** 2), rtol=1e-12)
        self.assertTrue(np.all(np.isfinite(result.temperature)))
        self.assertGreater(np.sqrt(A) / c.day_to_s, 2.)
        self.assertAlmostEqual(np.sqrt(A) / c.day_to_s, 2.97, delta=.02)

    def test_metzger_grid_is_epoch_independent_and_converged(self):
        from redback.transient_models.kilonova_models import metzger_kilonova_model
        time = np.geomspace(.1, 60., 30)
        for mass, velocity, opacity in ((.01, .2, 1.), (.05, .1, 10.)):
            kwargs = dict(redshift=.01, mej=mass, vej=velocity, beta=3., kappa=opacity,
                          output_format='flux_density', frequency=5e14)
            flux = metzger_kilonova_model(time, **kwargs)
            reference = metzger_kilonova_model(time, dense_resolution=16000, **kwargs)
            self.assertLess(np.max(np.abs(2.5 * np.log10(flux / reference))), .004)
            subset = metzger_kilonova_model(time[::3], **kwargs)
            np.testing.assert_array_equal(subset, flux[::3])

    def test_cooling_envelope_against_independent_energy_integration(self):
        from scipy.integrate import solve_ivp
        from redback.transient_models.tde_models import _cooling_envelope
        from redback import constants as c
        for alpha, eta, beta in ((1., .1, 1.), (.1, .001, 1.), (.3, .01, 1.)):
            result = _cooling_envelope(2., 1., eta, alpha, beta)
            m0, r0 = result.envelope_mass[0], result.envelope_radius[0]
            e0 = 2 * c.graviational_constant * 2e6 * m0 / (5 * r0) * 2e-7
            tfb = result.tfb
            def rhs(u, y):
                mass, energy = m0 * y[0], e0 * y[1]
                radius = r0 * y[0] / y[1]
                tacc = 2.2e-17 * 10 / (3 * alpha) * radius ** 2 / np.sqrt(
                    c.graviational_constant * 2e6 * result.rcirc) / .3 ** 2
                accretion = mass / tacc
                return [tfb * (.8 * c.solar_mass / (3 * tfb) * u ** (-5 / 3) - accretion) / m0,
                        tfb * (2.8e4 - eta * c.speed_of_light ** 2 * accretion * 1e-40) / e0]
            reference = solve_ivp(rhs, (1., result.time_temp[-1] / tfb), [1., 1.],
                                  method='BDF', rtol=1e-12, atol=1e-14,
                                  t_eval=result.time_temp / tfb)
            self.assertTrue(reference.success)
            np.testing.assert_allclose(result.envelope_mass, m0 * reference.y[0], rtol=2e-5)
            np.testing.assert_allclose(result.envelope_radius, r0 * reference.y[0] / reference.y[1], rtol=2e-5)
            self.assertTrue(np.all(np.isfinite(result.photosphere_temperature)))
            self.assertTrue(np.all(result.photosphere_radius > 0))

    def test_cooling_envelope_later_downcrossing_is_not_discarded(self):
        from redback.transient_models.tde_models import _cooling_envelope
        threshold = .5 / (.025 * (1e5) ** (1 / 3))
        below = _cooling_envelope(.1, 1., 1e-3, 1e-3, threshold * .9999)
        above = _cooling_envelope(.1, 1., 1e-3, 1e-3, threshold * 1.0001)
        self.assertLess(below.envelope_radius[0], below.rcirc / 2)
        self.assertGreater(np.max(below.envelope_radius), below.rcirc / 2)
        self.assertAlmostEqual(below.envelope_radius[-1] / below.rcirc, .5, places=8)
        self.assertLess(abs(below.termination_time / above.termination_time - 1), .001)

    def test_cooling_envelope_rise_wrapper_does_not_extrapolate_negative_flux(self):
        from redback.transient_models.tde_models import gaussianrise_cooling_envelope
        flux = gaussianrise_cooling_envelope(
            np.array([1e8]), redshift=.01, peak_time=10., sigma_t=5.,
            mbh_6=2., stellar_mass=1., eta=.001, alpha=.1, beta=1.,
            frequency=5e14, output_format='flux_density')
        np.testing.assert_array_equal(flux, 0.)


class TestComponentKilonovaTimeCoverage(unittest.TestCase):
    def test_early_and_late_epochs_are_integrated_in_both_output_modes(self):
        from redback.transient_models import kilonova_models as kn
        p = dict(redshift=.1, mej_1=.02, vej_1=.2, kappa_1=1., temperature_floor_1=2000.,
                 mej_2=.04, vej_2=.1, kappa_2=10., temperature_floor_2=1000.)
        for model in (kn.two_component_kilonova_model, kn.three_component_kilonova_model):
            options = {} if model is kn.two_component_kilonova_model else dict(
                mej_3=.01, vej_3=.15, kappa_3=3., temperature_floor_3=1500.)
            for seconds in (np.array([1e-3, 2e-3]), np.array([7e6, 1e7, 1.4e7]),
                            np.array([1e-3, 1., 7e6, 1e7, 1.4e7])):
                time = seconds * (1 + p['redshift']) / 86400
                for mode in ('flux_density', 'magnitude'):
                    with self.subTest(model=model.__name__, mode=mode, seconds=seconds):
                        kwargs = dict(**p, **options, output_format=mode, frequency=5e14, bands='ztfr')
                        with patch.object(kn, '_one_component_kilonova_model',
                                          wraps=kn._one_component_kilonova_model) as component:
                            result = model(time, **kwargs)
                        grid = component.call_args.args[0]
                        self.assertLess(grid.min(), seconds.min())
                        self.assertGreater(grid.max(), seconds.max())
                        for epoch in seconds:
                            self.assertTrue(np.any(np.isclose(grid, epoch, rtol=1e-14, atol=0.)))
                        self.assertTrue(np.all(np.isfinite(result)))
                        self.assertGreater(np.ptp(result), 0.01 * np.max(np.abs(result)))
                        reference = model(time, dense_resolution=4000, **kwargs)
                        if mode == 'flux_density':
                            self.assertTrue(np.all(result > 0))
                            np.testing.assert_allclose(result, reference, rtol=.005, atol=0.)
                        else:
                            np.testing.assert_allclose(result, reference, rtol=0., atol=.005)


class TestCoolingEnvelopeFailureSemantics(unittest.TestCase):
    def test_optically_thin_initial_state_raises_applicability_error(self):
        from redback.transient_models.tde_models import _cooling_envelope
        with self.assertRaisesRegex(ValueError, 'photosphere approximation requires an initially optically thick'):
            _cooling_envelope(2., 1., .03, .1, 1., f_debris=1e-6)

    def test_failed_radau_retries_once_from_initial_state(self):
        from scipy.integrate import solve_ivp
        from redback.transient_models.tde_models import _cooling_envelope
        failed = MagicMock(success=False, message='deliberate failed step')
        calls = []
        def solver(*args, **kwargs):
            calls.append((args, kwargs))
            return failed if len(calls) == 1 else solve_ivp(*args, **kwargs)
        reference = _cooling_envelope(2., 1., .03, .1, 1., envelope_rtol=1e-10,
                                      envelope_atol=1e-12)
        with patch('redback.transient_models.tde_models.solve_ivp', side_effect=solver):
            result = _cooling_envelope(2., 1., .03, .1, 1.)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][1:], calls[1][0][1:])
        self.assertLess(calls[1][1]['rtol'], calls[0][1]['rtol'])
        self.assertLessEqual(calls[1][1]['first_step'], 1e-6)
        np.testing.assert_allclose(result.photosphere_radius, reference.photosphere_radius, rtol=1e-6)

    def test_failed_retry_remains_a_numerical_error(self):
        from redback.transient_models.tde_models import _cooling_envelope
        with patch('redback.transient_models.tde_models.solve_ivp',
                   return_value=MagicMock(success=False, message='failed')) as solver:
            with self.assertRaisesRegex(RuntimeError, 'integration failed'):
                _cooling_envelope(2., 1., .03, .1, 1.)
        self.assertEqual(solver.call_count, 2)


class TestSncosmoModels(unittest.TestCase):

    @staticmethod
    def _mock_model(flux_lambda):
        model = MagicMock()
        model.flux.return_value = np.asarray(flux_lambda, dtype=float)
        return model

    @patch('sncosmo.Model')
    def test_flux_density_accepts_frequency_per_epoch(self, model_class):
        model_class.return_value = self._mock_model([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])
        time = np.array([1.0, 2.0, 3.0])
        frequency = np.array([4.0e14, 5.0e14, 4.0e14])

        result = sncosmo_models(
            time=time, redshift=0.1, model_kwargs={}, frequency=frequency,
            output_format='flux_density', host_extinction=False, mw_extinction=False)

        model_class.return_value.flux.assert_called_once()
        evaluated_wavelengths = model_class.return_value.flux.call_args.args[1]
        np.testing.assert_allclose(
            evaluated_wavelengths, nu_to_lambda(np.sort(np.unique(frequency))))
        selected_flux_lambda = np.array([1.0, 4.0, 5.0])
        expected_flux_nu = selected_flux_lambda * nu_to_lambda(frequency) / frequency
        expected = (
            expected_flux_nu << (uu.erg / uu.s / uu.Hz / uu.cm ** 2)
        ).to(uu.mJy).value
        np.testing.assert_allclose(result.to(uu.mJy).value, expected)

    @patch('sncosmo.Model')
    def test_flux_density_accepts_numpy_scalar_frequency(self, model_class):
        model_class.return_value = self._mock_model([[1.0], [2.0], [3.0]])
        time = np.array([1.0, 2.0, 3.0])
        frequency = np.float64(4.0e14)

        result = sncosmo_models(
            time=time, redshift=0.1, model_kwargs={}, frequency=frequency,
            output_format='flux_density', host_extinction=False, mw_extinction=False)

        model_class.return_value.flux.assert_called_once()
        evaluated_wavelengths = model_class.return_value.flux.call_args.args[1]
        np.testing.assert_allclose(evaluated_wavelengths, nu_to_lambda(frequency))
        expected_flux_nu = np.array([1.0, 2.0, 3.0]) * nu_to_lambda(frequency) / frequency
        expected = (
            expected_flux_nu << (uu.erg / uu.s / uu.Hz / uu.cm ** 2)
        ).to(uu.mJy).value
        np.testing.assert_allclose(result.to(uu.mJy).value, expected)

    @patch('sncosmo.Model')
    def test_flux_density_accepts_python_float_frequency(self, model_class):
        model_class.return_value = self._mock_model([[1.0], [2.0], [3.0]])
        time = np.array([1.0, 2.0, 3.0])
        frequency = 4.0e14

        result = sncosmo_models(
            time=time, redshift=0.1, model_kwargs={}, frequency=frequency,
            output_format='flux_density', host_extinction=False, mw_extinction=False)

        model_class.return_value.flux.assert_called_once()
        evaluated_wavelengths = model_class.return_value.flux.call_args.args[1]
        np.testing.assert_allclose(evaluated_wavelengths, nu_to_lambda(frequency))
        expected_flux_nu = np.array([1.0, 2.0, 3.0]) * nu_to_lambda(frequency) / frequency
        expected = (
            expected_flux_nu << (uu.erg / uu.s / uu.Hz / uu.cm ** 2)
        ).to(uu.mJy).value
        np.testing.assert_allclose(result.to(uu.mJy).value, expected)

    @patch('sncosmo.Model')
    def test_flux_density_rejects_mismatched_frequency_array(self, model_class):
        model_class.return_value = self._mock_model([[1.0]])
        with self.assertRaisesRegex(ValueError, 'length 1 or same size as time array'):
            sncosmo_models(
                time=np.array([1.0, 2.0, 3.0]), redshift=0.1, model_kwargs={},
                frequency=np.array([4.0e14, 5.0e14]), output_format='flux_density',
                host_extinction=False, mw_extinction=False)


class TestCSMNickelBolometric(unittest.TestCase):

    def test_early_times_before_point_one_days_are_finite(self):
        time = np.array([0.01, 0.05])
        lbol = csm_nickel_bolometric(
            time=time, mej=1.0, f_nickel=0.1, csm_mass=0.1, ek=1e51,
            eta=2.0, rho=1e-14, kappa=0.1, r0=1.0, kappa_gamma=0.03)

        self.assertEqual(len(lbol), len(time))
        self.assertTrue(np.all(np.isfinite(lbol)))

    def test_positive_times_use_user_optimized_dense_grid(self):
        time = np.array([0.02, 1.0])
        lbol = csm_nickel_bolometric(
            time=time, mej=1.0, f_nickel=0.1, csm_mass=0.1, ek=1e51,
            eta=2.0, rho=1e-14, kappa=0.1, r0=1.0, kappa_gamma=0.03)

        self.assertEqual(len(lbol), len(time))
        self.assertTrue(np.all(np.isfinite(lbol)))

    def test_scalar_time_is_promoted_to_array(self):
        lbol = csm_nickel_bolometric(
            time=1.0, mej=1.0, f_nickel=0.1, csm_mass=0.1, ek=1e51,
            eta=2.0, rho=1e-14, kappa=0.1, r0=1.0, kappa_gamma=0.03)

        self.assertEqual(len(lbol), 1)
        self.assertTrue(np.all(np.isfinite(lbol)))

    def test_default_prior_file_exists(self):
        prior = bilby.prior.PriorDict(
            filename=f"{_dirname}/../redback/priors/csm_nickel_bolometric.prior")

        for key in [
            'mej', 'f_nickel', 'csm_mass', 'ek', 'eta',
            'rho', 'kappa', 'r0', 'kappa_gamma', 'temperature_floor'
        ]:
            self.assertIn(key, prior)


class TestCSMInteractionBolometric(unittest.TestCase):

    def test_early_times_before_point_one_days_are_finite(self):
        time = np.array([0.01, 0.05])
        lbol = csm_interaction_bolometric(
            time=time, mej=1.0, csm_mass=0.1, vej=10000.0,
            eta=2.0, rho=1e-14, kappa=0.1, r0=1.0)

        self.assertEqual(len(lbol), len(time))
        self.assertTrue(np.all(np.isfinite(lbol)))

    def test_custom_dense_grid_and_diffusion_resolution(self):
        time = np.array([0.02, 1.0])
        lbol = csm_interaction_bolometric(
            time=time, mej=1.0, csm_mass=0.1, vej=10000.0,
            eta=2.0, rho=1e-14, kappa=0.1, r0=1.0,
            dense_resolution=100, csm_diffusion_method="quadrature",
            csm_diffusion_timesteps=200)

        self.assertEqual(len(lbol), len(time))
        self.assertTrue(np.all(np.isfinite(lbol)))

    def test_cumulative_diffusion_matches_high_resolution_quadrature(self):
        time = np.linspace(0.1, 200.0, 30)
        kwargs = dict(
            time=time, mej=5.0, csm_mass=1.0, vej=8000.0,
            eta=0.0, rho=1e-13, kappa=0.2, r0=5.0)

        cumulative_lbol = csm_interaction_bolometric(**kwargs)
        quadrature_lbol = csm_interaction_bolometric(
            **kwargs, csm_diffusion_method="quadrature",
            csm_diffusion_timesteps=30000)

        max_absolute_fractional_difference = np.max(
            np.abs(cumulative_lbol - quadrature_lbol)) / np.max(np.abs(quadrature_lbol))
        self.assertLess(max_absolute_fractional_difference, 1e-3)

        cumulative_photosphere = TemperatureFloor(
            time=time, luminosity=cumulative_lbol, vej=kwargs["vej"], temperature_floor=5000)
        quadrature_photosphere = TemperatureFloor(
            time=time, luminosity=quadrature_lbol, vej=kwargs["vej"], temperature_floor=5000)
        max_temperature_difference = np.max(
            np.abs(cumulative_photosphere.photosphere_temperature
                   - quadrature_photosphere.photosphere_temperature)
        ) / np.max(np.abs(quadrature_photosphere.photosphere_temperature))
        max_radius_difference = np.max(
            np.abs(cumulative_photosphere.r_photosphere
                   - quadrature_photosphere.r_photosphere)
        ) / np.max(np.abs(quadrature_photosphere.r_photosphere))
        self.assertLess(max_temperature_difference, 1e-3)
        self.assertLess(max_radius_difference, 1e-3)


@unittest.skipUnless(_network_available(), "Network access required for sncosmo filter data")
class TestModels(unittest.TestCase):

    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]

    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=6e14)
        times = np.array([1, 2, 3])
        # Skip spectral line profile models - these are not time-domain transient models
        skip_models = ['p_cygni_profile', 'elementary_p_cygni_profile', 'voigt_profile',
                       'gaussian_line_profile', 'lorentzian_line_profile',
                       'blackbody_spectrum_with_p_cygni_lines', 'synow_line_model']
        for f in self.prior_files:
            print(f)
            model_name = f.replace(".prior", "")
            if model_name in skip_models:
                print('Skipping {} (spectral line profile model)'.format(model_name))
                continue
            if model_name == 'trapped_magnetar':
                kwargs['output_format'] = 'luminosity'
            else:
                kwargs['output_format'] = 'flux_density'
            prior = self.get_prior(file=f)
            if model_name in ('nickelmixing', 'nickelmixing_bolometric'):
                prior = redback.priors.get_priors(model_name, constraint=True)
            sample = prior.sample()
            if model_name == 'polytrope_eos_two_component_bns':
                sample['gamma_1'] = 4.04
                sample['gamma_2'] = 2.159
                sample['gamma_3'] = 3.688
                sample['log_p'] = 33.72
            function = redback.model_library.all_models_dict[model_name]
            ys = function(times, **sample, **kwargs)
            self.assertEqual(len(times), len(ys))


@unittest.skipUnless(_network_available(), "Network access required for sncosmo filter data")
class TestPhaseModels(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]

    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=2e14)
        times = np.array([1, 2, 3]) + 55855
        for f in self.prior_files:
            print(f)
            model_name = f.replace(".prior", "")
            skip_dict = ['bazin_sne', 'villar_sne', 'blackbody_spectrum_with_absorption_and_emission_lines',
                         'powerlaw_spectrum_with_absorption_and_emission_lines',
                         'exp_rise_powerlaw_decline', 'salt2', 'blackbody_spectrum_at_z',
                         'powerlaw_plus_blackbody_spectrum_at_z',
                         'p_cygni_profile', 'elementary_p_cygni_profile', 'voigt_profile',
                         'gaussian_line_profile', 'lorentzian_line_profile',
                         'blackbody_spectrum_with_p_cygni_lines', 'synow_line_model']
            if model_name in skip_dict:
                print('Skipping {}'.format(model_name))
                pass
            else:
                if model_name == 'trapped_magnetar':
                    kwargs['output_format'] = 'luminosity'
                else:
                    kwargs['output_format'] = 'flux_density'
                prior = self.get_prior(file=f)
                if model_name in ('nickelmixing', 'nickelmixing_bolometric'):
                    prior = redback.priors.get_priors(model_name, constraint=True)
                function = redback.model_library.all_models_dict['t0_base_model']
                kwargs['base_model'] = model_name
                kwargs['t0'] = 55855
                sample = prior.sample()
                if model_name == 'polytrope_eos_two_component_bns':
                    sample['gamma_1'] = 4.04
                    sample['gamma_2'] = 2.159
                    sample['gamma_3'] = 3.688
                    sample['log_p'] = 33.72
                ys = function(times, **sample, **kwargs)
                self.assertEqual(len(times), len(ys))


@unittest.skipUnless(_network_available(), "Network access required for sncosmo filter data")
class TestMagnitudeOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]

    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        times = np.array([1, 2, 3])
        # Skip spectral line profile models - these are not time-domain transient models
        skip_models = ['p_cygni_profile', 'elementary_p_cygni_profile', 'voigt_profile',
                       'gaussian_line_profile', 'lorentzian_line_profile',
                       'blackbody_spectrum_with_p_cygni_lines', 'synow_line_model']
        for f in self.prior_files:
            print(f)
            model_name = f.replace(".prior", "")
            if model_name in skip_models:
                print('Skipping {} (spectral line profile model)'.format(model_name))
                continue
            if model_name == 'trapped_magnetar':
                kwargs['output_format'] = 'luminosity'
            elif model_name in ['tophat_and_twocomponent', 'tophat_and_twolayerstratified',
                                'tophat_and_arnett', 'tophatredback_and_twolayerstratified']:
                pass
            else:
                kwargs['output_format'] = 'magnitude'
            prior = self.get_prior(file=f)
            if model_name in ('nickelmixing', 'nickelmixing_bolometric'):
                prior = redback.priors.get_priors(model_name, constraint=True)
            sample = prior.sample()
            if model_name == 'polytrope_eos_two_component_bns':
                sample['gamma_1'] = 4.04
                sample['gamma_2'] = 2.159
                sample['gamma_3'] = 3.688
                sample['log_p'] = 33.72
            function = redback.model_library.all_models_dict[model_name]
            ys = function(times, **sample, **kwargs)
            self.assertEqual(len(times), len(ys))


@unittest.skipUnless(_network_available(), "Network access required for sncosmo filter data")
class TestFluxOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]

    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        times = np.array([1, 2, 3])
        valid_models = ['arnett', 'one_component_kilonova_model', 'slsn',
                        'tde_analytical', 'basic_mergernova', 'csm_nickel']
        for f in self.prior_files:
            model_name = f.replace(".prior", "")
            if model_name in valid_models:
                print(f)
                kwargs['output_format'] = 'flux'
                prior = self.get_prior(file=f)
                sample = prior.sample()
                if model_name == 'polytrope_eos_two_component_bns':
                    sample['gamma_1'] = 4.04
                    sample['gamma_2'] = 2.159
                    sample['gamma_3'] = 3.688
                    sample['log_p'] = 33.72
                function = redback.model_library.all_models_dict[model_name]
                ys = function(times, **sample, **kwargs)
            else:
                ys = np.ones(len(times))
            self.assertEqual(len(times), len(ys))

class TestIntegratedFluxModelFlux(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]

    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=np.array([2e14,6e14]), bands='ztfg')
        times = np.array([1, 2, 3])
        valid_models = ['gaussiancore']
        for f in self.prior_files:
            model_name = f.replace(".prior", "")
            if model_name in valid_models:
                print(f)
                prior = self.get_prior(file=f)
                kwargs['base_model'] = model_name
                sample = prior.sample()
                function = redback.model_library.all_models_dict['integrated_flux_afterglowpy_base_model']
                ys = function(times, **sample, **kwargs)
            else:
                ys = np.ones(len(times))
            self.assertEqual(len(times), len(ys))

class TestIntegratedFluxModelRate(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]

    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=np.array([2e14,6e14]), bands='ztfg')
        times = np.array([1, 2, 3])
        valid_models = ['smoothpowerlaw']
        for f in self.prior_files:
            model_name = f.replace(".prior", "")
            if model_name in valid_models:
                print(f)
                prior = self.get_prior(file=f)
                kwargs['base_model'] = model_name
                function = redback.model_library.all_models_dict['integrated_flux_rate_model']
                ys = function(times, **prior.sample(), **kwargs)
            else:
                ys = np.ones(len(times))
            self.assertEqual(len(times), len(ys))

class TestExtinctionModelsFluxDensity(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]

    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        times = np.array([1, 2, 3]) + 58555
        valid_models = ['arnett', 'slsn','one_component_kilonova_model'
                        'tde_analytical', 'basic_mergernova', 'gaussiancore',
                        'smoothpowerlaw', 'shock_cooling']
        supernova_models = ['arnett', 'slsn']
        kilonova_models = ['one_component_kilonova_model']
        tde_models = ['tde_analytical']
        magnetardriven_models = ['basic_mergernova']
        for f in self.prior_files:
            model_name = f.replace(".prior", "")
            if model_name in valid_models:
                print(f)
                kwargs['output_format'] = 'flux_density'
                kwargs['base_model'] = model_name
                prior = self.get_prior(file=f)
                prior['av_host'] = 0.5
                prior['t0'] = 58555
                if model_name in supernova_models:
                    function = 't0_supernova_extinction'
                elif model_name in kilonova_models:
                    function = 't0_kilonova_extinction'
                elif model_name in tde_models:
                    function = 't0_tde_extinction'
                elif model_name in magnetardriven_models:
                    function = 't0_magnetar_driven_extinction'
                if model_name == 'smoothpowerlaw':
                    function = 't0_afterglow_extinction'
                if model_name == 'gaussiancore':
                    function = 't0_afterglow_extinction_model_d2g'
                    kwargs['lognh'] = 22
                    kwargs['factor'] = 5
                    prior.pop('av_host')
                if model_name == 'shock_cooling':
                    function = 't0_shock_powered_extinction'
                function = redback.model_library.all_models_dict[function]
                ys = function(times, **prior.sample(), **kwargs)
            else:
                ys = np.ones(len(times))
            self.assertEqual(len(times), len(ys))


def test_typed_extinction_lookup_only_uses_matching_plugin_model_type():
    from redback.transient_models.extinction_models import _get_correct_function

    def supernova_plugin_model(time, **kwargs):
        return np.asarray(time)

    def kilonova_plugin_model(time, **kwargs):
        return np.asarray(time)

    original_modules_dict = redback.model_library.modules_dict.copy()
    original_plugin_types = redback.model_library.plugin_module_model_types.copy()
    try:
        redback.model_library.modules_dict["test_supernova_plugin"] = {
            "shared_plugin_model": supernova_plugin_model,
        }
        redback.model_library.modules_dict["test_kilonova_plugin"] = {
            "shared_plugin_model": kilonova_plugin_model,
            "kilonova_only_plugin_model": kilonova_plugin_model,
        }
        redback.model_library.plugin_module_model_types["test_supernova_plugin"] = {"supernova"}
        redback.model_library.plugin_module_model_types["test_kilonova_plugin"] = {"kilonova"}

        assert _get_correct_function("shared_plugin_model", model_type="supernova") is supernova_plugin_model
        assert _get_correct_function("kilonova_only_plugin_model") is kilonova_plugin_model
        with pytest.raises(ValueError):
            _get_correct_function("kilonova_only_plugin_model", model_type="supernova")
    finally:
        redback.model_library.modules_dict.clear()
        redback.model_library.modules_dict.update(original_modules_dict)
        redback.model_library.plugin_module_model_types.clear()
        redback.model_library.plugin_module_model_types.update(original_plugin_types)


def test_plugin_model_type_metadata_accepts_scalar_values():
    class PluginModule:
        redback_model_type = 7

    assert redback.model_library._get_plugin_model_types(PluginModule) == {7}


@pytest.mark.ci
@unittest.skipUnless(_network_available(), "Network access required for sncosmo filter data")
class TestExtinctionModelsMagnitude(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_files = f"{_dirname}/../redback/priors/"
        # Filter out directories, only keep files
        all_items = listdir(self.path_to_files)
        self.prior_files = [f for f in all_items if os.path.isfile(os.path.join(self.path_to_files, f))]
    def tearDown(self) -> None:
        pass

    def get_prior(self, file):
        prior_dict = bilby.prior.PriorDict()
        prior_dict.from_file(f"{self.path_to_files}{file}")
        return prior_dict

    def test_models(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        times = np.array([1, 2, 3]) + 58555
        valid_models = ['arnett', 'slsn','one_component_kilonova_model'
                        'tde_analytical', 'basic_mergernova', 'shock_cooling']
        supernova_models = ['arnett', 'slsn']
        kilonova_models = ['one_component_kilonova_model']
        tde_models = ['tde_analytical']
        magnetardriven_models = ['basic_mergernova']
        for f in self.prior_files:
            model_name = f.replace(".prior", "")
            if model_name in valid_models:
                print(f)
                kwargs['output_format'] = 'magnitude'
                kwargs['base_model'] = model_name
                prior = self.get_prior(file=f)
                prior['av_host'] = 0.5
                prior['t0'] = 58555
                if model_name in supernova_models:
                    function = 't0_supernova_extinction'
                elif model_name in kilonova_models:
                    function = 't0_kilonova_extinction'
                elif model_name in tde_models:
                    function = 't0_tde_extinction'
                elif model_name in magnetardriven_models:
                    function = 't0_magnetar_driven_extinction'
                if model_name == 'shock_cooling':
                    function = 't0_shock_powered_extinction'
                function = redback.model_library.all_models_dict[function]
                ys = function(times, **prior.sample(), **kwargs)
            else:
                ys = np.ones(len(times))
            self.assertEqual(len(times), len(ys))


@unittest.skipUnless(_network_available(), "Network access required for sncosmo filter data")
class TestHomologousExpansion(unittest.TestCase):
    def setUp(self):
        self.time = np.array([1, 2, 3])
        self.base_model = 'arnett_bolometric'

    def tearDown(self) -> None:
        pass

    def get_prior(self):
        prior_dict = redback.priors.get_priors(self.base_model)
        return prior_dict

    def test_base_model(self):
        with mock.patch('redback.transient_models.supernova_models.homologous_expansion_supernova') as m:
            kwargs = dict(frequency=2e14, bands='ztfg')
            prior = self.get_prior()
            kwargs['output_format'] = 'flux_density'
            prior.pop('vej')
            prior['ek'] =  bilby.core.prior.LogUniform(1e50, 1e51, 'ek')
            prior['redshift'] = 0.075
            prior['temperature_floor'] = bilby.core.prior.LogUniform(1e3,1e5,name = 'temperature_floor')
            function = redback.transient_models.supernova_models.homologous_expansion_supernova
            m.base_model = self.base_model
            sample = prior.sample()
            actual = function(self.time, base_model=self.base_model, **sample, **kwargs)
            m.assert_called_with(self.time, base_model=self.base_model, **sample, **kwargs)

    def test_fluxdensity_output(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        prior = self.get_prior()
        kwargs['base_model'] = self.base_model
        kwargs['output_format'] = 'flux_density'
        function = redback.model_library.all_models_dict['homologous_expansion_supernova']
        prior.pop('vej')
        prior['ek'] =  bilby.core.prior.LogUniform(1e50, 1e51, 'ek')
        prior['redshift'] = 0.075
        prior['temperature_floor'] = bilby.core.prior.LogUniform(1e3,1e5,name = 'temperature_floor')
        ys = function(self.time, **prior.sample(), **kwargs)
        self.assertEqual(len(self.time), len(ys))

    def test_magnitude_output(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        prior = self.get_prior()
        kwargs['base_model'] = self.base_model
        kwargs['output_format'] = 'magnitude'
        function = redback.model_library.all_models_dict['homologous_expansion_supernova']
        prior.pop('vej')
        prior['ek'] =  bilby.core.prior.LogUniform(1e50, 1e51, 'ek')
        prior['redshift'] = 0.075
        prior['temperature_floor'] = bilby.core.prior.LogUniform(1e3,1e5,name = 'temperature_floor')
        ys = function(self.time, **prior.sample(), **kwargs)
        self.assertEqual(len(self.time), len(ys))


@unittest.skipUnless(_network_available(), "Network access required for sncosmo filter data")
class TestThinShellExpansion(unittest.TestCase):
    def setUp(self):
        self.time = np.array([1, 2, 3])
        self.base_model = 'arnett_bolometric'

    def tearDown(self) -> None:
        pass

    def get_prior(self):
        prior_dict = redback.priors.get_priors(self.base_model)
        return prior_dict

    def test_base_model(self):
        with mock.patch('redback.transient_models.supernova_models.thin_shell_supernova') as m:
            kwargs = dict(frequency=2e14, bands='ztfg')
            prior = self.get_prior()
            kwargs['output_format'] = 'flux_density'
            prior.pop('vej')
            prior['ek'] =  bilby.core.prior.LogUniform(1e50, 1e51, 'ek')
            prior['redshift'] = 0.075
            prior['temperature_floor'] = bilby.core.prior.LogUniform(1e3,1e5,name = 'temperature_floor')
            function = redback.transient_models.supernova_models.thin_shell_supernova
            m.base_model = self.base_model
            sample = prior.sample()
            actual = function(self.time, base_model=self.base_model, **sample, **kwargs)
            m.assert_called_with(self.time, base_model=self.base_model, **sample, **kwargs)

    def test_fluxdensity_output(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        prior = self.get_prior()
        kwargs['base_model'] = self.base_model
        kwargs['output_format'] = 'flux_density'
        function = redback.model_library.all_models_dict['thin_shell_supernova']
        prior.pop('vej')
        prior['ek'] =  bilby.core.prior.LogUniform(1e50, 1e51, 'ek')
        prior['redshift'] = 0.075
        prior['temperature_floor'] = bilby.core.prior.LogUniform(1e3,1e5,name = 'temperature_floor')
        ys = function(self.time, **prior.sample(), **kwargs)
        self.assertEqual(len(self.time), len(ys))

    def test_magnitude_output(self):
        kwargs = dict(frequency=2e14, bands='ztfg')
        prior = self.get_prior()
        kwargs['base_model'] = self.base_model
        kwargs['output_format'] = 'magnitude'
        function = redback.model_library.all_models_dict['thin_shell_supernova']
        prior.pop('vej')
        prior['ek'] =  bilby.core.prior.LogUniform(1e50, 1e51, 'ek')
        prior['redshift'] = 0.075
        prior['temperature_floor'] = bilby.core.prior.LogUniform(1e3,1e5,name = 'temperature_floor')
        ys = function(self.time, **prior.sample(), **kwargs)
        self.assertEqual(len(self.time), len(ys))

class TestTypeIIWrapperFunctions(unittest.TestCase):

    def setUp(self):
        """Set up test fixtures."""
        # Import the functions under test - note the correct function name
        from redback.transient_models.supernova_models import typeII_bolometric, typeII_photosphere_properties, typeII_surrogate_sarin25
        self.typeII_bolometric = typeII_bolometric
        self.typeII_photosphere_properties = typeII_photosphere_properties  # This is the actual function name
        self.typeII = typeII_surrogate_sarin25

    def test_typeII_bolometric_single_time(self):
        """Test typeII_bolometric with single time value."""
        # Setup mock return values
        mock_times = np.array([0.1, 1.0, 10.0, 100.0])
        mock_lbol = np.array([1e42, 1e43, 1e42, 1e41])

        # Test parameters
        time = 5.0
        progenitor = 15.0
        ni_mass = 0.05
        log10_mdot = -3.0
        beta = 1.0
        rcsm = 5.0
        esn = 1.0

        # Create a mock module with the function
        mock_typeII_lbol = MagicMock(return_value=(mock_times, mock_lbol))

        # Patch the import by replacing the module in sys.modules temporarily
        mock_module = MagicMock()
        mock_module.typeII_lbol = mock_typeII_lbol

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            # Call function
            result = self.typeII_bolometric(
                time=time, progenitor=progenitor, ni_mass=ni_mass,
                log10_mdot=log10_mdot, beta=beta, rcsm=rcsm, esn=esn
            )

        # Verify mock was called with correct parameters
        mock_typeII_lbol.assert_called_once_with(
            time=time, progenitor=progenitor, ni_mass=ni_mass,
            log10_mdot=log10_mdot, beta=beta, rcsm=rcsm, esn=esn
        )

        # Verify result is a scalar (could be float, np.floating, or 0-d array)
        self.assertTrue(np.isscalar(result) or (isinstance(result, np.ndarray) and result.ndim == 0))

        # Convert to scalar if it's a 0-d array
        scalar_result = float(result) if hasattr(result, 'item') else result

        # Verify result is reasonable (interpolated between mock values)
        self.assertGreater(scalar_result, 0)

    def test_typeII_bolometric_array_time(self):
        """Test typeII_bolometric with array of time values."""
        # Setup mock return values
        mock_times = np.array([0.1, 1.0, 10.0, 100.0])
        mock_lbol = np.array([1e42, 1e43, 1e42, 1e41])

        # Test parameters
        time = np.array([0.5, 5.0, 50.0])
        progenitor = 15.0
        ni_mass = 0.05
        log10_mdot = -3.0
        beta = 1.0
        rcsm = 5.0
        esn = 1.0

        # Create a mock module with the function
        mock_typeII_lbol = MagicMock(return_value=(mock_times, mock_lbol))
        mock_module = MagicMock()
        mock_module.typeII_lbol = mock_typeII_lbol

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            # Call function
            result = self.typeII_bolometric(
                time=time, progenitor=progenitor, ni_mass=ni_mass,
                log10_mdot=log10_mdot, beta=beta, rcsm=rcsm, esn=esn
            )

        # Verify result is an array with same length as input time
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(time))

        # Verify all results are positive
        self.assertTrue(np.all(result > 0))

    def test_typeII_photosphere_properties_single_time(self):  # Updated test name
        """Test typeII_photosphere_properties with single time value."""
        # Setup mock return values
        mock_times = np.array([0.1, 1.0, 10.0, 100.0])
        mock_temp = np.array([10000, 8000, 6000, 4000])
        mock_rad = np.array([1e14, 2e14, 3e14, 4e14])

        # Test parameters
        time = 5.0
        progenitor = 15.0
        ni_mass = 0.05
        log10_mdot = -3.0
        beta = 1.0
        rcsm = 5.0
        esn = 1.0

        # Create a proper mock that returns the expected tuple
        def mock_photosphere_func(*args, **kwargs):
            return (mock_times, mock_temp, mock_rad)

        mock_module = MagicMock()
        # The redback function imports typeII_photosphere from surrogates
        mock_module.typeII_photosphere = mock_photosphere_func

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            # Call function - note the correct function name
            temp, rad = self.typeII_photosphere_properties(
                time=time, progenitor=progenitor, ni_mass=ni_mass,
                log10_mdot=log10_mdot, beta=beta, rcsm=rcsm, esn=esn
            )

        # Verify results are scalars (could be float, np.floating, or 0-d array)
        self.assertTrue(np.isscalar(temp) or (isinstance(temp, np.ndarray) and temp.ndim == 0))
        self.assertTrue(np.isscalar(rad) or (isinstance(rad, np.ndarray) and rad.ndim == 0))

        # Convert to scalars if they're 0-d arrays
        scalar_temp = float(temp) if hasattr(temp, 'item') else temp
        scalar_rad = float(rad) if hasattr(rad, 'item') else rad

        # Verify results are reasonable
        self.assertGreater(scalar_temp, 0)
        self.assertGreater(scalar_rad, 0)

    def test_typeII_photosphere_properties_array_time(self):  # Updated test name
        """Test typeII_photosphere_properties with array of time values."""
        # Setup mock return values
        mock_times = np.array([0.1, 1.0, 10.0, 100.0])
        mock_temp = np.array([10000, 8000, 6000, 4000])
        mock_rad = np.array([1e14, 2e14, 3e14, 4e14])

        # Test parameters
        time = np.array([0.5, 5.0, 50.0])
        progenitor = 15.0
        ni_mass = 0.05
        log10_mdot = -3.0
        beta = 1.0
        rcsm = 5.0
        esn = 1.0

        # Create a proper mock that returns the expected tuple
        def mock_photosphere_func(*args, **kwargs):
            return (mock_times, mock_temp, mock_rad)

        mock_module = MagicMock()
        mock_module.typeII_photosphere = mock_photosphere_func

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            # Call function
            temp, rad = self.typeII_photosphere_properties(
                time=time, progenitor=progenitor, ni_mass=ni_mass,
                log10_mdot=log10_mdot, beta=beta, rcsm=rcsm, esn=esn
            )

        # Verify results are arrays with same length as input time
        self.assertIsInstance(temp, np.ndarray)
        self.assertIsInstance(rad, np.ndarray)
        self.assertEqual(len(temp), len(time))
        self.assertEqual(len(rad), len(time))

        # Verify all results are positive
        self.assertTrue(np.all(temp > 0))
        self.assertTrue(np.all(rad > 0))

    def test_typeII_interpolation_behavior(self):
        """Test that interpolation functions behave correctly with edge cases."""
        # Test extrapolation behavior
        times = np.array([1.0, 2.0, 3.0])
        values = np.array([10.0, 20.0, 30.0])

        # Create interpolation function like in the actual functions
        interp_func = interp1d(times, values, bounds_error=False, fill_value='extrapolate')

        # Test interpolation within bounds
        result_interp = interp_func(2.5)
        self.assertAlmostEqual(float(result_interp), 25.0)

        # Test extrapolation beyond bounds
        result_extrap_low = interp_func(0.5)
        result_extrap_high = interp_func(4.0)
        self.assertLess(float(result_extrap_low), 10.0)  # Should extrapolate to lower value
        self.assertGreater(float(result_extrap_high), 30.0)  # Should extrapolate to higher value

    def test_typeII_bolometric_parameter_passing(self):
        """Test that all parameters are correctly passed to typeII_lbol."""
        # Setup mock
        mock_times = np.array([1.0, 2.0])
        mock_lbols = np.array([1e42, 2e42])

        # Test with various parameter combinations
        test_cases = [
            {
                'time': 1.0,
                'progenitor': 15.0,
                'ni_mass': 0.05,
                'log10_mdot': -3.0,
                'beta': 1.0,
                'rcsm': 5.0,
                'esn': 1.0
            },
            {
                'time': np.array([1.0, 2.0]),
                'progenitor': 20.0,
                'ni_mass': 0.1,
                'log10_mdot': -2.5,
                'beta': 1.5,
                'rcsm': 10.0,
                'esn': 2.0
            }
        ]

        for params in test_cases:
            with self.subTest(params=params):
                # Create a mock module with the function
                mock_typeII_lbol = MagicMock(return_value=(mock_times, mock_lbols))
                mock_module = MagicMock()
                mock_module.typeII_lbol = mock_typeII_lbol

                with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
                    result = self.typeII_bolometric(**params)

                    # Verify the mock was called with exactly the same parameters
                    mock_typeII_lbol.assert_called_once_with(**params)

    def test_typeII_photosphere_properties_parameter_passing(self):
        """Test that all parameters are correctly passed to typeII_photosphere."""
        # Setup mock
        mock_times = np.array([1.0, 2.0])
        mock_temp = np.array([5000, 4000])
        mock_rad = np.array([1e14, 2e14])

        # Test parameters
        params = {
            'time': 1.0,
            'progenitor': 15.0,
            'ni_mass': 0.05,
            'log10_mdot': -3.0,
            'beta': 1.0,
            'rcsm': 5.0,
            'esn': 1.0
        }

        # Create a mock function that captures the arguments
        call_log = []

        def mock_photosphere_func(*args, **kwargs):
            call_log.append((args, kwargs))
            return (mock_times, mock_temp, mock_rad)

        mock_module = MagicMock()
        mock_module.typeII_photosphere = mock_photosphere_func

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            result = self.typeII_photosphere_properties(**params)

            # Verify the function was called
            self.assertEqual(len(call_log), 1)
            args, kwargs = call_log[0]

            # Check that the correct parameters were passed (excluding 'time' which is used for interpolation)
            expected_params = {k: v for k, v in params.items() if k != 'time'}
            for key, value in expected_params.items():
                self.assertIn(key, kwargs)
                self.assertEqual(kwargs[key], value)

    def test_typeII_photosphere_properties_error_handling(self):
        """Test error handling in typeII_photosphere_properties."""
        time = 1.0
        params = {
            'progenitor': 15.0, 'ni_mass': 0.05, 'log10_mdot': -3.0,
            'beta': 1.0, 'rcsm': 5.0, 'esn': 1.0
        }

        # Create a mock function that returns empty arrays
        def mock_photosphere_func_empty(*args, **kwargs):
            return (np.array([]), np.array([]), np.array([]))

        mock_module = MagicMock()
        mock_module.typeII_photosphere = mock_photosphere_func_empty

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            # This should handle empty arrays gracefully or raise appropriate error
            with self.assertRaises((ValueError, IndexError)):
                self.typeII_photosphere_properties(time=time, **params)

    def test_typeII_bolometric_kwargs_handling(self):
        """Test that kwargs are properly passed through."""
        mock_times = np.array([1.0, 2.0])
        mock_lbols = np.array([1e42, 2e42])

        # Create a mock module with the function
        mock_typeII_lbol = MagicMock(return_value=(mock_times, mock_lbols))
        mock_module = MagicMock()
        mock_module.typeII_lbol = mock_typeII_lbol

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            # Call with extra kwargs
            result = self.typeII_bolometric(
                time=1.0, progenitor=15.0, ni_mass=0.05, log10_mdot=-3.0,
                beta=1.0, rcsm=5.0, esn=1.0, extra_param='test'
            )

            # Verify kwargs were passed through
            mock_typeII_lbol.assert_called_once()
            call_kwargs = mock_typeII_lbol.call_args[1]
            self.assertIn('extra_param', call_kwargs)
            self.assertEqual(call_kwargs['extra_param'], 'test')

    def test_typeII_photosphere_properties_kwargs_handling(self):
        """Test that kwargs are properly passed through in photosphere function."""
        mock_times = np.array([1.0, 2.0])
        mock_temp = np.array([5000, 4000])
        mock_rad = np.array([1e14, 2e14])

        # Create a mock function that captures the arguments
        call_log = []

        def mock_photosphere_func(*args, **kwargs):
            call_log.append((args, kwargs))
            return (mock_times, mock_temp, mock_rad)

        mock_module = MagicMock()
        mock_module.typeII_photosphere = mock_photosphere_func

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            # Call with extra kwargs
            result = self.typeII_photosphere_properties(
                time=1.0, progenitor=15.0, ni_mass=0.05, log10_mdot=-3.0,
                beta=1.0, rcsm=5.0, esn=1.0, extra_param='test'
            )

            # Verify the function was called and kwargs were passed
            self.assertEqual(len(call_log), 1)
            args, kwargs = call_log[0]
            self.assertIn('extra_param', kwargs)
            self.assertEqual(kwargs['extra_param'], 'test')

class TestTypeIIEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions."""

    def setUp(self):
        from redback.transient_models.supernova_models import typeII_bolometric, typeII_photosphere_properties, typeII_surrogate_sarin25
        self.typeII_bolometric = typeII_bolometric
        self.typeII_photosphere_properties = typeII_photosphere_properties
        self.typeII = typeII_surrogate_sarin25

    def test_typeII_bolometric_zero_time(self):
        """Test behavior with zero time input."""
        mock_times = np.array([0.1, 1.0, 10.0])
        mock_lbols = np.array([1e42, 1e43, 1e41])

        # Create a mock module with the function
        mock_typeII_lbol = MagicMock(return_value=(mock_times, mock_lbols))
        mock_module = MagicMock()
        mock_module.typeII_lbol = mock_typeII_lbol

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            result = self.typeII_bolometric(
                time=0.0, progenitor=15.0, ni_mass=0.05, log10_mdot=-3.0,
                beta=1.0, rcsm=5.0, esn=1.0
            )

        # Should return a finite value (extrapolated)
        scalar_result = float(result) if hasattr(result, 'item') else result
        self.assertTrue(np.isfinite(scalar_result))

    def test_typeII_photosphere_properties_zero_time(self):
        """Test photosphere behavior with zero time input."""
        mock_times = np.array([0.1, 1.0, 10.0])
        mock_temp = np.array([10000, 8000, 6000])
        mock_rad = np.array([1e14, 2e14, 3e14])

        # Create a mock function
        def mock_photosphere_func(*args, **kwargs):
            return (mock_times, mock_temp, mock_rad)

        mock_module = MagicMock()
        mock_module.typeII_photosphere = mock_photosphere_func

        with patch.dict('sys.modules', {'redback_surrogates.supernovamodels': mock_module}):
            temp, rad = self.typeII_photosphere_properties(
                time=0.0, progenitor=15.0, ni_mass=0.05, log10_mdot=-3.0,
                beta=1.0, rcsm=5.0, esn=1.0
            )

        # Should return finite values (extrapolated)
        scalar_temp = float(temp) if hasattr(temp, 'item') else temp
        scalar_rad = float(rad) if hasattr(rad, 'item') else rad
        self.assertTrue(np.isfinite(scalar_temp))
        self.assertTrue(np.isfinite(scalar_rad))

class TestJetsimpyModels(unittest.TestCase):

    def setUp(self):
        """Set up test fixtures."""
        # Import the functions under test
        from redback.transient_models.afterglow_models import jetsimpy_tophat, jetsimpy_gaussian, jetsimpy_powerlaw
        self.jetsimpy_tophat = jetsimpy_tophat
        self.jetsimpy_gaussian = jetsimpy_gaussian
        self.jetsimpy_powerlaw = jetsimpy_powerlaw

        # Common test parameters
        self.time = np.array([1.0, 2.0, 3.0])
        self.redshift = 0.1
        self.thv = 0.2
        self.loge0 = 52.0
        self.thc = 0.1
        self.nism = 1.0
        self.A = 1.0
        self.p = 2.2
        self.logepse = -1.0
        self.logepsb = -2.0
        self.g0 = 100.0
        self.s = 2.0  # For powerlaw model

        # Mock cosmology
        self.mock_cosmology = MagicMock()
        self.mock_dl = MagicMock()
        self.mock_dl.cgs.value = 1e28
        self.mock_cosmology.luminosity_distance.return_value = self.mock_dl

    def test_jetsimpy_tophat_flux_density(self):
        """Test jetsimpy_tophat with flux_density output."""
        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_flux_density = np.array([1e-26, 2e-26, 3e-26])
        mock_jetsimpy.FluxDensity_tophat.return_value = mock_flux_density

        # Test parameters
        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        # Patch the import and cosmology
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}), \
                patch('redback.transient_models.afterglow_models.base_models.cosmo', self.mock_cosmology):
            # Call function
            result = self.jetsimpy_tophat(
                time=self.time, redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

        # Verify jetsimpy was called with correct parameters
        mock_jetsimpy.FluxDensity_tophat.assert_called_once()
        call_args = mock_jetsimpy.FluxDensity_tophat.call_args

        # Check time conversion (days to seconds)
        expected_time_s = self.time * 86400  # day_to_s
        np.testing.assert_array_almost_equal(call_args[0][0], expected_time_s)

        # Check frequency
        self.assertEqual(call_args[0][1], frequency)

        # Check parameter dictionary structure
        param_dict = call_args[0][2]
        self.assertIn('Eiso', param_dict)
        self.assertEqual(param_dict['Eiso'], 10 ** self.loge0)
        self.assertEqual(param_dict['lf'], self.g0)
        self.assertEqual(param_dict['theta_c'], self.thc)
        self.assertEqual(param_dict['theta_v'], self.thv)

        # Verify result
        np.testing.assert_array_equal(result, mock_flux_density)

    def test_jetsimpy_tophat_magnitude(self):
        """Test jetsimpy_tophat with magnitude output."""
        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_flux_density = np.array([1e-26, 2e-26, 3e-26])
        mock_jetsimpy.FluxDensity_tophat.return_value = mock_flux_density

        mock_frequency = 5e14
        mock_mag_result = MagicMock()
        mock_mag_result.value = np.array([20.0, 21.0, 22.0])

        # Test parameters
        kwargs = {
            'output_format': 'magnitude',
            'bands': ['g']
        }

        # Patch everything needed
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}), \
                patch('redback.transient_models.afterglow_models.base_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.afterglow_models.base_models.bands_to_frequency', return_value=mock_frequency), \
                patch('redback.transient_models.afterglow_models.base_models.calc_ABmag_from_flux_density',
                      return_value=mock_mag_result):
            # Call function
            result = self.jetsimpy_tophat(
                time=self.time, redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

        # Verify jetsimpy was called
        mock_jetsimpy.FluxDensity_tophat.assert_called_once()

        # Verify result
        np.testing.assert_array_equal(result, mock_mag_result.value)

    def test_jetsimpy_gaussian_flux_density(self):
        """Test jetsimpy_gaussian with flux_density output."""
        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_flux_density = np.array([1e-26, 2e-26, 3e-26])
        mock_jetsimpy.FluxDensity_gaussian.return_value = mock_flux_density

        # Test parameters
        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        # Patch the import and cosmology
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}), \
                patch('redback.transient_models.afterglow_models.base_models.cosmo', self.mock_cosmology):
            # Call function
            result = self.jetsimpy_gaussian(
                time=self.time, redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

        # Verify jetsimpy was called
        mock_jetsimpy.FluxDensity_gaussian.assert_called_once()

        # Verify result
        np.testing.assert_array_equal(result, mock_flux_density)

    def test_jetsimpy_powerlaw_flux_density(self):
        """Test jetsimpy_powerlaw with flux_density output."""
        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_flux_density = np.array([1e-26, 2e-26, 3e-26])
        mock_jetsimpy.FluxDensity_powerlaw.return_value = mock_flux_density

        # Test parameters
        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        # Patch the import and cosmology
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}), \
                patch('redback.transient_models.afterglow_models.base_models.cosmo', self.mock_cosmology):
            # Call function
            result = self.jetsimpy_powerlaw(
                time=self.time, redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, s=self.s, **kwargs
            )

        # Verify jetsimpy was called
        mock_jetsimpy.FluxDensity_powerlaw.assert_called_once()

        # Check that 's' parameter is included in the parameter dictionary
        call_args = mock_jetsimpy.FluxDensity_powerlaw.call_args
        param_dict = call_args[0][2]
        self.assertIn('s', param_dict)
        self.assertEqual(param_dict['s'], self.s)

        # Verify result
        np.testing.assert_array_equal(result, mock_flux_density)

    def test_parameter_dictionary_construction(self):
        """Test that the parameter dictionary is constructed correctly."""
        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_jetsimpy.FluxDensity_tophat.return_value = np.array([1e-26])

        kwargs = {
            'output_format': 'flux_density',
            'frequency': 5e14
        }

        # Patch the import and cosmology
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}), \
                patch('redback.transient_models.afterglow_models.base_models.cosmo', self.mock_cosmology):
            self.jetsimpy_tophat(
                time=np.array([1.0]), redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

        # Get the parameter dictionary that was passed
        call_args = mock_jetsimpy.FluxDensity_tophat.call_args
        param_dict = call_args[0][2]

        # Verify all expected parameters
        expected_params = {
            'Eiso': 10 ** self.loge0,
            'lf': self.g0,
            'theta_c': self.thc,
            'n0': self.nism,
            'A': self.A,
            'eps_e': 10 ** self.logepse,
            'eps_b': 10 ** self.logepsb,
            'p': self.p,
            'theta_v': self.thv,
            'd': self.mock_dl.cgs.value * 3.24078e-25,
            'z': self.redshift
        }

        for key, expected_value in expected_params.items():
            self.assertIn(key, param_dict)
            self.assertAlmostEqual(param_dict[key], expected_value)

    def test_time_conversion(self):
        """Test that time is correctly converted from days to seconds."""
        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_jetsimpy.FluxDensity_tophat.return_value = np.array([1e-26, 2e-26, 3e-26])

        kwargs = {
            'output_format': 'flux_density',
            'frequency': 5e14
        }

        input_time = np.array([1.0, 2.0, 3.0])  # days

        # Patch the import, cosmology, and day_to_s
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}), \
                patch('redback.transient_models.afterglow_models.base_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.afterglow_models.base_models.day_to_s', 86400):
            self.jetsimpy_tophat(
                time=input_time, redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

        # Verify time was converted correctly
        call_args = mock_jetsimpy.FluxDensity_tophat.call_args
        passed_time = call_args[0][0]
        expected_time = input_time * 86400  # Convert days to seconds

        np.testing.assert_array_almost_equal(passed_time, expected_time)

    def test_custom_cosmology(self):
        """Test that custom cosmology is used when provided."""
        custom_cosmology = MagicMock()
        custom_dl = MagicMock()
        custom_dl.cgs.value = 2e28
        custom_cosmology.luminosity_distance.return_value = custom_dl

        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_jetsimpy.FluxDensity_tophat.return_value = np.array([1e-26])

        kwargs = {
            'output_format': 'flux_density',
            'frequency': 5e14,
            'cosmology': custom_cosmology
        }

        # Patch the import (no need to patch cosmo since we're providing custom cosmology)
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}):
            self.jetsimpy_tophat(
                time=np.array([1.0]), redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

        # Verify custom cosmology was used
        custom_cosmology.luminosity_distance.assert_called_once_with(self.redshift)

        # Verify the custom distance was used in parameter dictionary
        call_args = mock_jetsimpy.FluxDensity_tophat.call_args
        param_dict = call_args[0][2]
        expected_d = custom_dl.cgs.value * 3.24078e-25
        self.assertEqual(param_dict['d'], expected_d)

    def test_all_three_models_called_correctly(self):
        """Test that all three models call their respective jetsimpy functions."""
        # Create mock jetsimpy module
        mock_jetsimpy = MagicMock()
        mock_jetsimpy.FluxDensity_tophat.return_value = np.array([1e-26])
        mock_jetsimpy.FluxDensity_gaussian.return_value = np.array([2e-26])
        mock_jetsimpy.FluxDensity_powerlaw.return_value = np.array([3e-26])

        kwargs = {
            'output_format': 'flux_density',
            'frequency': 5e14
        }

        # Patch the import and cosmology
        with patch.dict('sys.modules', {'jetsimpy': mock_jetsimpy}), \
                patch('redback.transient_models.afterglow_models.base_models.cosmo', self.mock_cosmology):
            # Test tophat
            result1 = self.jetsimpy_tophat(
                time=np.array([1.0]), redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

            # Test gaussian
            result2 = self.jetsimpy_gaussian(
                time=np.array([1.0]), redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, **kwargs
            )

            # Test powerlaw
            result3 = self.jetsimpy_powerlaw(
                time=np.array([1.0]), redshift=self.redshift, thv=self.thv, loge0=self.loge0,
                thc=self.thc, nism=self.nism, A=self.A, p=self.p,
                logepse=self.logepse, logepsb=self.logepsb, g0=self.g0, s=self.s, **kwargs
            )

        # Verify each function was called once
        mock_jetsimpy.FluxDensity_tophat.assert_called_once()
        mock_jetsimpy.FluxDensity_gaussian.assert_called_once()
        mock_jetsimpy.FluxDensity_powerlaw.assert_called_once()

        # Verify results
        np.testing.assert_array_equal(result1, np.array([1e-26]))
        np.testing.assert_array_equal(result2, np.array([2e-26]))
        np.testing.assert_array_equal(result3, np.array([3e-26]))

class TestFittedModels(unittest.TestCase):

    def setUp(self):
        """Set up test fixtures."""
        # Import the functions under test
        from redback.transient_models.tde_models import fitted, fitted_pl_decay, fitted_exp_decay
        self.fitted = fitted
        self.fitted_pl_decay = fitted_pl_decay
        self.fitted_exp_decay = fitted_exp_decay

        # Common test parameters
        self.time = np.array([1.0, 2.0, 3.0])
        self.redshift = 0.1
        self.log_mh = 6.0
        self.a_bh = 0.5
        self.m_disc = 0.1
        self.r0 = 50.0
        self.tvi = 10.0
        self.t_form = 5.0
        self.incl = 0.5  # radians

        # Additional parameters for decay models
        self.log_L = 42.0
        self.t_decay = 100.0
        self.p = 2.0  # For power-law decay
        self.log_T = 4.0
        self.sigma_t = 5.0
        self.t_peak = 50.0

        # Mock cosmology
        self.mock_cosmology = MagicMock()
        self.mock_dl = MagicMock()
        self.mock_dl.cgs.value = 1e28
        self.mock_cosmology.luminosity_distance.return_value = self.mock_dl

    def test_fitted_flux_density(self):
        """Test fitted with flux_density output."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc

        # Mock model_UV method
        mock_nulnus = np.array([1e30, 2e30, 3e30])
        mock_gr_disc.model_UV.return_value = mock_nulnus

        # Test parameters
        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        # Patch everything needed
        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(frequency, self.time)):
            # Call function
            result = self.fitted(
                time=self.time, redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, **kwargs
            )

        # Verify fitted module was used correctly
        mock_fitted.models.GR_disc.assert_called_once()
        mock_gr_disc.model_UV.assert_called_once()

        # Check the call arguments
        call_args = mock_gr_disc.model_UV.call_args[0]
        np.testing.assert_array_equal(call_args[0], self.time)  # time
        self.assertEqual(call_args[1], self.log_mh)  # log_mh
        self.assertEqual(call_args[2], self.a_bh)  # a_bh
        self.assertEqual(call_args[3], self.m_disc)  # m_disc
        self.assertEqual(call_args[4], self.r0)  # r0
        self.assertEqual(call_args[5], self.tvi)  # tvi
        self.assertEqual(call_args[6], self.t_form)  # t_form
        self.assertAlmostEqual(call_args[7], 180.0 / np.pi * self.incl)  # angle conversion
        self.assertEqual(call_args[8], frequency)  # frequency

        # Verify result format
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(self.time))

    def test_fitted_spectra_output(self):
        """Test fitted with spectra output."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc

        # Mock model_SEDs method
        mock_nulnus = np.random.rand(100, 300)  # frequency x time
        mock_gr_disc.model_SEDs.return_value = mock_nulnus

        kwargs = {
            'output_format': 'spectra'
        }

        # Mock lambda_to_nu and calc_kcorrected_properties
        mock_lambda_array = np.geomspace(100, 60000, 100)
        mock_frequency_array = np.geomspace(1e14, 1e16, 100)
        mock_time_array = np.geomspace(0.1, 3000, 300) * (1 + self.redshift)

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.lambda_to_nu', return_value=mock_frequency_array), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(mock_frequency_array, mock_time_array)):
            # Call function
            result = self.fitted(
                time=self.time, redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, **kwargs
            )

        # Verify result structure
        self.assertTrue(hasattr(result, 'time'))
        self.assertTrue(hasattr(result, 'lambdas'))
        self.assertTrue(hasattr(result, 'spectra'))

        # Verify fitted module was called
        mock_fitted.models.GR_disc.assert_called_once()
        mock_gr_disc.model_SEDs.assert_called_once()

    def test_fitted_pl_decay_flux_density(self):
        """Test fitted_pl_decay with flux_density output."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc

        # Mock model methods
        mock_plateau = np.array([1e30, 2e30, 3e30])
        mock_rise = np.array([0.5e30, 1e30, 1.5e30])
        mock_decay = np.array([0.3e30, 0.6e30, 0.9e30])

        mock_gr_disc.model_UV.return_value = mock_plateau
        mock_gr_disc.rise_model.return_value = mock_rise
        mock_gr_disc.decay_model.return_value = mock_decay

        # Test parameters
        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(frequency, self.time)):
            # Call function
            result = self.fitted_pl_decay(
                time=self.time, redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, log_L=self.log_L,
                t_decay=self.t_decay, p=self.p, log_T=self.log_T,
                sigma_t=self.sigma_t, t_peak=self.t_peak, **kwargs
            )

        # Verify fitted module was initialized with correct parameters
        mock_fitted.models.GR_disc.assert_called_once_with(decay_type='pl', rise=True)

        # Verify all three models were called
        mock_gr_disc.model_UV.assert_called_once()
        mock_gr_disc.rise_model.assert_called_once()
        mock_gr_disc.decay_model.assert_called_once()

        # Verify result
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(self.time))

    def test_fitted_exp_decay_flux_density(self):
        """Test fitted_exp_decay with flux_density output."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc

        # Mock model methods
        mock_plateau = np.array([1e30, 2e30, 3e30])
        mock_rise = np.array([0.5e30, 1e30, 1.5e30])
        mock_decay = np.array([0.3e30, 0.6e30, 0.9e30])

        mock_gr_disc.model_UV.return_value = mock_plateau
        mock_gr_disc.rise_model.return_value = mock_rise
        mock_gr_disc.decay_model.return_value = mock_decay

        # Test parameters
        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(frequency, self.time)):
            # Call function
            result = self.fitted_exp_decay(
                time=self.time, redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, log_L=self.log_L,
                t_decay=self.t_decay, log_T=self.log_T,
                sigma_t=self.sigma_t, t_peak=self.t_peak, **kwargs
            )

        # Verify fitted module was initialized with correct parameters
        mock_fitted.models.GR_disc.assert_called_once_with(decay_type='exp', rise=True)

        # Verify all three models were called
        mock_gr_disc.model_UV.assert_called_once()
        mock_gr_disc.rise_model.assert_called_once()
        mock_gr_disc.decay_model.assert_called_once()

        # Verify result
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(self.time))

    def test_fitted_multiple_frequencies(self):
        """Test fitted with multiple unique frequencies."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc

        # Mock model_UV to return different values for different calls
        mock_gr_disc.model_UV.side_effect = [
            np.array([1e30]), np.array([2e30]), np.array([3e30])  # For different frequencies
        ]

        # Test with multiple frequencies
        frequency = np.array([5e14, 6e14, 5e14])  # Two unique frequencies
        time_extended = np.array([1.0, 2.0, 3.0])

        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(frequency, time_extended)):
            # Call function
            result = self.fitted(
                time=time_extended, redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, **kwargs
            )

        # Verify model_UV was called multiple times for different frequencies
        self.assertEqual(mock_gr_disc.model_UV.call_count, 2)  # Two unique frequencies

        # Verify result
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), len(time_extended))

    def test_angle_conversion(self):
        """Test that inclination angle is correctly converted from radians to degrees."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc
        mock_gr_disc.model_UV.return_value = np.array([1e30, 2e30, 3e30])

        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        incl_radians = np.pi / 4  # 45 degrees

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(frequency, self.time)):
            # Call function
            self.fitted(
                time=self.time, redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=incl_radians, **kwargs
            )

        # Check that angle was converted correctly
        call_args = mock_gr_disc.model_UV.call_args[0]
        passed_angle = call_args[7]
        expected_angle = 180.0 / np.pi * incl_radians  # Should be 45.0
        self.assertAlmostEqual(passed_angle, expected_angle)

    def test_custom_cosmology(self):
        """Test that custom cosmology is used when provided."""
        custom_cosmology = MagicMock()
        custom_dl = MagicMock()
        custom_dl.cgs.value = 2e28
        custom_cosmology.luminosity_distance.return_value = custom_dl

        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc
        mock_gr_disc.model_UV.return_value = np.array([1e30])

        kwargs = {
            'output_format': 'flux_density',
            'frequency': 5e14,
            'cosmology': custom_cosmology
        }

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(5e14, np.array([1.0]))):
            # Call function
            self.fitted(
                time=np.array([1.0]), redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, **kwargs
            )

        # Verify custom cosmology was used
        custom_cosmology.luminosity_distance.assert_called_once_with(self.redshift)

    def test_parameter_passing_all_models(self):
        """Test that all parameters are correctly passed to the models."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc
        mock_gr_disc.model_UV.return_value = np.array([1e30])

        frequency = 5e14
        kwargs = {
            'output_format': 'flux_density',
            'frequency': frequency
        }

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(frequency, np.array([1.0]))):
            # Test fitted
            self.fitted(
                time=np.array([1.0]), redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, **kwargs
            )

        # Verify all parameters were passed correctly
        call_args = mock_gr_disc.model_UV.call_args[0]
        self.assertEqual(call_args[1], self.log_mh)
        self.assertEqual(call_args[2], self.a_bh)
        self.assertEqual(call_args[3], self.m_disc)
        self.assertEqual(call_args[4], self.r0)
        self.assertEqual(call_args[5], self.tvi)
        self.assertEqual(call_args[6], self.t_form)

    def test_other_output_formats(self):
        """Test fitted with other output formats using get_correct_output_format_from_spectra."""
        # Create mock fitted module
        mock_fitted = MagicMock()
        mock_gr_disc = MagicMock()
        mock_fitted.models.GR_disc.return_value = mock_gr_disc
        mock_gr_disc.model_SEDs.return_value = np.random.rand(100, 300)

        expected_result = np.array([20.0, 21.0, 22.0])

        kwargs = {
            'output_format': 'magnitude',
            'bands': ['g', 'r', 'i']
        }

        mock_lambda_array = np.geomspace(100, 60000, 100)
        mock_frequency_array = np.geomspace(1e14, 1e16, 100)
        mock_time_array = np.geomspace(0.1, 3000, 300) * (1 + self.redshift)

        with patch.dict('sys.modules', {'fitted': mock_fitted}), \
                patch('redback.transient_models.tde_models.cosmo', self.mock_cosmology), \
                patch('redback.transient_models.tde_models.lambda_to_nu', return_value=mock_frequency_array), \
                patch('redback.transient_models.tde_models.calc_kcorrected_properties',
                      return_value=(mock_frequency_array, mock_time_array)), \
                patch('redback.transient_models.tde_models.sed.get_correct_output_format_from_spectra',
                      return_value=expected_result):
            # Call function
            result = self.fitted(
                time=self.time, redshift=self.redshift, log_mh=self.log_mh,
                a_bh=self.a_bh, m_disc=self.m_disc, r0=self.r0, tvi=self.tvi,
                t_form=self.t_form, incl=self.incl, **kwargs
            )

        # Verify result
        np.testing.assert_array_equal(result, expected_result)

class TestArnettWithFeatures:
    """Simplified test suite for arnett_with_features function"""

    @pytest.fixture
    def basic_params(self):
        """Basic parameters for testing"""
        return {
            'time': np.array([1, 10, 20, 30]),
            'redshift': 0.01,
            'f_nickel': 0.6,
            'mej': 1.4,
            'kappa': 0.34,
            'kappa_gamma': 0.03,
            'vej': 2000,
            'temperature_floor': 3000
        }

    @patch('redback.utils.calc_kcorrected_properties')
    @patch('redback.transient_models.supernova_models.arnett_bolometric')
    @patch('redback.transient_models.supernova_models.cosmo')
    def test_magnitude_output_with_defaults(self, mock_cosmo, mock_lbol, mock_kcorr, basic_params):
        """Test magnitude output format with default features"""
        # Setup mocks
        mock_cosmo.luminosity_distance.return_value.cgs.value = 3.086e19
        mock_kcorr.return_value = (np.array([1e14, 1e15]), np.array([1, 10, 20, 30]))
        mock_lbol.return_value = np.array([1e42, 1e42, 1e41, 1e40])

        # Mock photosphere
        mock_photo = MagicMock()
        mock_photo.photosphere_temperature = np.array([8000, 7000, 6000, 5000])
        mock_photo.r_photosphere = np.array([1e14, 1.5e14, 2e14, 2.5e14])

        # Mock SED with proper astropy units
        mock_sed = MagicMock()
        mock_sed_instance = MagicMock()

        # Create mock flux_density with astropy units and .T attribute
        mock_flux_array = np.ones((100, 3000)) * 1e-3  # Shape: (freq, time)
        mock_flux_quantity = mock_flux_array * uu.erg / uu.cm ** 2 / uu.s / uu.Hz
        mock_sed_instance.flux_density = mock_flux_quantity
        mock_sed.return_value = mock_sed_instance

        with patch('redback.photosphere.TemperatureFloor', return_value=mock_photo):
            with patch('redback.sed.BlackbodyWithSpectralFeatures', mock_sed):
                with patch('redback.sed.get_correct_output_format_from_spectra',
                           return_value=np.array([18, 17, 18, 19])) as mock_get_format:
                    result = arnett_with_features(
                        output_format='magnitude',
                        bands='lsstg',
                        **basic_params
                    )

        # Verify result
        assert isinstance(result, np.ndarray)
        assert len(result) == 4  # Same as input time array
        assert all(15 < mag < 25 for mag in result)  # Reasonable magnitude range

        # Verify SED was called with feature_list
        mock_sed.assert_called_once()
        call_kwargs = mock_sed.call_args[1]
        assert 'feature_list' in call_kwargs
        assert 'evolution_mode' in call_kwargs
        assert call_kwargs['evolution_mode'] == 'smooth'

    @patch('redback.utils.calc_kcorrected_properties')
    @patch('redback.transient_models.supernova_models.arnett_bolometric')
    @patch('redback.transient_models.supernova_models.cosmo')
    def test_flux_density_output_with_defaults(self, mock_cosmo, mock_lbol, mock_kcorr, basic_params):
        """Test flux_density output format with default features"""
        # Setup mocks
        mock_cosmo.luminosity_distance.return_value.cgs.value = 3.086e19
        mock_kcorr.return_value = (np.array([1e14, 1e15]), np.array([1, 10, 20, 30]))
        mock_lbol.return_value = np.array([1e42, 1e42, 1e41, 1e40])

        # Mock photosphere
        mock_photo = MagicMock()
        mock_photo.photosphere_temperature = np.array([8000, 7000, 6000, 5000])
        mock_photo.r_photosphere = np.array([1e14, 1.5e14, 2e14, 2.5e14])

        # Mock SED with proper astropy units
        mock_sed = MagicMock()
        mock_sed_instance = MagicMock()

        # Create flux_density with proper units and conversion chain
        mock_flux_array = np.array([1.5, 2.0])  # mJy values
        mock_flux_quantity = mock_flux_array * uu.erg / uu.cm ** 2 / uu.s / uu.Hz

        # Mock the unit conversion chain
        mock_converted = MagicMock()
        mock_converted.value = mock_flux_array
        mock_flux_quantity.to = MagicMock(return_value=mock_converted)

        mock_sed_instance.flux_density = mock_flux_quantity
        mock_sed.return_value = mock_sed_instance

        with patch('redback.photosphere.TemperatureFloor', return_value=mock_photo):
            with patch('redback.sed.BlackbodyWithSpectralFeatures', mock_sed):
                result = arnett_with_features(
                    output_format='flux_density',
                    frequency=np.array([1e14, 1e15]),
                    **basic_params
                )

        # Verify result
        assert isinstance(result, np.ndarray)
        assert len(result) == 2  # Same as frequency array
        assert all(flux > 0 for flux in result)  # Positive flux values

        # Verify SED was called correctly
        mock_sed.assert_called_once()
        call_kwargs = mock_sed.call_args[1]
        assert 'feature_list' in call_kwargs
        assert 'evolution_mode' in call_kwargs

    @patch('redback.utils.calc_kcorrected_properties')
    @patch('redback.transient_models.supernova_models.arnett_bolometric')
    @patch('redback.transient_models.supernova_models.cosmo')
    def test_custom_features_make_difference(self, mock_cosmo, mock_lbol, mock_kcorr, basic_params):
        """Test that custom features produce different results than defaults"""
        # Setup mocks
        mock_cosmo.luminosity_distance.return_value.cgs.value = 3.086e19
        mock_kcorr.return_value = (np.array([1e14, 1e15]), np.array([1, 10, 20, 30]))
        mock_lbol.return_value = np.array([1e42, 1e42, 1e41, 1e40])

        # Mock photosphere
        mock_photo = MagicMock()
        mock_photo.photosphere_temperature = np.array([8000, 7000, 6000, 5000])
        mock_photo.r_photosphere = np.array([1e14, 1.5e14, 2e14, 2.5e14])

        # Create a mock SED that returns different values based on feature_list
        call_count = 0

        def mock_sed_factory(*args, **kwargs):
            nonlocal call_count
            mock_sed_instance = MagicMock()

            feature_list = kwargs.get('feature_list', [])

            if len(feature_list) == 3:  # Default features
                flux_values = np.array([1.0, 1.5])
            else:  # Custom features (should be 1 feature)
                flux_values = np.array([0.8, 1.2])  # Different values

            # Create proper astropy quantity
            mock_flux_quantity = flux_values * uu.erg / uu.cm ** 2 / uu.s / uu.Hz
            mock_converted = MagicMock()
            mock_converted.value = flux_values
            mock_flux_quantity.to = MagicMock(return_value=mock_converted)
            mock_sed_instance.flux_density = mock_flux_quantity

            call_count += 1
            return mock_sed_instance

        with patch('redback.photosphere.TemperatureFloor', return_value=mock_photo):

            # Test with default features (no custom params)
            with patch('redback.sed.BlackbodyWithSpectralFeatures', side_effect=mock_sed_factory):
                result_default = arnett_with_features(
                    output_format='flux_density',
                    frequency=np.array([1e14, 1e15]),
                    **basic_params
                )

            # Reset call count
            call_count = 0

            # Test with custom feature
            with patch('redback.sed.BlackbodyWithSpectralFeatures', side_effect=mock_sed_factory):
                result_custom = arnett_with_features(
                    output_format='flux_density',
                    frequency=np.array([1e14, 1e15]),
                    rest_wavelength_feature_1=6355.0,
                    sigma_feature_1=400.0,
                    amplitude_feature_1=-0.6,  # Strong absorption
                    t_start_feature_1=0,
                    t_end_feature_1=30,
                    use_default_features=False,
                    **basic_params
                )

        # Verify results are different
        assert not np.allclose(result_default, result_custom)
        assert len(result_default) == len(result_custom) == 2

    def test_feature_parameter_parsing(self, basic_params):
        """Test that feature parameters are correctly parsed"""
        with patch('redback.transient_models.supernova_models.build_spectral_feature_list') as mock_build:
            mock_build.return_value = []

            with patch('redback.utils.calc_kcorrected_properties'):
                with patch('redback.transient_models.supernova_models.arnett_bolometric'):
                    with patch('redback.transient_models.supernova_models.cosmo'):
                        with patch('redback.photosphere.TemperatureFloor'):
                            with patch('redback.sed.BlackbodyWithSpectralFeatures') as mock_sed:
                                # Create proper mock
                                mock_sed_instance = MagicMock()
                                flux_values = np.array([1.0])
                                mock_flux_quantity = flux_values * uu.erg / uu.cm ** 2 / uu.s / uu.Hz
                                mock_converted = MagicMock()
                                mock_converted.value = flux_values
                                mock_flux_quantity.to = MagicMock(return_value=mock_converted)
                                mock_sed_instance.flux_density = mock_flux_quantity
                                mock_sed.return_value = mock_sed_instance

                                arnett_with_features(
                                    output_format='flux_density',
                                    frequency=np.array([1e14]),
                                    rest_wavelength_feature_1=6355.0,
                                    sigma_feature_1=400.0,
                                    amplitude_feature_1=-0.4,
                                    t_start_feature_1=0,
                                    t_end_feature_1=30,
                                    evolution_mode='sharp',
                                    **basic_params
                                )

        # Verify build_spectral_feature_list was called with the right parameters
        mock_build.assert_called_once()
        call_kwargs = mock_build.call_args[1]

        assert call_kwargs['rest_wavelength_feature_1'] == 6355.0
        assert call_kwargs['sigma_feature_1'] == 400.0
        assert call_kwargs['amplitude_feature_1'] == -0.4
        assert call_kwargs['t_start_feature_1'] == 0
        assert call_kwargs['t_end_feature_1'] == 30
        assert call_kwargs['evolution_mode'] == 'sharp'

class TestCosmologicalCorrections(unittest.TestCase):
    """
    Test that transient models correctly apply cosmological corrections.

    Key physics being tested:
    - F_ν,obs = (1+z) * L_ν,rest / (4π d_L²)   [Hogg 2002, eq 6]
    """

    def test_flux_density_redshift_correction(self):
        """
        Test that flux_density output has the correct cosmological scaling.

        Evaluates the same source at two different redshifts at the same rest-frame
        time and frequency. The flux ratio should follow:
        F_ν(z2)/F_ν(z1) = (d_L,z1/d_L,z2)² × (1+z2)/(1+z1)
        """
        from redback.transient_models.supernova_models import arnett
        from astropy.cosmology import Planck18 as cosmo
        
        z1 = 0.05
        z2 = 0.15
        
        # Same rest-frame conditions
        t_rest = 15.0
        nu_rest = 5e14  # Hz
        
        params = {
            'f_nickel': 0.1,
            'mej': 5.0,
            'kappa': 0.1,
            'kappa_gamma': 0.01,
            'vej': 10000,
            'temperature_floor': 3000,
            'output_format': 'flux_density'
        }
        
        # Evaluate at observer-frame times and frequencies
        fd_z1 = arnett(time=np.array([t_rest * (1 + z1)]), redshift=z1, 
                      frequency=nu_rest / (1 + z1), **params)[0]
        fd_z2 = arnett(time=np.array([t_rest * (1 + z2)]), redshift=z2,
                      frequency=nu_rest / (1 + z2), **params)[0]
        
        d_L_z1 = cosmo.luminosity_distance(z1).cgs.value
        d_L_z2 = cosmo.luminosity_distance(z2).cgs.value
        
        observed_ratio = fd_z2 / fd_z1
        
        # Expected ratio: F_nu_obs = (1+z) * L_nu / (4pi dL^2), Hogg 2002 eq 6
        expected_ratio = (d_L_z1 / d_L_z2)**2 * ((1 + z2) / (1 + z1))

        # Should match within 2% (allowing for small numerical errors)
        relative_diff = abs(observed_ratio - expected_ratio) / expected_ratio

        self.assertLess(relative_diff, 0.02,
            f"Flux density ratio doesn't match expected cosmological scaling. "
            f"Observed: {observed_ratio:.6f}, Expected: {expected_ratio:.6f}, "
            f"Difference: {relative_diff:.2%}.")
    
    def test_spectra_redshift_correction(self):
        """
        Test that spectra output has the (1+z) correction.
        
        Similar to flux_density test but for spectra output format.
        """
        from redback.transient_models.supernova_models import arnett
        from astropy.cosmology import Planck18 as cosmo
        
        z1 = 0.05
        z2 = 0.15
        
        # Same rest-frame time
        t_rest = 15.0
        
        params = {
            'f_nickel': 0.1,
            'mej': 5.0,
            'kappa': 0.1,
            'kappa_gamma': 0.01,
            'vej': 10000,
            'temperature_floor': 3000,
            'output_format': 'spectra',
            'lambda_array': np.array([5000.0])  # Single wavelength for simplicity
        }
        
        result_z1 = arnett(time=np.array([t_rest * (1 + z1)]), redshift=z1, **params)
        result_z2 = arnett(time=np.array([t_rest * (1 + z2)]), redshift=z2, **params)
        
        # Get median flux values (avoiding zeros)
        flux_z1 = np.median(result_z1.spectra.value[result_z1.spectra.value > 0])
        flux_z2 = np.median(result_z2.spectra.value[result_z2.spectra.value > 0])
        
        d_L_z1 = cosmo.luminosity_distance(z1).cgs.value
        d_L_z2 = cosmo.luminosity_distance(z2).cgs.value
        
        observed_ratio = flux_z2 / flux_z1
        
        # Expected ratio: f_lambda_obs = L_lambda / (4pi dL^2 (1+z)), Hogg 2002 eq 6
        expected_ratio = (d_L_z1 / d_L_z2)**2 * ((1 + z2) / (1 + z1))
        
        # More lenient tolerance for spectra due to K-corrections and spectral shape changes
        relative_diff = abs(observed_ratio - expected_ratio) / expected_ratio
        
        self.assertLess(relative_diff, 0.5,
            f"Spectra ratio deviates too much from expected cosmological scaling. "
            f"Observed: {observed_ratio:.6f}, Expected: {expected_ratio:.6f}, "
            f"Difference: {relative_diff:.2%}. Possible missing (1+z) correction.")
    
    def test_spectra_observer_frame_output(self):
        """
        Test that spectra output returns observer-frame quantities.
        
        Output should have:
        - Times in observer frame (t_obs = t_rest × (1+z))
        - Wavelengths in observer frame (λ_obs = λ_rest × (1+z))
        - Spectra in observer-frame units (erg/cm²/s/Angstrom)
        """
        from redback.transient_models.supernova_models import arnett
        
        z = 0.3
        time = np.array([10.0, 20.0, 30.0])  # observer frame days
        
        result = arnett(
            time=time,
            redshift=z,
            f_nickel=0.1,
            mej=5.0,
            kappa=0.1,
            kappa_gamma=0.01,
            vej=10000,
            temperature_floor=3000,
            output_format='spectra'
        )
        
        # Check units
        self.assertEqual(result.spectra.unit, uu.erg / (uu.Angstrom * uu.s * uu.cm**2),
                        "Spectra has wrong units")
        
        # Check that times are positive and finite
        self.assertTrue(np.all(result.time > 0), "Times should be positive")
        self.assertTrue(np.all(np.isfinite(result.time)), "Times should be finite")
        
        # Check that wavelengths are in reasonable range
        self.assertGreater(np.min(result.lambdas), 50, "Wavelengths too small")
        self.assertLess(np.max(result.lambdas), 200000, "Wavelengths too large")
        
        # Check that spectra values are physical (non-negative, finite)
        self.assertTrue(np.all(result.spectra.value >= 0), "Spectra should be non-negative")
        self.assertTrue(np.all(np.isfinite(result.spectra.value)), "Spectra should be finite")

class TestOptimalTimeArray(unittest.TestCase):
    """Test suite for the get_optimal_time_array utility function."""

    def test_kilonova_long_time_diffusion_converges(self):
        from redback.transient_models.kilonova_models import _one_component_kilonova_model
        time = np.geomspace(0.01, 7e6, 500)
        fine_time = np.geomspace(0.01, 7e6, 499 * 32 + 1)
        for mass, velocity, opacity in ((0.001, 0.4, 0.1), (0.02, 0.2, 1),
                                        (0.1, 0.1, 30)):
            with self.subTest(mass=mass, velocity=velocity, opacity=opacity):
                coarse = _one_component_kilonova_model(time, mass, velocity, opacity)[0]
                fine = _one_component_kilonova_model(fine_time, mass, velocity, opacity)[0][::32]
                self.assertTrue(np.all(np.isfinite(coarse)))
                self.assertTrue(np.all(coarse >= 0))
                mask = time > 8640
                np.testing.assert_allclose(coarse[mask], fine[mask], rtol=1e-3)

    def test_two_component_kilonova_after_six_days(self):
        from redback.transient_models.kilonova_models import two_component_kilonova_model
        time = np.array([7., 15., 30., 60.])
        parameters = dict(redshift=0.01, mej_1=0.02, vej_1=0.2, kappa_1=1.,
                          temperature_floor_1=3000., mej_2=0.04, vej_2=0.1,
                          kappa_2=10., temperature_floor_2=2000.)
        flux = two_component_kilonova_model(
            time, output_format='flux_density', frequency=5e14, **parameters)
        self.assertTrue(np.all(np.isfinite(flux)))
        self.assertTrue(np.all(flux > 0))
        self.assertTrue(np.all(np.diff(flux) < 0))
        spectra = two_component_kilonova_model(time, output_format='spectra', **parameters)
        self.assertGreater(spectra.time[-1], 60 * 86400)

    def test_kilonova_diffusion_matches_arnett_calculation(self):
        from redback.transient_models.kilonova_models import _kilonova_diffusion_luminosity

        # Analytic solution of dL/dx + L = 2 + x, L(0) = 0.
        time = np.r_[0.0, np.geomspace(1.0e-2, 7e6, 500)]
        diffusion_timescale = 4.0e4
        x = (time / diffusion_timescale) ** 2
        thermalised_luminosity = 2.0 + x
        expected = x - np.expm1(-x)

        actual = _kilonova_diffusion_luminosity(
            time, thermalised_luminosity, diffusion_timescale
        )

        np.testing.assert_allclose(actual, expected, rtol=2.0e-14)

    def test_kilonova_diffusion_recovers_constant_heating(self):
        from redback.transient_models.kilonova_models import _kilonova_diffusion_luminosity

        time = np.r_[0.0, np.geomspace(1e-2, 7e6, 500)]
        heating = np.ones_like(time)

        luminosity = _kilonova_diffusion_luminosity(
            time, heating, diffusion_timescale=2.0)

        np.testing.assert_allclose(luminosity, -np.expm1(-(time / 2.0) ** 2),
                                   rtol=1e-12, atol=1e-15)

    def test_kilonova_diffusion_is_finite_for_extreme_valid_prior(self):
        import warnings
        import redback

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=RuntimeWarning)
            flux_density = redback.transient_models.kilonova_models.one_component_kilonova_model(
                np.array([0.5, 1.0, 2.0]), redshift=0.05, mej=0.01, vej=0.4, kappa=1.0,
                temperature_floor=1000, output_format='flux_density', frequency=6e14)

        self.assertTrue(np.all(np.isfinite(flux_density)))
        self.assertTrue(np.all(flux_density >= 0.0))

    def test_kilonova_diffusion_does_not_propagate_late_nan_backwards(self):
        from redback.transient_models.kilonova_models import _kilonova_diffusion_luminosity

        time = np.geomspace(1.0e-2, 2.0e5, 200)
        thermalised_luminosity = 1.0e42 * np.exp(-time / 1.0e5)
        finite_result = _kilonova_diffusion_luminosity(
            time, thermalised_luminosity, 4.0e5
        )
        thermalised_luminosity[150:] = np.nan

        result = _kilonova_diffusion_luminosity(
            time, thermalised_luminosity, 4.0e5
        )

        np.testing.assert_allclose(result[:150], finite_result[:150])
        self.assertTrue(np.all(np.isnan(result[150:])))

    def test_kilonova_diffusion_is_invalid_from_nonfinite_first_input(self):
        from redback.transient_models.kilonova_models import _kilonova_diffusion_luminosity

        time = np.geomspace(1.0e-2, 2.0e5, 200)
        thermalised_luminosity = 1.0e42 * np.exp(-time / 1.0e5)
        thermalised_luminosity[0] = np.nan

        result = _kilonova_diffusion_luminosity(
            time, thermalised_luminosity, 4.0e5
        )

        self.assertTrue(np.all(np.isnan(result)))
    
    def test_basic_functionality(self):
        """Test that the function returns an array of the correct length."""
        from redback.utils import get_optimal_time_array
        
        time_array = get_optimal_time_array(1e-2, 7e6, 500)
        
        # Should return approximately the requested number of points
        self.assertGreater(len(time_array), 450)
        self.assertLess(len(time_array), 550)
        
        # Should be monotonically increasing
        self.assertTrue(np.all(np.diff(time_array) > 0))
        
        # Should span the full range
        self.assertAlmostEqual(time_array[0], 1e-2, places=10)
        self.assertAlmostEqual(time_array[-1], 7e6, places=5)
    
    def test_with_user_times(self):
        """Test that providing user_times concentrates points in that range."""
        from redback.utils import get_optimal_time_array
        
        # User wants to evaluate at 0.1-5 days (in seconds)
        user_times = np.geomspace(0.1, 5, 100) * 86400
        
        time_array = get_optimal_time_array(1e-2, 7e6, 500, user_times=user_times)
        
        # Count how many points are in the user range
        user_min, user_max = np.min(user_times), np.max(user_times)
        in_range = np.sum((time_array >= user_min) & (time_array <= user_max))
        
        # Should have at least 50% of points in user range (targeting 70%)
        self.assertGreater(in_range, 250, 
                          f"Only {in_range}/500 points in user range, expected > 250")
    
    def test_kilonova_convergence_short_range(self):
        """Test convergence for typical kilonova observations (0.1-5 days)."""
        import redback
        
        tts = np.geomspace(0.1, 5, 100)
        
        # Test with default resolution
        mags_default = redback.transient_models.kilonova_models.one_component_kilonova_model(
            tts, redshift=0.1, mej=0.02, vej=0.1, kappa=2,
            temperature_floor=1000, output_format='magnitude', bands='sdssr')
        
        # Test with high resolution
        mags_high = redback.transient_models.kilonova_models.one_component_kilonova_model(
            tts, redshift=0.1, mej=0.02, vej=0.1, kappa=2,
            temperature_floor=1000, output_format='magnitude', bands='sdssr',
            dense_resolution=5000)
        
        # Check convergence
        max_diff = np.max(np.abs(mags_default - mags_high))
        
        # Should converge to better than 10 millimag for typical range
        self.assertLess(max_diff, 0.01, 
                       f"Kilonova model not converged: max diff = {max_diff*1000:.2f} millimag")

    def test_zero_mass_kilonova_component_returns_zero_flux(self):
        """A zero-mass kilonova component should produce no emission, not NaNs."""
        import redback

        times = np.array([1.0, 2.0, 3.0])
        lbol, temperature, radius = redback.transient_models.kilonova_models._one_component_kilonova_model(
            time=times * 86400, mej=0.0, vej=0.2, kappa=10.0, temperature_floor=1000)
        flux_density = redback.transient_models.kilonova_models.one_component_kilonova_model(
            times, redshift=0.05, mej=0.0, vej=0.2, kappa=10.0,
            temperature_floor=1000, output_format='flux_density', frequency=6e14)

        self.assertTrue(np.all(lbol == 0))
        self.assertTrue(np.all(radius == 0))
        self.assertTrue(np.all(temperature == 1000))
        self.assertTrue(np.all(np.isfinite(flux_density)))
        self.assertTrue(np.all(flux_density == 0))
    
    def test_kilonova_convergence_extended_range(self):
        """Test convergence for extended kilonova observations (0.1-10 days)."""
        import redback
        
        tts = np.geomspace(0.1, 10, 100)
        
        # Test with default resolution
        mags_default = redback.transient_models.kilonova_models.one_component_kilonova_model(
            tts, redshift=0.1, mej=0.02, vej=0.1, kappa=2,
            temperature_floor=1000, output_format='magnitude', bands='sdssr')
        
        # Test with high resolution
        mags_high = redback.transient_models.kilonova_models.one_component_kilonova_model(
            tts, redshift=0.1, mej=0.02, vej=0.1, kappa=2,
            temperature_floor=1000, output_format='magnitude', bands='sdssr',
            dense_resolution=5000)
        
        # Check convergence
        max_diff = np.max(np.abs(mags_default - mags_high))
        
        # Should converge to better than 20 millimag for extended range
        self.assertLess(max_diff, 0.02, 
                       f"Kilonova model not converged for extended range: max diff = {max_diff*1000:.2f} millimag")
    
    def test_different_time_units(self):
        """Test that the function works for different time ranges."""
        from redback.utils import get_optimal_time_array
        
        # Test for supernova-like range (days)
        time_array_days = get_optimal_time_array(0.1, 3000, 300, time_units='days')
        self.assertEqual(len(time_array_days), 300)
        self.assertAlmostEqual(time_array_days[0], 0.1, places=10)
        self.assertAlmostEqual(time_array_days[-1], 3000, places=5)
        
        # Test for magnetar-like range (seconds)
        time_array_secs = get_optimal_time_array(1e-4, 1e8, 500, time_units='seconds')
        self.assertGreater(len(time_array_secs), 450)
        self.assertLess(len(time_array_secs), 550)
    
    def test_resolution_scaling(self):
        """Test that higher resolution gives more points and better spacing."""
        from redback.utils import get_optimal_time_array
        
        user_times = np.geomspace(0.1, 5, 100) * 86400
        
        time_array_300 = get_optimal_time_array(1e-2, 7e6, 300, user_times=user_times)
        time_array_1000 = get_optimal_time_array(1e-2, 7e6, 1000, user_times=user_times)
        
        # Higher resolution should give more total points
        self.assertLess(len(time_array_300), len(time_array_1000))
        
        # Higher resolution should have smaller max spacing in user range
        user_min, user_max = np.min(user_times), np.max(user_times)
        
        mask_300 = (time_array_300 >= user_min) & (time_array_300 <= user_max)
        mask_1000 = (time_array_1000 >= user_min) & (time_array_1000 <= user_max)
        
        if np.sum(mask_300) > 1 and np.sum(mask_1000) > 1:
            max_spacing_300 = np.max(np.diff(time_array_300[mask_300]))
            max_spacing_1000 = np.max(np.diff(time_array_1000[mask_1000]))
            
            self.assertLess(max_spacing_1000, max_spacing_300,
                           "Higher resolution should have smaller spacing")


class TestTransientModelNumericalStability(unittest.TestCase):
    """Regression tests for model/prior draws that previously produced NaNs."""

    def test_afterglow_kilonova_sed_flux_density_is_finite(self):
        time = np.array([0.5, 1.5, 3.0])
        kwargs = dict(
            redshift=0.05, av=0.2, thv=0.2, loge0=50.0, thc=0.05, logn0=-2.0,
            p=2.3, logepse=-1.0, logepsb=-2.0, ksin=1.0, g0=300.0,
            mej_1=0.02, vej_1=0.2, kappa_1=5.0, temperature_floor_1=1000.0,
            mej_2=0.02, vej_2=0.25, kappa_2=10.0, temperature_floor_2=1000.0,
            mej_3=0.02, vej_3=0.3, kappa_3=15.0, temperature_floor_3=1000.0,
            kappa_gamma=10.0, output_format='flux_density', frequency=np.ones(3) * 6e14)

        output = redback.model_library.all_models_dict['afterglow_kilonova_sed'](time, **kwargs)

        self.assertEqual(len(time), len(output))
        self.assertTrue(np.all(np.isfinite(output)))

    def test_thermal_synchrotron_extreme_prior_draw_is_finite(self):
        time = np.array([0.2, 1.0, 3.0])
        kwargs = dict(
            redshift=2.068279212864429, logn0=1.6796210543292478,
            v0=0.42891881955200695, logr0=14.209123467751697,
            eta=0.49802061185912183, logepse=-4.662509081101716,
            logepsb=-4.46987665267008, xi=0.8885680613936605,
            p=2.1079249945557677, output_format='flux_density',
            frequency=np.ones(3) * 6e14)

        output = redback.model_library.all_models_dict['thermal_synchrotron_fluxdensity'](time, **kwargs)

        self.assertEqual(len(time), len(output))
        self.assertTrue(np.all(np.isfinite(output)))

    def test_blackbody_wien_tail_does_not_warn_or_return_nan(self):
        import warnings
        import redback.sed as sed

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            output = sed.blackbody_to_flux_density(
                temperature=np.array([1.0]), r_photosphere=np.array([1e15]),
                dl=1e27, frequency=np.array([1e20]))

        self.assertEqual(len(caught), 0)
        self.assertTrue(np.all(np.isfinite(output.value)))

    def test_bpl_cooling_envelope_magnitude_stitching_is_finite(self):
        import warnings

        time = np.array([0.2, 1.0, 3.0])
        kwargs = dict(
            redshift=1.0386215947148276, peak_time=11.100090273832208,
            alpha_1=2.5582969363027157, alpha_2=-2.918675912538071,
            mbh_6=0.5435580385713842, stellar_mass=2.796277334399519,
            eta=0.04227850439530022, alpha=0.8485269532649637,
            beta=3.992058782890639, output_format='magnitude',
            frequency=np.ones(3) * 6e14, bands=['ztfg'] * 3)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            output = redback.model_library.all_models_dict['bpl_cooling_envelope'](time, **kwargs)

        self.assertEqual(len(caught), 0)
        self.assertEqual(len(time), len(output))
        self.assertTrue(np.all(np.isfinite(output)))

    def test_smooth_cooling_envelope_bolometric_stitching_is_finite(self):
        import warnings

        time = np.array([0.2, 1.0, 3.0])
        kwargs = dict(
            peak_time=0.2502146035387994, alpha_1=0.804183381418674,
            alpha_2=-1.1223519728358182, smoothing_factor=0.8166941940248766,
            mbh_6=0.11191089396239345, stellar_mass=1.3604488550258733,
            eta=0.01372041460322567, alpha=0.13895602446317007,
            beta=2.8216404824467984, output_format='magnitude',
            frequency=np.ones(3) * 6e14, bands=['ztfg'] * 3)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            output = redback.model_library.all_models_dict[
                'smooth_exponential_powerlaw_cooling_envelope_bolometric'](time, **kwargs)

        self.assertEqual(len(caught), 0)
        self.assertEqual(len(time), len(output))
        self.assertTrue(np.all(np.isfinite(output)))


class TestNickelMixingGridAndDiffusion(unittest.TestCase):
    """Physical invariants and limiting cases of the nickel-mixing model."""

    parameters = dict(
        mej=5.0, esn=1.0, kappa=0.2, kappa_gamma=0.027,
        f_nickel=0.07, f_mixing=0.2, temperature_floor=1000.0,
        mass_len=400, dense_resolution=800, stop_time=150.0)

    def test_grid_conserves_mass_energy_and_nickel(self):
        from redback.constants import solar_mass
        from redback.transient_models.supernova_models import _build_nickelmixing_grid

        grid = _build_nickelmixing_grid(
            vmin=900.0, esn=1.0, mej=5.0, f_nickel=0.07,
            f_mixing=0.2, mass_len=200, vmax=250000.0)
        kinetic_energy = 0.5 * np.sum(
            grid.mass * solar_mass * grid.velocity_cgs ** 2)
        self.assertAlmostEqual(np.sum(grid.mass), 5.0, places=12)
        self.assertAlmostEqual(kinetic_energy / 1e51, 1.0, places=12)
        self.assertAlmostEqual(np.sum(grid.nickel_mass), 0.35, places=12)
        self.assertLessEqual(np.max(grid.nickel_mass / grid.mass), 1.0)

    def test_mixing_is_an_enclosed_mass_coordinate(self):
        from redback.transient_models.supernova_models import _build_nickelmixing_grid

        grid = _build_nickelmixing_grid(
            vmin=900.0, esn=1.0, mej=5.0, f_nickel=0.07,
            f_mixing=0.2, mass_len=200, vmax=250000.0)
        nickel_support = grid.mass[grid.nickel_mass > 0]
        boundary_nickel = grid.nickel_mass[grid.nickel_mass > 0][-1]
        boundary_mass = nickel_support[-1]
        self.assertGreaterEqual(np.sum(nickel_support), 1.0)
        self.assertLess(np.sum(nickel_support) - boundary_mass, 1.0)
        self.assertLess(boundary_nickel, 0.35 * boundary_mass)

    def test_invalid_nickel_fraction_raises(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        with self.assertRaisesRegex(ValueError, "f_nickel <= f_mixing"):
            nickelmixing_bolometric(
                np.linspace(1.0, 20.0, 10), **{
                    **self.parameters, 'f_nickel': 0.3, 'f_mixing': 0.2})

    def test_zero_nickel_has_zero_luminosity_and_radius(self):
        from redback.transient_models.supernova_models import _nickelmixing

        output = _nickelmixing(
            np.geomspace(0.01, 20.0, 80) * 86400.0,
            **{**self.parameters, 'f_nickel': 0.0})

        np.testing.assert_array_equal(output.lbol, 0.0)
        np.testing.assert_array_equal(output.r_photosphere, 0.0)
        np.testing.assert_array_equal(output.v_photosphere, 0.0)

    def test_nearly_singular_inner_profile_integral_is_finite(self):
        from redback.transient_models.supernova_models import _power_integral

        result = _power_integral(0.0, 0.5, -1.0 + 1e-8)

        self.assertTrue(np.isfinite(result))

    def test_exponential_underflowing_tail_remains_finite(self):
        from redback.transient_models.supernova_models import _build_nickelmixing_grid

        from redback.constants import km_cgs, solar_mass

        grid = _build_nickelmixing_grid(
            vmin=1.0, esn=0.4, mej=100.0, f_nickel=0.07,
            f_mixing=0.2, mass_len=400, vmax=250000.0,
            density_profile='exponential')

        # The grid stops at 12 exponential velocity scales, so the tail no
        # longer underflows to empty shells.
        self.assertTrue(np.all(np.isfinite(grid.velocity)))
        self.assertEqual(np.count_nonzero(grid.mass == 0.0), 0)
        velocity_scale = np.sqrt(0.4e51 / (6.0 * 100.0 * solar_mass)) / km_cgs
        self.assertLess(grid.velocity_edges_cgs[-1] / km_cgs, 13.0 * velocity_scale)

    def test_nonfinite_density_indices_raise(self):
        from redback.transient_models.supernova_models import _build_nickelmixing_grid

        for parameter in ('delta', 'n', 'beta'):
            with self.subTest(parameter=parameter):
                kwargs = {parameter: np.nan}
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    _build_nickelmixing_grid(
                        vmin=900.0, esn=1.0, mej=5.0, f_nickel=0.07,
                        f_mixing=0.2, mass_len=200, vmax=250000.0,
                        **kwargs)

    def test_default_power_law_grid_is_subluminal(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        luminosity = nickelmixing_bolometric(
            np.linspace(1.0, 20.0, 10),
            **{**self.parameters, 'density_profile': 'power_law'})

        self.assertTrue(np.all(np.isfinite(luminosity)))

    def test_superluminal_normalized_grid_raises(self):
        from redback.transient_models.supernova_models import _build_nickelmixing_grid

        with self.assertRaisesRegex(ValueError, "speed of light"):
            _build_nickelmixing_grid(
                vmin=900.0, esn=1.0, mej=5.0, f_nickel=0.07,
                f_mixing=0.2, mass_len=200, vmax=250000.0,
                density_profile='power_law')

    def test_obsolete_diffusion_scale_raises(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        with self.assertRaisesRegex(ValueError, "diffusion_scale is obsolete"):
            nickelmixing_bolometric(
                np.linspace(1.0, 20.0, 10), diffusion_scale=2.0,
                **self.parameters)

    @patch('redback.transient_models.supernova_models.logger')
    def test_deprecated_gray_opacity_alias_matches_new_option(self, logger):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.linspace(1.0, 20.0, 10)
        legacy = nickelmixing_bolometric(
            time, use_gray_opacity=False, **self.parameters)
        current = nickelmixing_bolometric(
            time, use_recombination_opacity=True, **self.parameters)

        logger.warning.assert_called_once_with(
            "use_gray_opacity is deprecated; use "
            "use_recombination_opacity=not use_gray_opacity instead.")
        np.testing.assert_array_equal(legacy, current)

    @patch('redback.transient_models.supernova_models.logger')
    def test_deprecated_gray_opacity_true_matches_constant_opacity(self, logger):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.linspace(1.0, 20.0, 10)
        legacy = nickelmixing_bolometric(
            time, use_gray_opacity=True, **self.parameters)
        current = nickelmixing_bolometric(
            time, use_recombination_opacity=False, **self.parameters)

        logger.warning.assert_called_once_with(
            "use_gray_opacity is deprecated; use "
            "use_recombination_opacity=not use_gray_opacity instead.")
        np.testing.assert_array_equal(legacy, current)

    def test_recombination_opacity_rejects_nonfinite_kappa_min(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        for kappa_min in (np.nan, np.inf, -np.inf, -1.0):
            with self.subTest(kappa_min=kappa_min):
                with self.assertRaisesRegex(ValueError, "kappa_min must be finite"):
                    nickelmixing_bolometric(
                        np.linspace(1.0, 20.0, 10),
                        use_recombination_opacity=True, kappa_min=kappa_min,
                        **self.parameters)

    def test_opacity_option_aliases_cannot_be_combined(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        with self.assertRaisesRegex(ValueError, "Specify only use_recombination_opacity"):
            nickelmixing_bolometric(
                np.linspace(1.0, 20.0, 10), use_gray_opacity=True,
                use_recombination_opacity=False, **self.parameters)

    def test_exponential_type_ia_has_physical_rise_time(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.linspace(0.5, 50.0, 200)
        luminosity = nickelmixing_bolometric(
            time, mej=1.4, esn=1.0, kappa=0.1, kappa_gamma=0.027,
            f_nickel=0.6 / 1.4, f_mixing=0.6 / 1.4,
            temperature_floor=1000.0, density_profile='exponential',
            mass_len=200, dense_resolution=800)
        peak_time = time[np.argmax(luminosity)]
        self.assertGreater(peak_time, 14.0)
        self.assertLess(peak_time, 20.0)

    def test_default_resolution_is_timestep_stable(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.geomspace(0.5, 120.0, 160)
        default = nickelmixing_bolometric(time, **self.parameters)
        high_resolution = nickelmixing_bolometric(
            time, **{**self.parameters, 'dense_resolution': 1600})
        mask = high_resolution > 0.01 * np.max(high_resolution)
        np.testing.assert_allclose(default[mask], high_resolution[mask], rtol=0.02)

    def test_default_resolution_is_shell_stable(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.geomspace(0.5, 120.0, 160)
        default = nickelmixing_bolometric(time, **self.parameters)
        high_resolution = nickelmixing_bolometric(
            time, **{**self.parameters, 'mass_len': 600})
        mask = high_resolution > 0.01 * np.max(high_resolution)
        np.testing.assert_allclose(default[mask], high_resolution[mask], rtol=0.02)

    def test_coupled_diffusion_time_stepping_is_second_order_accurate(self):
        # BDF2: the default 800-point grid agrees with an 8x finer grid to
        # well below a per cent (backward Euler was off by ~6% on the rise).
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.geomspace(0.5, 120.0, 160)
        default = nickelmixing_bolometric(time, **self.parameters)
        fine = nickelmixing_bolometric(
            time, **{**self.parameters, 'dense_resolution': 6400})
        mask = fine > 0.01 * np.max(fine)
        np.testing.assert_allclose(default[mask], fine[mask], rtol=0.005)

    def test_transparent_shell_photometry_converges_without_step_clamp(self):
        from redback.transient_models.supernova_models import nickelmixing

        time = np.array([1., 10., 100.])
        parameters = dict(mej=.5, esn=.4, kappa=.05, kappa_gamma=1e-4,
                          f_nickel=.001, f_mixing=.001, temperature_floor=100.,
                          redshift=.01, output_format='flux_density', frequency=1e14)
        coarse = nickelmixing(time, dense_resolution=800, **parameters)
        fine = nickelmixing(time, dense_resolution=6400, **parameters)
        self.assertTrue(np.all(np.isfinite(coarse)))
        self.assertTrue(np.all(np.isfinite(fine)))
        # The old timestep-limited escape shifted the transparent late flux.
        # Negligible pre-rise flux is not compared.
        np.testing.assert_allclose(coarse[1:], fine[1:], rtol=2e-4, atol=0.)

    def test_transport_options(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.geomspace(1.0, 120.0, 80)
        coupled = nickelmixing_bolometric(time, **self.parameters)
        explicit = nickelmixing_bolometric(
            time, **{**self.parameters, 'transport': 'coupled_diffusion'})
        leakage = nickelmixing_bolometric(
            time, **{**self.parameters, 'transport': 'shell_leakage'})
        np.testing.assert_array_equal(coupled, explicit)
        self.assertTrue(np.all(np.isfinite(leakage)))
        self.assertFalse(np.allclose(coupled, leakage, rtol=0.01))
        with self.assertRaises(ValueError):
            nickelmixing_bolometric(
                time, **{**self.parameters, 'transport': 'legacy'})
        with self.assertRaisesRegex(ValueError, "applies only"):
            nickelmixing_bolometric(
                time, **{**self.parameters, 'diffusion_beta': 13.8})

        with self.assertRaisesRegex(ValueError, "finite and positive"):
            nickelmixing_bolometric(
                time, **{**self.parameters, 'transport': 'shell_leakage',
                         'diffusion_beta': np.nan})

    def test_coupled_diffusion_requires_resolved_shell_grid(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.geomspace(1.0, 120.0, 80)
        with self.assertRaisesRegex(ValueError, "mass_len >= 100"):
            nickelmixing_bolometric(
                time, **{**self.parameters, 'mass_len': 99})

        luminosity = nickelmixing_bolometric(
            time, **{**self.parameters, 'mass_len': 99,
                     'transport': 'shell_leakage'})
        self.assertTrue(np.all(np.isfinite(luminosity)))

    def test_low_energy_exponential_ejecta_are_finite(self):
        # Out to the generic vmax the exponential tail held ~1e-30 of the
        # mass per shell and the coupled diffusion solve broke down.
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.geomspace(1.0, 120.0, 60)
        for esn, mej in ((0.4, 1.4), (0.2, 10.0)):
            with self.subTest(esn=esn, mej=mej):
                luminosity = nickelmixing_bolometric(
                    time, mej=mej, esn=esn, kappa=0.1, kappa_gamma=0.03,
                    f_nickel=0.3, f_mixing=0.6, temperature_floor=1000.0,
                    density_profile='exponential')
                self.assertTrue(np.all(np.isfinite(luminosity)))
                self.assertGreater(np.max(luminosity), 1e42)

    def test_coupled_diffusion_mixing_advances_the_peak(self):
        # Outward nickel diffuses out through less overlying mass.
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.linspace(1.0, 120.0, 600)
        central = nickelmixing_bolometric(time, **self.parameters)
        mixed = nickelmixing_bolometric(
            time, **{**self.parameters, 'f_mixing': 1.0})
        self.assertLess(time[np.argmax(mixed)], 0.6 * time[np.argmax(central)])


class TestNickelMixingConvergence(unittest.TestCase):
    parameters = dict(mej=5., esn=1., kappa=.2, kappa_gamma=.027,
                      f_nickel=.07, f_mixing=.2, temperature_floor=4000.)

    def evaluate(self, points, shells, transport, recombination, solver='extrapolated'):
        from redback.transient_models.supernova_models import _nickelmixing
        from redback.sed import blackbody_to_flux_density
        time = np.geomspace(.01, 150., 3201)[::3200 // (points - 1)]
        output = _nickelmixing(
            time * 86400, **self.parameters, mass_len=shells, transport=transport,
            use_recombination_opacity=recombination, opacity_solver=solver)
        flux = blackbody_to_flux_density(
            output.t_photosphere, output.r_photosphere, 1e27,
            np.array([4e14, 6e14])[:, None]).value
        values = np.vstack((output.lbol, flux))
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(values >= 0))
        return time, values

    @staticmethod
    def error(time, values, reference):
        mask = (reference > 1e-3 * reference.max(axis=1)[:, None]) & (time > 2.)
        return np.max(np.abs(2.5 * np.log10(values[mask] / reference[mask])))

    def test_timestep_convergence_for_both_transports_and_opacities(self):
        for transport in ('coupled_diffusion', 'shell_leakage'):
            for recombination in (False, True):
                with self.subTest(transport=transport, recombination=recombination):
                    _, reference = self.evaluate(3201, 200, transport, recombination, 'iterated')
                    errors = []
                    for points in (401, 801, 1601):
                        time, values = self.evaluate(points, 200, transport, recombination)
                        errors.append(self.error(time, values, reference[:, ::3200 // (points - 1)]))
                    # BDF2 with extrapolated opacity is second order; explicit
                    # shell leakage remains first order, including recombination.
                    ratio = .4 if transport == 'coupled_diffusion' else .6
                    self.assertLess(errors[1], ratio * errors[0])
                    self.assertLess(errors[2], ratio * errors[1])
                    self.assertLess(errors[2], .006)

    def test_shell_resolution_converges_for_both_transports_and_opacities(self):
        for transport in ('coupled_diffusion', 'shell_leakage'):
            for recombination in (False, True):
                with self.subTest(transport=transport, recombination=recombination):
                    time, reference = self.evaluate(1601, 800, transport, recombination)
                    errors = []
                    for shells in (100, 200, 400):
                        _, values = self.evaluate(1601, shells, transport, recombination)
                        errors.append(self.error(time, values, reference))
                    self.assertLess(errors[1], errors[0])
                    self.assertLess(errors[2], errors[1])
                    self.assertLess(errors[2], .02)

    def test_extrapolated_opacity_agrees_with_self_consistent_solve(self):
        for transport in ('coupled_diffusion', 'shell_leakage'):
            time, reference = self.evaluate(1601, 200, transport, True, 'iterated')
            _, prediction = self.evaluate(1601, 200, transport, True)
            self.assertLess(self.error(time, prediction, reference), .001)

    def test_extrapolated_opacity_uses_one_energy_solve_per_step(self):
        from scipy.linalg import solveh_banded
        from redback.transient_models.supernova_models import _nickelmixing
        times = np.geomspace(.01, 150., 100) * 86400
        with patch('redback.transient_models.supernova_models.solveh_banded',
                   wraps=solveh_banded) as solve:
            _nickelmixing(times, **self.parameters, mass_len=100,
                          use_recombination_opacity=True)
        self.assertEqual(solve.call_count, len(times) - 1)

    def test_invalid_opacity_options_raise(self):
        from redback.transient_models.supernova_models import _nickelmixing
        for options in ({'opacity_solver': 'unknown'}, {'kappa_min': 1.}):
            with self.assertRaises(ValueError):
                _nickelmixing(np.geomspace(1., 100., 10) * 86400,
                              **self.parameters, mass_len=100,
                              use_recombination_opacity=True, **options)


class TestNickelMixingOpacityConfiguration(unittest.TestCase):
    parameters = dict(mej=5., esn=1., kappa=.2, kappa_gamma=.027,
                      f_nickel=.07, f_mixing=.2, temperature_floor=4000., mass_len=100)
    time = np.geomspace(.01, 150., 401) * 86400

    def test_explicit_legacy_settings_preserve_defaults(self):
        from redback.transient_models.supernova_models import _nickelmixing
        for transport in ('coupled_diffusion', 'shell_leakage'):
            for solver in ('extrapolated', 'iterated'):
                with self.subTest(transport=transport, solver=solver):
                    settings = dict(transport=transport, opacity_solver=solver,
                                    use_recombination_opacity=True)
                    default = _nickelmixing(self.time, **self.parameters, **settings)
                    explicit = _nickelmixing(
                        self.time, **self.parameters, **settings,
                        recombination_temperature=4000., recombination_width=50000.)
                    np.testing.assert_array_equal(default.lbol, explicit.lbol)
                    np.testing.assert_array_equal(default.tau, explicit.tau)

    def test_transition_parameters_are_validated_when_enabled(self):
        from redback.transient_models.supernova_models import _nickelmixing
        for name in ('recombination_temperature', 'recombination_width'):
            for value in (0., -1., np.nan, np.inf, [500.]):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(
                        ValueError, name + ' must be finite and positive'):
                    _nickelmixing(self.time, **self.parameters,
                                  use_recombination_opacity=True, **{name: value})

    def test_disabled_recombination_is_unaffected(self):
        from redback.transient_models.supernova_models import _nickelmixing
        default = _nickelmixing(self.time, **self.parameters)
        configured = _nickelmixing(self.time, **self.parameters,
                                  recombination_temperature=6000., recombination_width=500.)
        np.testing.assert_array_equal(default.lbol, configured.lbol)
        np.testing.assert_array_equal(default.tau, configured.tau)

    def test_explicit_transition_is_independent_of_sed_floor(self):
        from redback.transient_models.supernova_models import _nickelmixing
        for transport in ('coupled_diffusion', 'shell_leakage'):
            settings = dict(use_recombination_opacity=True, transport=transport,
                            recombination_temperature=6000., recombination_width=2000.)
            cold = _nickelmixing(self.time, **{**self.parameters, 'temperature_floor': 100.}, **settings)
            warm = _nickelmixing(self.time, **{**self.parameters, 'temperature_floor': 8000.}, **settings)
            np.testing.assert_array_equal(cold.lbol, warm.lbol)
            np.testing.assert_array_equal(cold.tau, warm.tau)

    def test_configured_opacity_matches_formula(self):
        from redback.transient_models.supernova_models import _nickelmixing
        parameters = {**self.parameters, 'temperature_floor': 100.}
        constant = _nickelmixing(self.time, **parameters)
        for transition, width in ((4500., 2000.), (7000., 5000.)):
            with self.subTest(transition=transition, width=width):
                result = _nickelmixing(
                    self.time, **parameters, use_recombination_opacity=True,
                    opacity_solver='iterated', recombination_temperature=transition,
                    recombination_width=width)
                opacity = parameters['kappa'] * result.tau[0] / constant.tau[0]
                expected = .001 + .5 * (parameters['kappa'] - .001) * (
                    1 + np.tanh((result.t_photosphere - transition) / width))
                bright = result.lbol > .01 * result.lbol.max()
                np.testing.assert_allclose(opacity[bright], expected[bright], rtol=1e-7)


class TestNickelMixingRadioactiveDeposition(unittest.TestCase):
    """Late-time limits of gamma-ray leakage and local positron deposition."""

    parameters = dict(
        mej=1.4, esn=1.2, kappa=0.1, f_nickel=0.4, f_mixing=0.5,
        temperature_floor=1000.0, mass_len=100, dense_resolution=300,
        stop_time=300.0)
    time = np.linspace(200.0, 250.0, 6)
    nickel_mass = 1.4 * 0.4

    def _cobalt(self, fraction):
        return fraction * 1.45e43 * self.nickel_mass * np.exp(-self.time / 111.3)

    @staticmethod
    def _direct_ray_columns(source_radii, edges, mass, n_angles=8):
        from redback.constants import solar_mass

        directions, weights = np.polynomial.legendre.leggauss(n_angles)
        density = mass * solar_mass / (
            4.0 * np.pi / 3.0 * np.diff(edges ** 3))
        columns = np.zeros((len(source_radii), n_angles))
        for source_index, source_radius in enumerate(source_radii):
            for angle_index, direction in enumerate(directions):
                impact_squared = source_radius ** 2 * (1.0 - direction ** 2)
                outer_root = np.sqrt(edges[-1] ** 2 - impact_squared)
                path_end = -source_radius * direction + outer_root
                crossings = [0.0, path_end]
                for edge in edges[1:-1]:
                    discriminant = edge ** 2 - impact_squared
                    if discriminant <= 0:
                        continue
                    root = np.sqrt(discriminant)
                    crossings.extend((-source_radius * direction - root,
                                      -source_radius * direction + root))
                crossings = np.unique(
                    np.clip(np.asarray(crossings), 0.0, path_end))
                starts, stops = crossings[:-1], crossings[1:]
                midpoints = 0.5 * (starts + stops)
                radii = np.sqrt(
                    source_radius ** 2 + midpoints ** 2
                    + 2.0 * source_radius * midpoints * direction)
                shell_indices = np.clip(
                    np.searchsorted(edges, radii, side='right') - 1,
                    0, len(density) - 1)
                columns[source_index, angle_index] = np.sum(
                    density[shell_indices] * (stops - starts))
        return columns, weights / 2.0

    def test_angle_averaged_columns_match_uniform_sphere(self):
        from redback.constants import solar_mass
        from redback.transient_models.supernova_models import (
            _angle_averaged_gamma_columns)

        edges = np.linspace(0.0, 1.0, 201)
        velocity = 0.5 * (edges[:-1] + edges[1:])
        mass = np.diff(edges ** 3)
        columns, weights = _angle_averaged_gamma_columns(
            velocity=velocity, velocity_edges=edges, mass=mass, n_angles=8)
        direction = np.polynomial.legendre.leggauss(8)[0]
        index = 140
        radius = velocity[index]
        density = 3.0 * solar_mass / (4.0 * np.pi)
        expected = density * (
            np.sqrt(1.0 - radius ** 2 * (1.0 - direction ** 2))
            - radius * direction)

        np.testing.assert_allclose(columns[index], expected, rtol=1e-12)
        self.assertAlmostEqual(np.sum(weights), 1.0)

        radial_optical_depth = 0.8
        numerical_escape = np.sum(
            mass * np.sum(
                weights[None, :] * np.exp(
                    -radial_optical_depth * columns / density), axis=1))
        analytic_escape = 3.0 / (4.0 * radial_optical_depth) * (
            1.0 - 1.0 / (2.0 * radial_optical_depth ** 2)
            + (1.0 / radial_optical_depth
               + 1.0 / (2.0 * radial_optical_depth ** 2))
            * np.exp(-2.0 * radial_optical_depth))
        self.assertAlmostEqual(numerical_escape, analytic_escape, places=3)

    def test_columns_match_direct_nonuniform_ray_integration(self):
        from redback.transient_models.supernova_models import (
            _angle_averaged_gamma_columns, _build_nickelmixing_grid)

        grid = _build_nickelmixing_grid(
            vmin=900.0, esn=1.0, mej=5.0, f_nickel=0.07,
            f_mixing=0.2, mass_len=60, vmax=250000.0)
        source_index = 24
        source_radius = grid.velocity_cgs[source_index]
        edges = grid.velocity_edges_cgs
        expected, expected_weights = self._direct_ray_columns(
            np.array([source_radius]), edges, grid.mass)
        columns, _ = _angle_averaged_gamma_columns(
            velocity=np.array([source_radius]), velocity_edges=edges,
            mass=grid.mass, n_angles=8)

        np.testing.assert_allclose(columns, expected, rtol=1e-12)
        self.assertAlmostEqual(np.sum(expected_weights), 1.0)

    def test_eight_gamma_angles_are_converged(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        time = np.geomspace(5.0, 250.0, 100)
        eight_angles = nickelmixing_bolometric(
            time, kappa_gamma=0.03, gamma_ray_angles=8, **self.parameters)
        sixteen_angles = nickelmixing_bolometric(
            time, kappa_gamma=0.03, gamma_ray_angles=16, **self.parameters)
        mask = sixteen_angles > 0.01 * np.max(sixteen_angles)
        np.testing.assert_allclose(
            eight_angles[mask], sixteen_angles[mask], rtol=5e-3)

    def test_transparent_ejecta_retain_only_positrons(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        lbol = nickelmixing_bolometric(self.time, kappa_gamma=1e-8, **self.parameters)
        np.testing.assert_allclose(lbol, self._cobalt(0.032), rtol=0.05)

    def test_optically_thin_gamma_deposition_uses_local_column(self):
        from redback.constants import solar_mass
        from redback.transient_models.supernova_models import (
            _build_nickelmixing_grid, nickelmixing_bolometric)

        # Thin (tau <~ 0.1) but with the gamma-ray part ~half the positron
        # floor, so a wrong column (e.g. an extra factor of 3) changes it by >50%.
        kappa_gamma = 0.03
        lbol = nickelmixing_bolometric(self.time, kappa_gamma=kappa_gamma, **self.parameters)
        vmin = 0.2 * (2 * 1.2e51 / (1.4 * solar_mass)) ** 0.5 / 1e5
        grid = _build_nickelmixing_grid(
            vmin=vmin, esn=1.2, mej=1.4, f_nickel=0.4, f_mixing=0.5,
            mass_len=100, vmax=250000, delta=1.0, n=12.0)
        nickel_shells = grid.nickel_mass > 0
        columns, weights = self._direct_ray_columns(
            grid.velocity_cgs[nickel_shells], grid.velocity_edges_cgs,
            grid.mass, n_angles=8)
        seconds = self.time * 86400.0
        tau = kappa_gamma * columns[:, :, None] / seconds[None, None, :] ** 2
        deposition = 1.0 - np.sum(
            weights[None, :, None] * np.exp(-tau), axis=1)
        deposited = np.sum(
            grid.nickel_mass[nickel_shells, None] * deposition, axis=0)
        gamma_expected = self._cobalt(0.968) * deposited / self.nickel_mass
        # Radiated luminosity slightly lags the falling deposited power.
        np.testing.assert_allclose(lbol - self._cobalt(0.032), gamma_expected, rtol=0.2)

    def test_opaque_ejecta_retain_all_decay_energy(self):
        from redback.transient_models.supernova_models import nickelmixing_bolometric

        lbol = nickelmixing_bolometric(self.time, kappa_gamma=1e4, **self.parameters)
        nickel = 6.45e43 * self.nickel_mass * np.exp(-self.time / 8.8)
        np.testing.assert_allclose(lbol, self._cobalt(1.0) + nickel, rtol=0.05)


class _LoopedCutoffBlackbody(redback.sed.CutoffBlackbody):
    """Identical SED; a distinct class so tde_analytical takes its generic per-frequency loop."""


class TestTDEAnalyticalVectorisedSED(unittest.TestCase):
    """The vectorised CutoffBlackbody path must reproduce the per-frequency loop exactly."""

    def setUp(self):
        self.time = np.linspace(1, 120, 40)
        self.bands = np.array(["lsstg", "lsstr", "lssti", "lsstz"] * 10)
        self.priors = redback.priors.get_priors(model="tde_analytical")

    def test_magnitudes_match_loop(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            params = self.priors.sample()
            params["redshift"] = float(rng.uniform(0.02, 0.8))
            kwargs = dict(params, bands=self.bands, output_format="magnitude")
            fast = redback.transient_models.tde_models.tde_analytical(self.time, **kwargs)
            loop = redback.transient_models.tde_models.tde_analytical(
                self.time, sed=_LoopedCutoffBlackbody, **kwargs)
            np.testing.assert_allclose(fast, loop, rtol=1e-10, atol=1e-10)

    def test_spectra_match_loop(self):
        params = self.priors.sample()
        params["redshift"] = 0.1
        fast = redback.transient_models.tde_models.tde_analytical(
            self.time, output_format="spectra", **params)
        loop = redback.transient_models.tde_models.tde_analytical(
            self.time, output_format="spectra", sed=_LoopedCutoffBlackbody, **params)
        np.testing.assert_allclose(fast.spectra.value, loop.spectra.value, rtol=1e-12)

    def test_spectra_edge_case_wavelength_grids(self):
        """A single wavelength, or as many wavelengths as internal time steps (300), must still work."""
        params = self.priors.sample()
        params["redshift"] = 0.1
        for lambda_array in (np.array([5000.0]), np.geomspace(100, 60000, 300)):
            fast = redback.transient_models.tde_models.tde_analytical(
                self.time, output_format="spectra", lambda_array=lambda_array, **params)
            loop = redback.transient_models.tde_models.tde_analytical(
                self.time, output_format="spectra", lambda_array=lambda_array,
                sed=_LoopedCutoffBlackbody, **params)
            self.assertEqual(fast.spectra.shape, (300, len(lambda_array)))
            np.testing.assert_allclose(fast.spectra.value, loop.spectra.value, rtol=1e-12)


class TestShockCoolingEarlyTimes(unittest.TestCase):
    """Compare the first day of shock cooling with a direct evaluation of the analytic model."""
    time = np.array([0.03, 0.05, 0.1, 0.2, 0.4, 0.8, 3.])

    def test_morag_and_sapir_waxman(self):
        import astropy.units as uu
        from astropy.cosmology import Planck18
        from redback.sed import blackbody_to_flux_density
        from redback.transient_models import shock_powered_models as sp
        parameters = dict(v_shock=1e4, m_env=1., f_rho_m=5., radius=5., kappa=0.34)
        distance = Planck18.luminosity_distance(0.01).cgs.value
        for model, engine in [(sp.shockcooling_morag, sp._shockcooling_morag),
                              (sp.shockcooling_sapirandwaxman, sp._shockcooling_sapirandwaxman)]:
            output = engine(self.time / 1.01, 1e9, 1., 5., 5e13, 0.34)
            expected = 1.01 * blackbody_to_flux_density(
                output.t_photosphere, output.r_photosphere, distance, 6e14 * 1.01).to(uu.mJy).value
            flux = model(self.time, redshift=0.01, output_format='flux_density', frequency=6e14, **parameters)
            np.testing.assert_allclose(flux, expected, rtol=0.01)
            magnitude = model(self.time, redshift=0.01, output_format='magnitude', bands='sdssg', **parameters)
            offset = magnitude + 2.5 * np.log10(expected / 3.631e6)
            self.assertLess(np.ptp(offset), 0.1)

    def test_piro_magnitudes_before_two_hours(self):
        from redback.transient_models.shock_powered_models import shock_cooling
        parameters = dict(redshift=0.01, log10_mass=-1., log10_radius=13., log10_energy=50.)
        flux = shock_cooling(self.time[:4], output_format='flux_density', frequency=4.87e14, **parameters)
        magnitude = shock_cooling(self.time[:4], output_format='magnitude', bands='sdssr', **parameters)
        np.testing.assert_allclose(magnitude, -2.5 * np.log10(flux / 3.631e6), atol=0.05)

    def test_user_time_temp_takes_precedence(self):
        from redback.transient_models import shock_powered_models as sp
        parameters = dict(redshift=0.01, v_shock=1e4, m_env=1., f_rho_m=5., radius=5., kappa=0.34)
        custom_grid = np.linspace(0.05, 10., 25)
        coarse_grid = np.linspace(0.01, 60., 100)
        for model in (sp.shockcooling_morag, sp.shockcooling_sapirandwaxman):
            spec = model(self.time, output_format='spectra', time_temp=custom_grid, **parameters)
            np.testing.assert_allclose(spec.time, custom_grid * 1.01)
            default_fd = model(np.array([0.2]), output_format='flux_density', frequency=6e14, **parameters)
            custom_fd = model(np.array([0.2]), output_format='flux_density', frequency=6e14,
                              time_temp=coarse_grid, **parameters)
            self.assertGreater(custom_fd[0] / default_fd[0], 1.5)


class TestAfterglowSEDEarlyTimes(unittest.TestCase):

    def test_magnitudes_before_a_tenth_of_a_day(self):
        try:
            import afterglowpy  # noqa: F401
        except ImportError:
            self.skipTest('afterglowpy is not installed')
        from redback.transient_models.afterglow_models import afterglow_models_sed, tophat
        time = np.array([0.003, 0.01, 0.03, 0.1, 1.])
        parameters = dict(redshift=1., thv=0., loge0=52., thc=0.1, logn0=0., p=2.3, logepse=-1., logepsb=-2.,
                          ksin=1., g0=1000.)
        direct = tophat(time, output_format='magnitude', frequency=4.87e14, **parameters)
        banded = afterglow_models_sed(time, base_model='tophat', output_format='magnitude', bands='sdssr', **parameters)
        np.testing.assert_allclose(banded, direct, atol=0.03)

    def test_late_epochs_unchanged_when_early_times_included(self):
        try:
            import afterglowpy  # noqa: F401
        except ImportError:
            self.skipTest('afterglowpy is not installed')
        from redback.transient_models.afterglow_models import afterglow_models_sed
        late = np.array([0.5, 1., 5., 20., 50.])
        with_early = np.concatenate([[1e-4, 1e-3, 0.01], late])
        parameters = dict(redshift=1., thv=0., loge0=52., thc=0.1, logn0=0., p=2.3, logepse=-1., logepsb=-2.,
                          ksin=1., g0=1000.)
        mag_late_only = afterglow_models_sed(late, base_model='tophat', output_format='magnitude',
                                             bands='sdssr', **parameters)
        mag_with_early = afterglow_models_sed(with_early, base_model='tophat', output_format='magnitude',
                                              bands='sdssr', **parameters)[-len(late):]
        np.testing.assert_allclose(mag_with_early, mag_late_only, atol=0.005)


class TestAfterglowKilonovaSEDFluxDensity(unittest.TestCase):

    def test_flux_density_and_magnitude_with_frequency_and_early_times(self):
        try:
            import afterglowpy  # noqa: F401
        except ImportError:
            self.skipTest('afterglowpy is not installed')
        from redback.model_library import all_models_dict
        time = np.array([0.003, 0.01, 0.1, 1., 3.])
        afterglow = dict(thv=0.3, loge0=50., thc=0.1, logn0=-2., p=2.3, logepse=-1., logepsb=-2., ksin=1., g0=1000.)
        kilonova = dict(mej_1=0.02, vej_1=0.2, kappa_1=1., temperature_floor_1=3000.,
                        mej_2=0.02, vej_2=0.15, kappa_2=3., temperature_floor_2=3000.,
                        mej_3=0.01, vej_3=0.1, kappa_3=10., temperature_floor_3=2000., kappa_gamma=10.)
        kwargs = dict(redshift=0.01, output_format='flux_density', frequency=5e14)
        expected = (all_models_dict['tophat'](time, **afterglow, **kwargs)
                    + all_models_dict['mosfit_kilonova'](time, **kilonova, **kwargs))
        combined = all_models_dict['afterglow_kilonova_sed'](time, av=0., **afterglow, **kilonova, **kwargs)
        self.assertTrue(np.all(np.isfinite(combined)))
        self.assertTrue(np.all(combined > 0))
        np.testing.assert_allclose(combined, expected, rtol=0.03)
        mag_kwargs = dict(redshift=0.01, output_format='magnitude', frequency=5e14)
        mag = all_models_dict['afterglow_kilonova_sed'](time, av=0., **afterglow, **kilonova, **mag_kwargs)
        self.assertIs(type(mag), np.ndarray)
        np.testing.assert_allclose(mag, -2.5 * np.log10(expected / 3.631e6), atol=0.05)


if __name__ == '__main__':
    unittest.main()
