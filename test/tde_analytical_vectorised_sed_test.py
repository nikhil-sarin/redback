import unittest

import numpy as np

import redback
from redback import sed


class _LoopedCutoffBlackbody(sed.CutoffBlackbody):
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
