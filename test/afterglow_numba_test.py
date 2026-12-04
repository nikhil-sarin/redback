"""High-resolution checks run by the optional speed-extra CI job."""

import unittest

import numpy as np
import pytest

numba = pytest.importorskip('numba')
pytestmark = pytest.mark.skipif(numba.config.DISABLE_JIT, reason='Requires Numba JIT')


class TestAcceleratedAfterglow(unittest.TestCase):
    def test_spreading_jets_at_radio_late_times_are_resolution_stable(self):
        from redback.transient_models.afterglow_models import tophat_redback, gaussian_redback
        parameters = dict(redshift=.1, thv=0., loge0=50., thc=.05, logn0=0.,
                          p=2.9, logepse=-1., logepsb=-2., g0=60., xiN=.1,
                          output_format='flux_density', frequency=6e9, expansion=1)
        for model in (tophat_redback, gaussian_redback):
            options = {} if model is tophat_redback else {'thj': .2}
            values = [model(np.array([58.]), res=res, **parameters, **options)[0]
                      for res in (50, 100, 200, 800)]
            self.assertTrue(np.all(np.isfinite(values)))
            self.assertGreater(values[-1], 0.)
            np.testing.assert_allclose(values, values[-1], rtol=.01, atol=0.)
