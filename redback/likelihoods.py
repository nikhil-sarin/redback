import numpy as np
from typing import Any, Union
import warnings

import bilby
from scipy.special import gammaln, erf, xlogy
from redback.utils import calc_flux_density_from_ABmag, logger
from bilby.core.prior import DeltaFunction, Constraint


def _finite_log_likelihood(value):
    """Reject non-finite numerical results without intercepting model errors."""
    return float(value) if np.isfinite(value) else -np.inf


class _RedbackParameterStore:
    """Compatibility shim for Bilby's transition away from stateful parameters."""

    def __init__(self, parameters=None):
        super().__init__()
        self.parameters = parameters

    def log_likelihood_ratio(self, parameters=None):
        return self.log_likelihood(parameters=parameters) - self.noise_log_likelihood()

    @property
    def parameters(self):
        return self._parameters

    @parameters.setter
    def parameters(self, parameters):
        self._parameters = dict() if parameters is None else parameters


class _RedbackLikelihood(_RedbackParameterStore, bilby.Likelihood):

    def __init__(self, x: np.ndarray, y: np.ndarray, function: callable, kwargs: dict = None, priors=None,
                 fiducial_parameters=None) -> None:
        """

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param function: The model/function that we want to fit.
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: Union[dict, None]
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """
        self.x = x
        self.y = y
        self.function = function
        self.kwargs = kwargs
        self.priors = priors
        self.fiducial_parameters = fiducial_parameters

        parameters = bilby.core.utils.introspection.infer_parameters_from_function(func=function)
        super().__init__(parameters=dict.fromkeys(parameters))

    def _update_parameters(self, parameters=None) -> None:
        if parameters is not None:
            self.parameters.update(parameters)

    @property
    def kwargs(self) -> dict:
        return self._kwargs

    @kwargs.setter
    def kwargs(self, kwargs: dict) -> None:
        if kwargs is None:
            self._kwargs = dict()
        else:
            self._kwargs = kwargs

    @property
    def n(self) -> int:
        """
        :return: Length of the x/y-values
        :rtype: int
        """
        return len(self.x)

    @property
    def parameters_to_be_updated(self):
        if self.priors is None:
            return None
        else:
            parameters_to_be_updated = [key for key in self.priors if not isinstance(
                self.priors[key], (DeltaFunction, Constraint, float, int))]
            return parameters_to_be_updated

    def get_parameter_dictionary_from_list(self, parameter_list):
        parameter_dictionary = dict(zip(self.parameters_to_be_updated, parameter_list))
        excluded_parameter_keys = set(self.fiducial_parameters) - set(self.parameters_to_be_updated)
        for key in excluded_parameter_keys:
            parameter_dictionary[key] = self.fiducial_parameters[key]
        return parameter_dictionary

    def get_parameter_list_from_dictionary(self, parameter_dict):
        return [parameter_dict[k] for k in self.parameters_to_be_updated]

    def get_bounds_from_priors(self, priors):
        bounds = []
        for key in self.parameters_to_be_updated:
            bounds.append([priors[key].minimum, priors[key].maximum])
        return bounds

    def lnlike_scipy_maximize(self, parameter_list):
        self.parameters.update(self.get_parameter_dictionary_from_list(parameter_list))
        return -self.log_likelihood()

    def find_maximum_likelihood_parameters(self, iterations=5, maximization_kwargs=None, method='Nelder-Mead',
                                           break_threshold=1e-3):
        """
        Estimate the maximum likelihood

        :param iterations: Iterations to run the minimizer for before stopping. Default is 5.
        :param maximization_kwargs: Any extra keyword arguments passed to the scipy minimize function
        :param method: Minimize method to use. Default is 'Nelder-Mead'
        :param break_threshold: The threshold for the difference in log likelihood to break the loop. Default is 1e-3.
        :return: Dictionary of maximum likelihood parameters
        """
        warnings.warn(
            "Likelihood.find_maximum_likelihood_parameters is deprecated; use "
            "redback.fit_model(..., fit_method='mle') instead.",
            FutureWarning,
            stacklevel=2,
        )
        from scipy.optimize import minimize
        parameter_bounds = self.get_bounds_from_priors(self.priors)
        if self.priors is None:
            raise ValueError("Priors must be provided to use this functionality")
        if maximization_kwargs is None:
            maximization_kwargs = dict()
        self.parameters.update(self.fiducial_parameters)
        self.parameters["fiducial"] = 0
        updated_parameters_list = self.get_parameter_list_from_dictionary(self.fiducial_parameters)
        old_fiducial_ln_likelihood = self.log_likelihood()
        for it in range(iterations):
            logger.info(f"Optimizing fiducial parameters. Iteration : {it + 1}")
            output = minimize(
                self.lnlike_scipy_maximize,
                x0=updated_parameters_list,
                bounds=parameter_bounds,
                method=method,
                **maximization_kwargs,)
            updated_parameters_list = output['x']
            updated_parameters = self.get_parameter_dictionary_from_list(updated_parameters_list)
            self.parameters.update(updated_parameters)
            new_fiducial_ln_likelihood = self.log_likelihood_ratio()
            logger.info(f"Current lnlikelihood: {new_fiducial_ln_likelihood:.2f}")
            logger.info(f"Updated parameters: {updated_parameters}")
            if new_fiducial_ln_likelihood - old_fiducial_ln_likelihood < break_threshold:
                break
            old_fiducial_ln_likelihood = new_fiducial_ln_likelihood
        return updated_parameters


class GaussianLikelihood(_RedbackLikelihood):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma: Union[float, None, np.ndarray],
            function: callable, kwargs: dict = None, priors=None,
                 fiducial_parameters=None) -> None:
        """A general Gaussian likelihood - the parameters are inferred from the arguments of function.

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma: Standard deviation, or shape (2, N) positive/negative
            error widths. Two-row errors use a normalized split normal, with
            the positive width when the model lies above the observation.
        :type sigma: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """

        self._noise_log_likelihood = None
        super().__init__(x=x, y=y, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)
        self.sigma = sigma
        if self.sigma is None:
            self.parameters['sigma'] = None


    @property
    def sigma(self) -> Union[float, None, np.ndarray]:
        return self.parameters.get('sigma', self._sigma)

    @sigma.setter
    def sigma(self, sigma: Union[float, None, np.ndarray]) -> None:
        if sigma is None:
            self._sigma = sigma
        else:
            sigma = np.asarray(sigma, dtype=float)
            if sigma.ndim == 0 or sigma.shape in ((self.n,), (2, self.n)):
                self._sigma = sigma.item() if sigma.ndim == 0 else sigma
            else:
                raise ValueError('Sigma must be scalar or have shape (N,) or (2, N).')

    @property
    def model_output(self) -> np.ndarray:
        """
        :return: The model output for the given x values.
        :rtype: np.ndarray
        """
        return self.function(self.x, **self.parameters, **self.kwargs)

    @property
    def residual(self) -> np.ndarray:
        return self.y - self.model_output

    def noise_log_likelihood(self) -> float:
        """
        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        if self._noise_log_likelihood is None:
            self._noise_log_likelihood = self._gaussian_log_likelihood(res=self.y, sigma=self.sigma)
        return self._noise_log_likelihood

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        return _finite_log_likelihood(self._gaussian_log_likelihood(res=self.residual, sigma=self.sigma))

    @staticmethod
    def _gaussian_log_likelihood(res: np.ndarray, sigma: Union[float, np.ndarray]) -> Any:
        res = np.asarray(res)
        sigma = np.asarray(sigma)
        if not np.all(np.isfinite(res)) or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
            return -np.inf
        if sigma.ndim == 2:
            # res = data - model, with widths ordered [positive, negative].
            width = np.where(res < 0, sigma[0], sigma[1])
            log_norm = .5 * np.log(2 / np.pi) - np.logaddexp(np.log(sigma[0]), np.log(sigma[1]))
        else:
            width = sigma
            log_norm = -.5 * np.log(2 * np.pi) - np.log(sigma)
        with np.errstate(over='ignore'):
            value = np.sum(-.5 * (res / width) ** 2 + log_norm)
        return _finite_log_likelihood(value)


class GaussianLikelihoodOnMagnitudeFlux(GaussianLikelihood):
    """Evaluate an AB-magnitude model with a Gaussian likelihood in flux density.

    The input data, uncertainties, and model output are AB magnitudes. They are
    converted internally to mJy, with magnitude uncertainties propagated using
    the local derivative of the AB magnitude relation. This is useful when the
    measurement noise is approximately Gaussian in flux density but the model
    is configured with ``output_format='magnitude'``.
    """

    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma: Union[float, np.ndarray],
            function: callable, kwargs: dict = None, priors=None,
            fiducial_parameters=None) -> None:
        """
        :param x: The x values.
        :param y: The observed AB magnitudes.
        :param sigma: The one-sigma magnitude uncertainties.
        :param function: A model that returns AB magnitudes.
        :param kwargs: Any additional keywords for ``function``.
        :param priors: Priors used by maximum likelihood estimation functionality.
        :param fiducial_parameters: Starting values for maximum likelihood estimation.
        """
        magnitudes = np.asarray(y, dtype=float)
        magnitude_sigma = np.asarray(sigma, dtype=float)
        if magnitudes.ndim != 1:
            raise ValueError('y must be a one-dimensional array of AB magnitudes.')
        if magnitude_sigma.ndim > 1 or (
                magnitude_sigma.ndim == 1 and len(magnitude_sigma) != len(magnitudes)):
            raise ValueError('sigma must be a scalar or have the same length as y.')
        if not np.all(np.isfinite(magnitudes)):
            raise ValueError('y must contain only finite AB magnitudes.')
        if not np.all(np.isfinite(magnitude_sigma)) or np.any(magnitude_sigma <= 0):
            raise ValueError('sigma must contain only finite, positive magnitude uncertainties.')

        self.magnitudes = magnitudes
        self.magnitude_sigma = magnitude_sigma
        flux_density = self._magnitude_to_flux_density(magnitudes)
        flux_density_sigma = np.log(10.0) / 2.5 * flux_density * magnitude_sigma
        super().__init__(
            x=x, y=flux_density, sigma=flux_density_sigma, function=function,
            kwargs=kwargs, priors=priors, fiducial_parameters=fiducial_parameters)

    def _magnitude_to_flux_density(self, magnitude: np.ndarray) -> np.ndarray:
        return calc_flux_density_from_ABmag(magnitude).value

    @property
    def model_output(self) -> np.ndarray:
        model_magnitude = self.function(self.x, **self.parameters, **self.kwargs)
        return self._magnitude_to_flux_density(model_magnitude)

    def log_likelihood(self, parameters=None) -> float:
        self._update_parameters(parameters)
        model_output = self.model_output
        if not np.all(np.isfinite(model_output)):
            return -np.inf
        log_likelihood = self._gaussian_log_likelihood(
            res=self.y - model_output, sigma=self.sigma)
        return float(log_likelihood) if np.isfinite(log_likelihood) else -np.inf


class GaussianLikelihoodWithUpperLimits(GaussianLikelihood):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma: Union[float, None, np.ndarray],
            function: callable, kwargs: dict = None, priors=None,
            fiducial_parameters=None, detections: Union[np.ndarray, None] = None,
            upper_limit_sigma: Union[float, np.ndarray] = 3.0,
            data_mode: str = 'flux') -> None:
        """A Gaussian likelihood that handles upper limits - extends the base GaussianLikelihood.

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values. For upper limits, these are the reported limit values.
        :type y: np.ndarray
        :param sigma: The standard deviation of the noise for detections.
        :type sigma: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        :param detections: Array indicating which data points are detections.
        Can be boolean (True/False) or integer (1/0). 1 = detection, 0 = upper limit.
        If None, all data points are treated as detections.
        :type detections: Union[np.ndarray, None]
        :param upper_limit_sigma: The sigma level for upper limits. Can be a single value
        (e.g., 3.0 for all 3-sigma limits) or an array with different sigma levels for each
        upper limit. Default is 3.0.
        :type upper_limit_sigma: Union[float, np.ndarray]
        :param data_mode: Data units for interpreting upper limits. 'flux', 'flux_density', and
        'luminosity' all treat upper limits as "true value < limit". 'magnitude' (or 'mag')
        treats upper limits as "true value > limit" (fainter than limit). Default is 'flux'.
        :type data_mode: str
        """

        # Initialize the parent class first
        super().__init__(x=x, y=y, sigma=sigma, function=function, kwargs=kwargs,
                         priors=priors, fiducial_parameters=fiducial_parameters)

        # Add upper limit functionality
        self.detections = detections
        self.upper_limit_sigma = upper_limit_sigma
        self.data_mode = data_mode

        # Upper limits must identify a finite location for the likelihood CDF.
        if self._detections is not None and not np.all(self._detections):
            ul_y = self.y[~self._detections]
            invalid_ul = ~np.isfinite(ul_y)
            if np.any(invalid_ul):
                n_invalid = int(np.sum(invalid_ul))
                raise ValueError(
                    f"{n_invalid} upper limit(s) have non-finite (NaN or infinite) y-values. "
                    f"Upper limits require a finite "
                    f"value (e.g. the limiting magnitude or flux) to compute likelihood. "
                    f"Replace non-finite values with the upper limit value, or remove those data points."
                )

    @property
    def detections(self) -> np.ndarray:
        return self._detections

    @detections.setter
    def detections(self, detections: Union[np.ndarray, None]) -> None:
        if detections is None:
            self._detections = np.ones(len(self.x), dtype=bool)  # All detections by default
        elif len(detections) == len(self.x):
            # Convert to boolean array, handles both 0/1 and True/False
            self._detections = np.array(detections, dtype=bool)
        else:
            raise ValueError('detections must have the same length as x.')

    @property
    def upper_limits(self) -> np.ndarray:
        """Derived property: upper_limits is the inverse of detections"""
        return ~self._detections

    @property
    def upper_limit_sigma(self) -> Union[float, np.ndarray]:
        return self._upper_limit_sigma

    @upper_limit_sigma.setter
    def upper_limit_sigma(self, upper_limit_sigma: Union[float, np.ndarray]) -> None:
        if isinstance(upper_limit_sigma, (float, int, np.floating, np.integer)):
            value = float(upper_limit_sigma)
            if not np.isfinite(value) or value <= 0:
                raise ValueError('upper_limit_sigma must contain only finite, positive values.')
            self._upper_limit_sigma = value
        elif isinstance(upper_limit_sigma, np.ndarray):
            if not np.all(np.isfinite(upper_limit_sigma)) or np.any(upper_limit_sigma <= 0):
                raise ValueError('upper_limit_sigma must contain only finite, positive values.')
            if len(upper_limit_sigma) == len(self.x):
                self._upper_limit_sigma = upper_limit_sigma
            elif hasattr(self, '_detections') and len(upper_limit_sigma) == np.sum(~self._detections):
                # Array length matches number of upper limits
                self._upper_limit_sigma = upper_limit_sigma
            else:
                raise ValueError('upper_limit_sigma array must have length equal to x or to number of upper limits.')
        else:
            raise ValueError('upper_limit_sigma must be a float or array.')

    @property
    def data_mode(self) -> str:
        return self._data_mode

    @data_mode.setter
    def data_mode(self, data_mode: str) -> None:
        if data_mode.lower() not in ['flux', 'flux_density', 'luminosity', 'magnitude', 'mag']:
            raise ValueError("data_mode must be 'flux', 'flux_density', 'luminosity', or 'magnitude' (or 'mag')")
        self._data_mode = data_mode.lower()
        if self._data_mode == 'mag':
            self._data_mode = 'magnitude'

    def get_upper_limit_sigma_values(self) -> np.ndarray:
        """
        Get the sigma values for upper limits only.

        :return: Array of sigma values for upper limit data points.
        :rtype: np.ndarray
        """
        if not np.any(self.upper_limits):
            return np.array([])

        if isinstance(self.upper_limit_sigma, (float, int)):
            # Same sigma level for all upper limits
            n_upper_limits = np.sum(self.upper_limits)
            return np.full(n_upper_limits, self.upper_limit_sigma)
        elif len(self.upper_limit_sigma) == len(self.x):
            # Sigma level for each data point, extract upper limits only
            return self.upper_limit_sigma[self.upper_limits]
        else:
            # Array already has length equal to number of upper limits
            return self.upper_limit_sigma

    @staticmethod
    def _normal_cdf(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Fast computation of normal CDF using erf.
        CDF(x) = 0.5 * (1 + erf(x / sqrt(2)))

        :param x: Standardized values (z-scores)
        :return: CDF values
        """
        return 0.5 * (1.0 + erf(x / np.sqrt(2)))

    def _upper_limit_log_likelihood(self, observed: np.ndarray, model: np.ndarray) -> float:
        """
        Calculate log-likelihood contribution from upper limits only.

        :param observed: Upper limit values
        :param model: Model predictions at upper limit points
        :return: Log-likelihood contribution from upper limits
        """
        if not np.any(self.upper_limits):
            return 0.0

        model_ul = model[self.upper_limits]
        observed_ul = observed[self.upper_limits]

        # Get the sigma levels for each upper limit
        ul_sigma_levels = self.get_upper_limit_sigma_values()

        # The measurement uncertainty - this calculation depends on data mode
        if self.data_mode == 'magnitude':
            # At an N-sigma limiting flux, the corresponding small-error
            # magnitude uncertainty is (2.5 / ln(10)) / N.
            sigma_measurement = (2.5 / np.log(10.0)) / ul_sigma_levels
        else:  # flux, flux_density, or luminosity mode
            sigma_measurement = observed_ul / ul_sigma_levels

        # Calculate the probability based on data mode
        if self.data_mode == 'magnitude':
            # For magnitudes: upper limit means "true magnitude > observed_limit" (fainter)
            # P(true_mag > observed_upper_limit | model_prediction)
            standardized = (observed_ul - model_ul) / sigma_measurement
            survival_prob = 1.0 - self._normal_cdf(standardized)
            cdf_values = survival_prob
        else:  # flux, flux_density, or luminosity: upper limit means "true value < limit"
            # P(true_value < observed_upper_limit | model_prediction)
            standardized = (observed_ul - model_ul) / sigma_measurement
            cdf_values = self._normal_cdf(standardized)

        # Add small epsilon to avoid log(0) and clip to valid range
        epsilon = 1e-30
        cdf_values = np.clip(cdf_values, epsilon, 1.0 - epsilon)

        return np.sum(np.log(cdf_values))

    def noise_log_likelihood(self) -> float:
        """
        Override parent method to include upper limits in noise likelihood.

        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        if self._noise_log_likelihood is None:
            # Detections part (use parent class method for detected points only)
            if np.any(self.detections):
                y_det = self.y[self.detections]
                sigma_det = self.sigma if np.isscalar(self.sigma) else self.sigma[..., self.detections]
                detection_noise_ll = self._gaussian_log_likelihood(res=y_det, sigma=sigma_det)
            else:
                detection_noise_ll = 0.0

            # Upper limits part (assume model = 0 for noise, or very faint for magnitudes)
            if self.data_mode == 'magnitude':
                noise_model = np.full_like(self.y, 60.0)  # Assume 60 mag as "no signal"
            else:
                noise_model = np.zeros_like(self.y)

            ul_noise_ll = self._upper_limit_log_likelihood(observed=self.y, model=noise_model)

            self._noise_log_likelihood = detection_noise_ll + ul_noise_ll

        return self._noise_log_likelihood

    def log_likelihood(self, parameters=None) -> float:
        """
        Override parent method to include upper limits.

        :return: The log-likelihood including upper limits.
        :rtype: float
        """
        self._update_parameters(parameters)
        # Detections part (use parent class method for detected points only)
        if np.any(self.detections):
            residual_det = self.residual[self.detections]
            sigma_det = self.sigma if np.isscalar(self.sigma) else self.sigma[..., self.detections]
            detection_ll = self._gaussian_log_likelihood(res=residual_det, sigma=sigma_det)
        else:
            detection_ll = 0.0

        # Upper limits part
        ul_ll = self._upper_limit_log_likelihood(observed=self.y, model=self.model_output)

        return _finite_log_likelihood(detection_ll + ul_ll)

    def summary(self) -> dict:
        """
        Provide a summary of the likelihood setup.

        :return: Dictionary with summary information
        """
        n_detections = np.sum(self.detections)
        n_upper_limits = np.sum(self.upper_limits)

        summary_dict = {
            'total_data_points': len(self.x),
            'detections': n_detections,
            'upper_limits': n_upper_limits,
            'data_mode': self.data_mode,
            'upper_limit_sigma_levels': self.get_upper_limit_sigma_values() if n_upper_limits > 0 else None
        }

        return summary_dict


class MixtureGaussianLikelihood(GaussianLikelihood):
    def __init__(self, x: np.ndarray, y: np.ndarray,
                 sigma: Union[float, None, np.ndarray],
                 function: callable, kwargs: dict = None,
                 priors=None, fiducial_parameters=None) -> None:
        """
        Mixture Gaussian likelihood that handles outliers by modeling each data point’s likelihood
        as a weighted sum of two Gaussians. The likelihood for each datum is given by

            L_i = α * N(y_i | f(x_i), σ²) + (1 - α) * N(y_i | f(x_i), σ_out²)

        where:
          - N(y_i | f(x_i), σ²) is the Gaussian probability density evaluated at y_i with mean f(x_i)
            and variance σ².
          - α is the inlier fraction (between 0 and 1).
          - σ_out is the standard deviation for the outlier component.

        In addition, the posterior probability that a data point is an outlier is computed via

            P(outlier | r) = [(1 - α) * p_out(r)] / [α * p_in(r) + (1 - α) * p_out(r)]

        where r is the residual (y - f(x)).

        Parameters
        ----------
        x : np.ndarray
            Independent variable data.
        y : np.ndarray
            Observed dependent variable data.
        sigma : float, None, or np.ndarray
            Standard deviation for the inlier component.
        function : callable
            Model function. It should accept x as the first argument.
        kwargs : dict, optional
            Additional keyword arguments for the model function.
            sigma_out: Standard deviation of outlier data, is set to 10 times the inlier sigma if not provided.
            alpha: Inlier fraction, i.e., fraction of data points from the underlying model. Default is 0.9.
        priors : dict, optional
            Priors for the parameters (not used in this implementation).
        fiducial_parameters : dict, optional
            Starting guesses for the model parameters.
        """
        super().__init__(x=x, y=y, sigma=sigma, function=function, kwargs=kwargs, priors=priors,
                        fiducial_parameters=fiducial_parameters)

        # Set default mixture parameters if not provided.
        if 'alpha' not in self.parameters:
            self.parameters['alpha'] = 0.9
        if 'sigma_out' not in self.parameters:
            if sigma is not None and isinstance(sigma, (int, float)):
                self.parameters['sigma_out'] = sigma * 10
            else:
                self.parameters['sigma_out'] = 10.0

        self._noise_log_likelihood = None
    def _mixture_gaussian_log_likelihood(self, res: np.ndarray,
                                         sigma: Union[float, np.ndarray],
                                         sigma_out: Union[float, np.ndarray],
                                         alpha: float) -> np.ndarray:
        """
        Compute the log-likelihood of the residuals under a mixture of two Gaussians in a stable
        manner using the log-sum-exp trick.

        Parameters
        ----------
        res : np.ndarray
            Array of residuals.
        sigma : float or np.ndarray
            Standard deviation for the inlier Gaussian.
        sigma_out : float or np.ndarray
            Standard deviation for the outlier Gaussian.
        alpha : float
            Inlier fraction (between 0 and 1).

        Returns
        -------
        np.ndarray
            Log-likelihood for each residual under the mixture model.
        """
        # Compute log densities directly for inlier and outlier components:
        logp_in = -0.5 * np.log(2 * np.pi) - np.log(sigma) - 0.5 * (res / sigma) ** 2
        logp_out = -0.5 * np.log(2 * np.pi) - np.log(sigma_out) - 0.5 * (res / sigma_out) ** 2

        # Combine contributions using log-sum-exp:
        # log(sum_i exp(log_a_i)) can be computed as np.logaddexp(log_a, log_b) for two terms.
        term_in = np.log(alpha) + logp_in
        term_out = np.log(1 - alpha) + logp_out

        # np.logaddexp is applied element-wise:
        log_likelihood = np.logaddexp(term_in, term_out)
        return log_likelihood

    def p_in(self, r: np.ndarray) -> np.ndarray:
        """
        Compute the inlier probability density for residuals.

        Parameters
        ----------
        r : np.ndarray
            Residuals.

        Returns
        -------
        np.ndarray
            Inlier probability density evaluated at each residual.
        """
        sigma = self.sigma
        return (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-0.5 * (r / sigma) ** 2)

    def p_out(self, r: np.ndarray) -> np.ndarray:
        """
        Compute the outlier probability density for residuals.

        Parameters
        ----------
        r : np.ndarray
            Residuals.

        Returns
        -------
        np.ndarray
            Outlier probability density evaluated at each residual.
        """
        sigma_out = self.parameters.get('sigma_out')
        return (1 / (np.sqrt(2 * np.pi) * sigma_out)) * np.exp(-0.5 * (r / sigma_out) ** 2)

    def log_likelihood(self, parameters=None) -> float:
        """
        Compute the total log-likelihood for the mixture model.

        For each data point, the log-likelihood is given by

            log(L_i) = log(α * N(0, σ²) + (1 - α) * N(0, σ_out²)).

        Returns
        -------
        float
            The overall log-likelihood (summed over all data points).
        """
        self._update_parameters(parameters)
        res = self.residual
        if not np.all(np.isfinite(res)):
            return -np.inf
        alpha = self.parameters.get('alpha')
        sigma_out = self.parameters.get('sigma_out')
        ll = np.sum(self._mixture_gaussian_log_likelihood(res, self.sigma, sigma_out, alpha))
        return _finite_log_likelihood(ll)

    def calculate_outlier_posteriors(self, model_prediction: np.ndarray) -> np.ndarray:
        """
        Calculate the posterior probability that each data point is an outlier.

        Given a model prediction, the residual for each point is computed as:
            r = y - model_prediction.
        Then the posterior is given by

            P(outlier | r) = [(1 - α) * p_out(r)] / [α * p_in(r) + (1 - α) * p_out(r)].

        Parameters
        ----------
        model_prediction : np.ndarray
            Model predictions for each data point.

        Returns
        -------
        np.ndarray
            An array of posterior probabilities (between 0 and 1) for each data point being an outlier.
        """
        r = self.y - model_prediction
        pin = self.p_in(r)
        pout = self.p_out(r)
        alpha = self.parameters.get('alpha')
        numerator = (1 - alpha) * pout
        denominator = alpha * pin + (1 - alpha) * pout
        posteriors = np.where(denominator > 0, numerator / denominator, 0.0)
        return posteriors


class StudentTLikelihood(GaussianLikelihood):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma: Union[float, None, np.ndarray],
            function: callable, kwargs: dict = None, priors=None, fiducial_parameters=None) -> None:
        """
        A Student-t likelihood that handles outliers by assuming that the data are distributed
        according to a Student-t distribution. The probability density function for each residual is
        given by:

            p(r | ν, σ) = Γ((ν+1)/2) / [√(νπ) σ Γ(ν/2)] · [1 + (r/σ)²/ν]^(–(ν+1)/2)

        where ν (nu) is the degrees of freedom and σ is the scale. As ν → ∞ this tends to a Gaussian,
        while small ν gives heavier tails, making the fit less sensitive to outliers.

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma: The scale for the model residuals.
        :type sigma: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments will require a prior
            and will be sampled over (unless a fixed value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
            Include a prior on 'nu' to sample the degrees of freedom; otherwise nu defaults to 3.0.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to use in the optimization.
        :type fiducial_parameters: Union[dict, None]
        """
        self._noise_log_likelihood = None
        super().__init__(x=x, y=y, sigma=sigma, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)

        # Set default degrees of freedom for the Student-t distribution if not provided.
        if 'nu' not in self.parameters:
            self.parameters['nu'] = 3.0

    @property
    def model_output(self) -> np.ndarray:
        """
        :return: The model output for the given x values. nu is a likelihood parameter, so it is not passed
            to the model function.
        :rtype: np.ndarray
        """
        model_parameters = {key: value for key, value in self.parameters.items() if key != 'nu'}
        return self.function(self.x, **model_parameters, **self.kwargs)

    def noise_log_likelihood(self) -> float:
        """
        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        # Cached so that the noise term is a constant offset to the log-likelihood ratio,
        # even when nu is sampled; otherwise the sampled log-likelihood ratio would be biased in nu.
        if self._noise_log_likelihood is None:
            nu = self.parameters.get('nu')
            self._noise_log_likelihood = self._student_t_log_likelihood(res=self.y, sigma=self.sigma, nu=nu)
        return self._noise_log_likelihood

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        nu = self.parameters.get('nu')
        if not nu > 0:
            return -np.inf
        return _finite_log_likelihood(self._student_t_log_likelihood(res=self.residual, sigma=self.sigma, nu=nu))

    @staticmethod
    def _student_t_log_likelihood(res: np.ndarray, sigma: Union[float, np.ndarray], nu: float) -> Any:
        """
        Computes the log likelihood of the Student-t distribution for the residuals.

        For each data point, the log probability is given by:

          log[p(r|ν,σ)] = gammaln((ν+1)/2) - gammaln(ν/2)
                           - 0.5*log(νπ) - log(σ)
                           - ((ν+1)/2)*log[1 + (r/σ)²/ν]

        :param res: The residuals.
        :type res: np.ndarray
        :param sigma: The scale parameter.
        :type sigma: Union[float, np.ndarray]
        :param nu: Degrees of freedom. Must be positive.
        :type nu: float
        :return: The total log-likelihood, or -inf if nu is not positive.
        :rtype: float
        """
        if not nu > 0:
            return -np.inf
        term1 = gammaln((nu + 1) / 2) - gammaln(nu / 2)
        term2 = - 0.5 * np.log(nu * np.pi)
        term3 = - np.log(sigma)
        term4 = - ((nu + 1) / 2) * np.log1p((res / sigma) ** 2 / nu)
        return _finite_log_likelihood(np.sum(term1 + term2 + term3 + term4))


class GaussianLikelihoodUniformXErrors(GaussianLikelihood):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma: Union[float, None, np.ndarray],
            bin_size: Union[float, None, np.ndarray], function: callable, kwargs: dict = None, priors=None,
                 fiducial_parameters=None) -> None:
        """A general Gaussian likelihood with uniform errors in x- the parameters are inferred from the
        arguments of function. Takes into account the X errors with a Uniform likelihood between the
        bin high and bin low values. Note that the prior for the true x values must be uniform in this range!

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma: The standard deviation of the noise.
        :type sigma: Union[float, None, np.ndarray]
        :param bin_size: The bin sizes.
        :type bin_size: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments are
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """

        super().__init__(x=x, y=y, sigma=sigma, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)
        self.xerr = bin_size * np.ones(self.n)

    def noise_log_likelihood(self) -> float:
        """
        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        if self._noise_log_likelihood is None:
            log_x = self.log_likelihood_x()
            log_y = self._gaussian_log_likelihood(res=self.y, sigma=self.sigma)
            self._noise_log_likelihood = log_x + log_y
        return self._noise_log_likelihood

    def log_likelihood_x(self) -> float:
        """
        :return: The log-likelihood due to x-errors.
        :rtype: float
        """
        return _finite_log_likelihood(-np.sum(np.log(self.xerr)))

    def log_likelihood_y(self) -> float:
        """
        :return: The log-likelihood due to y-errors.
        :rtype: float
        """
        return self._gaussian_log_likelihood(res=self.residual, sigma=self.sigma)

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        return _finite_log_likelihood(self.log_likelihood_x() + self.log_likelihood_y())


class GaussianLikelihoodQuadratureNoise(GaussianLikelihood):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma_i: Union[float, None, np.ndarray],
            function: callable, kwargs: dict = None, priors=None, fiducial_parameters=None) -> None:
        """
        A general Gaussian likelihood - the parameters are inferred from the
        arguments of function

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma_i: The standard deviation of the noise. This is part of the full noise.
                        The sigma used in the likelihood is sigma = sqrt(sigma_i^2 + sigma^2)
        :type sigma_i: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        """
        self.sigma_i = sigma_i
        # These lines of code infer the parameters from the provided function
        super().__init__(x=x, y=y, sigma=sigma_i, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)

    @property
    def full_sigma(self) -> Union[float, np.ndarray]:
        """
        :return: The standard deviation of the full noise
        :rtype: Union[float, np.ndarray]
        """
        return np.sqrt(self.sigma_i ** 2. + self.sigma ** 2.)

    def noise_log_likelihood(self) -> float:
        """
        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        if self._noise_log_likelihood is None:
            self._noise_log_likelihood = self._gaussian_log_likelihood(res=self.y, sigma=self.full_sigma)
        return self._noise_log_likelihood

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        return _finite_log_likelihood(self._gaussian_log_likelihood(res=self.residual, sigma=self.full_sigma))

class GaussianLikelihoodWithFractionalNoise(GaussianLikelihood):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma_i: Union[float, None, np.ndarray],
            function: callable, kwargs: dict = None, priors=None, fiducial_parameters=None) -> None:
        """
        A Gaussian likelihood with noise that is proportional to the model.
        The parameters are inferred from the arguments of function

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma_i: The standard deviation of the noise. This is part of the full noise.
                        The sigma used in the likelihood is sigma = sqrt(sigma_i^2*model_y**2)
        :type sigma_i: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """
        self.sigma_i = sigma_i
        # These lines of code infer the parameters from the provided function
        super().__init__(x=x, y=y, sigma=sigma_i, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)

    @property
    def full_sigma(self) -> Union[float, np.ndarray]:
        """
        :return: The standard deviation of the full noise
        :rtype: Union[float, np.ndarray]
        """
        model_y = self.model_output
        return np.sqrt(self.sigma_i**2.*model_y**2)

    def noise_log_likelihood(self) -> float:
        """
        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        if self._noise_log_likelihood is None:
            self._noise_log_likelihood = self._gaussian_log_likelihood(res=self.y, sigma=self.sigma_i)
        return self._noise_log_likelihood

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        return _finite_log_likelihood(self._gaussian_log_likelihood(res=self.residual, sigma=self.full_sigma))

class GaussianLikelihoodWithSystematicNoise(GaussianLikelihood):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma_i: Union[float, None, np.ndarray],
            function: callable, kwargs: dict = None, priors=None, fiducial_parameters=None) -> None:
        """
        A Gaussian likelihood with a systematic noise term that is proportional to the model +
        the original data noise added in quadrature.
        The parameters are inferred from the arguments of function

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma_i: The standard deviation of the noise. This is part of the full noise.
                        The sigma used in the likelihood is sigma = sqrt(sigma_i^2 + model_y**2*sigma^2)
        :type sigma_i: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """
        self.sigma_i = sigma_i
        # These lines of code infer the parameters from the provided function
        super().__init__(x=x, y=y, sigma=sigma_i, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)

    @property
    def full_sigma(self) -> Union[float, np.ndarray]:
        """
        :return: The standard deviation of the full noise
        :rtype: Union[float, np.ndarray]
        """
        model_y = self.model_output
        return np.sqrt(self.sigma_i**2. + model_y**2*self.sigma**2.)

    def noise_log_likelihood(self) -> float:
        """
        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        if self._noise_log_likelihood is None:
            self._noise_log_likelihood = self._gaussian_log_likelihood(res=self.y, sigma=self.sigma_i)
        return self._noise_log_likelihood

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        return _finite_log_likelihood(self._gaussian_log_likelihood(res=self.residual, sigma=self.full_sigma))

class GaussianLikelihoodQuadratureNoiseNonDetections(GaussianLikelihoodQuadratureNoise):
    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma_i: Union[float, np.ndarray], function: callable,
            kwargs: dict = None, upperlimit_kwargs: dict = None, priors=None, fiducial_parameters=None) -> None:
        """A general Gaussian likelihood - the parameters are inferred from the
        arguments of function. Takes into account non-detections with a Uniform likelihood for those points

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma_i: The standard deviation of the noise. This is part of the full noise.
                        The sigma used in the likelihood is sigma = sqrt(sigma_i^2 + sigma^2)
        :type sigma_i: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """
        super().__init__(x=x, y=y, sigma_i=sigma_i, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)
        self.upperlimit_kwargs = upperlimit_kwargs

    @property
    def upperlimit_flux(self) -> float:
        """
        :return: The upper limit of the flux.
        :rtype: float
        """
        return self.upperlimit_kwargs['flux']

    def log_likelihood_y(self) -> float:
        """
        :return: The log-likelihood due to y-errors.
        :rtype: float
        """
        return self._gaussian_log_likelihood(res=self.residual, sigma=self.full_sigma)

    def log_likelihood_upper_limit(self) -> Any:
        """
        :return: The log-likelihood due to the upper limit.
        :rtype: float
        """
        flux = self.function(self.x, **self.parameters, **self.upperlimit_kwargs)
        log_l = -np.ones(len(flux)) * np.log(self.upperlimit_flux)
        if not np.all(np.isfinite(flux)):
            return -np.inf
        log_l[flux >= self.upperlimit_flux] = -np.inf
        return _finite_log_likelihood(np.sum(log_l))

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        return _finite_log_likelihood(self.log_likelihood_y() + self.log_likelihood_upper_limit())


class GRBGaussianLikelihood(GaussianLikelihood):

    def __init__(
            self, x: np.ndarray, y: np.ndarray, sigma: Union[float, np.ndarray],
            function: callable, kwargs: dict = None, priors=None, fiducial_parameters=None) -> None:
        """A general Gaussian likelihood - the parameters are inferred from the
        arguments of function.

        :param x: The x values.
        :type x: np.ndarray
        :param y: The y values.
        :type y: np.ndarray
        :param sigma: The standard deviation of the noise.
        :type sigma: Union[float, None, np.ndarray]
        :param function:
            The python function to fit to the data. Note, this must take the
            dependent variable as its first argument. The other arguments are
            will require a prior and will be sampled over (unless a fixed
            value is given).
        :type function: callable
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """
        super().__init__(x=x, y=y, sigma=sigma, function=function, kwargs=kwargs, priors=priors,
                         fiducial_parameters=fiducial_parameters)


class PoissonLikelihood(_RedbackLikelihood):
    def __init__(
            self, time: np.ndarray, counts: np.ndarray, function: callable, integrated_rate_function: bool = True,
            dt: Union[float, np.ndarray] = None, kwargs: dict = None, priors=None, fiducial_parameters=None) -> None:
        """
        :param time: The time values.
        :type time: np.ndarray
        :param counts: The number of counts for the time value.
        :type counts: np.ndarray
        :param function: The python function to fit to the data.
        :type function: callable
        :param integrated_rate_function:
            Whether the function returns an integrated rate over the `dt` in the bins.
            This should be true if you multiply the rate with `dt` in the function and false if the function
            returns a rate per unit time. (Default value = True)
        :type integrated_rate_function: bool
        :param dt:
            Array of each bin size or single value if all bins are of the same size. If None, assume that
            `dt` is constant and calculate it from the first two elements of `time`.
        :type dt: Union[float, None, np.ndarray]
        :param kwargs: Any additional keywords for 'function'.
        :type kwargs: dict
        :param priors: The priors for the parameters. Default to None if not provided.
        Only necessary if using maximum likelihood estimation functionality.
        :type priors: Union[dict, None]
        :param fiducial_parameters: The starting guesses for model parameters to
        use in the optimization for maximum likelihood estimation. Default to None if not provided.
        :type fiducial_parameters: Union[dict, None]
        """
        super(PoissonLikelihood, self).__init__(x=time, y=counts, function=function, kwargs=kwargs, priors=priors,
                                               fiducial_parameters=fiducial_parameters)
        self.integrated_rate_function = integrated_rate_function
        self.dt = dt
        self.parameters['background_rate'] = 0

    @property
    def time(self) -> np.ndarray:
        return self.x

    @property
    def counts(self) -> np.ndarray:
        return self.y

    @property
    def dt(self) -> Union[float, np.ndarray]:
        return self.kwargs['dt']

    @dt.setter
    def dt(self, dt: [float, None, np.ndarray]) -> None:
        if dt is None:
            dt = self.time[1] - self.time[0]
        self.kwargs['dt'] = dt

    @property
    def background_rate(self) -> float:
        return self.parameters['background_rate']

    def noise_log_likelihood(self) -> float:
        """
        :return: The noise log-likelihood, i.e. the log-likelihood assuming the signal is just noise.
        :rtype: float
        """
        return self._poisson_log_likelihood(rate=self.background_rate * self.dt)

    def log_likelihood(self, parameters=None) -> float:
        """
        :return: The log-likelihood.
        :rtype: float
        """
        self._update_parameters(parameters)
        rate = self.function(self.time, **self.parameters, **self.kwargs)
        if not self.integrated_rate_function:
            rate = rate * self.dt
        # The background is a rate per unit time, as in noise_log_likelihood.
        rate = rate + self.background_rate * self.dt
        return _finite_log_likelihood(self._poisson_log_likelihood(rate=rate))

    def _poisson_log_likelihood(self, rate: Union[float, np.ndarray]) -> Any:
        if not np.all(np.isfinite(rate)) or np.any(np.asarray(rate) < 0):
            return -np.inf
        return _finite_log_likelihood(np.sum(-rate + xlogy(self.counts, rate) - gammaln(self.counts + 1)))


class PoissonSpectralLikelihood(_RedbackParameterStore, bilby.Likelihood):
    """
    Cash statistic (C-stat) for spectral counts.
    """

    def __init__(self, dataset, function: callable, kwargs: dict = None):
        parameters = bilby.core.utils.introspection.infer_parameters_from_function(func=function)
        for drop in ("energies_keV", "energy_keV", "time"):
            if drop in parameters:
                parameters.remove(drop)
        super().__init__(parameters=dict.fromkeys(parameters))
        self.dataset = dataset
        self.function = function
        self.kwargs = kwargs or {}

    def log_likelihood(self, parameters=None) -> float:
        if parameters is not None:
            self.parameters.update(parameters)
        model_counts = self.dataset.predict_counts(
            model=self.function, parameters=self.parameters, model_kwargs=self.kwargs
        )
        mask = self.dataset.mask_valid()
        data = self.dataset.counts[mask]
        model = np.clip(model_counts[mask], 1e-30, 1e30)
        ll = np.sum(data * np.log(model) - model)
        return np.nan_to_num(ll, nan=-np.inf, neginf=-np.inf, posinf=-np.inf)


class WStatSpectralLikelihood(_RedbackParameterStore, bilby.Likelihood):
    """
    W-stat proxy for source + background PHA spectra.
    """

    def __init__(self, dataset, function: callable, kwargs: dict = None):
        parameters = bilby.core.utils.introspection.infer_parameters_from_function(func=function)
        for drop in ("energies_keV", "energy_keV", "time"):
            if drop in parameters:
                parameters.remove(drop)
        super().__init__(parameters=dict.fromkeys(parameters))
        self.dataset = dataset
        self.function = function
        self.kwargs = kwargs or {}

    def log_likelihood(self, parameters=None) -> float:
        if parameters is not None:
            self.parameters.update(parameters)
        if self.dataset.counts_bkg is None:
            raise ValueError("counts_bkg required for W-stat likelihood")
        model_counts = self.dataset.predict_counts(
            model=self.function, parameters=self.parameters, model_kwargs=self.kwargs
        )
        mask = self.dataset.mask_valid()
        data = self.dataset.counts[mask]
        bkg = self.dataset.counts_bkg[mask]
        scale = self.dataset.background_scale_factor
        if scale <= 0:
            raise ValueError("Invalid background scale factor for W-stat likelihood")

        model = np.clip(model_counts[mask], 1e-30, 1e30)
        src = np.asarray(data, dtype=float)
        bkg_obs = np.asarray(bkg, dtype=float)

        a = scale * (scale + 1.0)
        bcoef = (scale + 1.0) * model - scale * (src + bkg_obs)
        c = -bkg_obs * model
        disc = np.maximum(bcoef * bcoef - 4.0 * a * c, 0.0)
        b_hat = (-bcoef + np.sqrt(disc)) / (2.0 * a)
        b_hat = np.clip(b_hat, 0.0, None)

        mu = model + scale * b_hat
        mu = np.clip(mu, 1e-30, None)

        ll = src * np.log(mu) - mu
        if np.any(bkg_obs > 0):
            ll = ll + bkg_obs * np.log(np.clip(b_hat, 1e-30, None)) - b_hat
        else:
            ll = ll - b_hat
        return np.nan_to_num(np.sum(ll), nan=-np.inf, neginf=-np.inf, posinf=-np.inf)


class ChiSquareSpectralLikelihood(_RedbackParameterStore, bilby.Likelihood):
    """
    Chi-square spectral likelihood for high-count regimes.
    """

    def __init__(self, dataset, function: callable, kwargs: dict = None):
        parameters = bilby.core.utils.introspection.infer_parameters_from_function(func=function)
        for drop in ("energies_keV", "energy_keV", "time"):
            if drop in parameters:
                parameters.remove(drop)
        super().__init__(parameters=dict.fromkeys(parameters))
        self.dataset = dataset
        self.function = function
        self.kwargs = kwargs or {}

    def log_likelihood(self, parameters=None) -> float:
        if parameters is not None:
            self.parameters.update(parameters)
        model_counts = self.dataset.predict_counts(
            model=self.function, parameters=self.parameters, model_kwargs=self.kwargs
        )
        mask = self.dataset.mask_valid()
        data = self.dataset.counts[mask]
        model = np.clip(model_counts[mask], 1e-30, 1e30)
        sigma = np.sqrt(np.maximum(data, 1.0))
        ll = -0.5 * np.sum(((data - model) / sigma) ** 2 + np.log(2 * np.pi * sigma ** 2))
        return np.nan_to_num(ll, nan=-np.inf, neginf=-np.inf, posinf=-np.inf)
