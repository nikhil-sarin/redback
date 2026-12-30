import redback.transient_models.extinction_models as em
import redback.transient_models as tm
from redback.utils import nu_to_lambda
from redback.utils import lambda_to_nu
from redback.utils import day_to_s
from redback.utils import citation_wrapper
from redback.utils import calc_ABmag_from_flux_density
from redback.sed import get_correct_output_format_from_spectra
import astropy.units as uu
from scipy.interpolate import RegularGridInterpolator
from collections import namedtuple
import numpy as np


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2020ApJ...896..166R/abstract, https://ui.adsabs.harvard.edu/abs/2020ApJ...891..152H/abstract')
def tophat_and_twolayerstratified(time, redshift, av, thv, loge0, thc, logn0, p, logepse,
                                  logepsb, ksin, g0, mej, vej_1, vej_2, kappa, beta, **kwargs):
    
    """
    function to combine the flux density signals of a tophat afterglow and a two layer stratified kilonova with extinction
    
    :param time: time in days in observer frame
    :param redshift: source redshift
    :param av: V-band extinction from host galaxy in magnitudes
    :param thv: viewing angle in radians
    :param loge0: log10 on axis isotropic equivalent energy
    :param thc: half width of jet core/jet opening angle in radians
    :param beta: index for power-law structure, theta^-b
    :param logn0: log10 number density of ISM in cm^-3
    :param p: electron distribution power law index. Must be greater than 2.
    :param logepse: log10 fraction of thermal energy in electrons
    :param logepsb: log10 fraction of thermal energy in magnetic field
    :param ksin: fraction of electrons that get accelerated
    :param g0: initial lorentz factor
    :param mej: ejecta mass in solar masses
    :param vej_1: velocity of inner shell in c
    :param vej_2: velocity of outer shell in c
    :param kappa: constant gray opacity
    :param beta: power law index of density profile
    :param kwargs: Additional keyword arguments e.g., for extinction or the models
    :param r_v: extinction parameter, defaults to 3.1
    :param spread: whether jet can spread, defaults to False
    :param latres: latitudinal resolution for structured jets, defaults to 2
    :param tres: time resolution of shock evolution, defaults to 100
    :param spectype: whether to have inverse compton, defaults to 0, i.e., no inverse compton.
        Change to 1 for including inverse compton emission.
    :param l0, ts, q: energy injection parameters, defaults to 0
    :param frequency: frequency to calculate - Must be same length as time array or a single number
    :return: flux density signal with extinction added
    
    """
    kwargs['output_format'] = 'flux_density'
    afterglow = tm.afterglow_models.tophat(time=time, redshift=redshift, thv=thv, loge0=loge0, thc=thc, logn0=logn0,
                                           p=p, logepse=logepse, logepsb=logepsb, ksin=ksin, g0=g0, **kwargs)
    kilonova = tm.kilonova_models.two_layer_stratified_kilonova(time=time, redshift=redshift, mej=mej, vej_1=vej_1,
                                                                vej_2=vej_2, kappa=kappa, beta=beta, **kwargs)
    combined = afterglow+kilonova
    r_v = kwargs.get('r_v', 3.1)
    # correct for extinction
    angstroms = nu_to_lambda(kwargs['frequency'])
    combined = em._perform_extinction(flux_density=combined, angstroms=angstroms, av_host=av, rv_host=r_v,
                                      redshift=redshift, **kwargs)
    return combined

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2020ApJ...896..166R/abstract, redback')
def tophat_and_twocomponent(time, redshift, av, thv, loge0, thc, logn0,
                            p, logepse, logepsb, ksin, g0, mej_1, vej_1,
                            temperature_floor_1, kappa_1, mej_2, vej_2, temperature_floor_2, kappa_2, **kwargs):
    
    """
    function to combine the flux density signals of a tophat afterglow and a two component kilonova with extinction added
    
    :param time: time in days in observer frame
    :param redshift: source redshift
    :param av: V-band extinction from host galaxy in magnitudes
    :param thv: viewing angle in radians
    :param loge0: log10 on axis isotropic equivalent energy
    :param thc: half width of jet core/jet opening angle in radians
    :param beta: index for power-law structure, theta^-b
    :param logn0: log10 number density of ISM in cm^-3
    :param p: electron distribution power law index. Must be greater than 2.
    :param logepse: log10 fraction of thermal energy in electrons
    :param logepsb: log10 fraction of thermal energy in magnetic field
    :param ksin: fraction of electrons that get accelerated
    :param g0: initial lorentz factor
    :param mej_1: ejecta mass in solar masses of first component
    :param vej_1: minimum initial velocity of first component
    :param kappa_1: gray opacity of first component
    :param temperature_floor_1: floor temperature of first component
    :param mej_2: ejecta mass in solar masses of second component
    :param vej_2: minimum initial velocity of second component
    :param temperature_floor_2: floor temperature of second component
    :param kappa_2: gray opacity of second component
    :param kwargs: Additional keyword arguments e.g., for extinction or the models
    :param r_v: extinction parameter, defaults to 3.1
    :param spread: whether jet can spread, defaults to False
    :param latres: latitudinal resolution for structured jets, defaults to 2
    :param tres: time resolution of shock evolution, defaults to 100
    :param spectype: whether to have inverse compton, defaults to 0, i.e., no inverse compton.
        Change to 1 for including inverse compton emission.
    :param l0, ts, q: energy injection parameters, defaults to 0
    :param frequency: frequency to calculate - Must be same length as time array or a single number
    :return: flux density signal with extinction added
    """
    
    kwargs['output_format'] = 'flux_density'
    afterglow = tm.afterglow_models.tophat(time=time, redshift=redshift, thv=thv, loge0=loge0, thc=thc, logn0=logn0,
                                           p=p, logepse=logepse, logepsb=logepsb, ksin=ksin, g0=g0, **kwargs)
    kilonova = tm.kilonova_models.two_component_kilonova_model(time=time, redshift=redshift, av=av,
                                                      mej_1=mej_1, vej_1=vej_1, temperature_floor_1=temperature_floor_1,
                                                      kappa_1=kappa_1, mej_2=mej_2, vej_2=vej_2,
                                                      temperature_floor_2=temperature_floor_2, kappa_2=kappa_2, **kwargs)
    
    combined = afterglow + kilonova
    r_v = kwargs.get('r_v', 3.1)
    # correct for extinction
    angstroms = nu_to_lambda(kwargs['frequency'])
    combined = em._perform_extinction(flux_density=combined, angstroms=angstroms, av_host=av, rv_host=r_v,
                                      redshift=redshift, **kwargs)
    return combined

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2020ApJ...896..166R/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def tophat_and_arnett(time, av, redshift, thv, loge0, thc, logn0, p, logepse, logepsb, ksin, g0, f_nickel, mej, **kwargs):
    
    """
    function to combine the flux density signals of a tophat afterglow and an arnett supernova with extinction added
    
    :param time: time in days in observer frame
    :param redshift: source redshift
    :param av: V-band extinction from host galaxy in magnitudes
    :param thv: viewing angle in radians
    :param loge0: log10 on axis isotropic equivalent energy
    :param thc: half width of jet core/jet opening angle in radians
    :param beta: index for power-law structure, theta^-b
    :param logn0: log10 number density of ISM in cm^-3
    :param p: electron distribution power law index. Must be greater than 2.
    :param logepse: log10 fraction of thermal energy in electrons
    :param logepsb: log10 fraction of thermal energy in magnetic field
    :param ksin: fraction of electrons that get accelerated
    :param g0: initial lorentz factor
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param kwargs: Additional keyword arguments
        Must include all the kwargs required by the specific interaction_process, photosphere, sed methods used
        e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor and
        any other kwargs for the specific models.
    :param r_v: extinction parameter, defaults to 3.1
    :param spread: whether jet can spread, defaults to False
    :param latres: latitudinal resolution for structured jets, defaults to 2
    :param tres: time resolution of shock evolution, defaults to 100
    :param spectype: whether to have inverse compton, defaults to 0, i.e., no inverse compton.
        Change to 1 for including inverse compton emission.
    :param l0, ts, q: energy injection parameters, defaults to 0
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: frequency to calculate - Must be same length as time array or a single number
    :return: flux density with extinction added
    """
    
    kwargs['output_format'] = 'flux_density'
    afterglow = tm.afterglow_models.tophat(time=time, redshift=redshift, thv=thv, loge0=loge0, thc=thc, logn0=logn0,
                                           p=p, logepse=logepse, logepsb=logepsb, ksin=ksin, g0=g0, **kwargs)
    kwargs['base_model'] = 'arnett'
    supernova = tm.supernova_models.arnett(time=time, redshift=redshift, f_nickel=f_nickel, mej=mej, **kwargs)
    combined = afterglow + supernova
    r_v = kwargs.get('r_v', 3.1)
    # correct for extinction
    angstroms = nu_to_lambda(kwargs['frequency'])
    combined = em._perform_extinction(flux_density=combined, angstroms=angstroms, av_host=av, rv_host=r_v,
                                      redshift=redshift, **kwargs)
    return combined

@citation_wrapper('redback, and any citations for the specific model you use')
def afterglow_and_optical(time, redshift, av, **model_kwargs):
    """
    function to combine the signals of any afterglow and any other optical transient with extinction added
    
    :param time: time in days in observer frame
    :param redshift: source redshift
    :param av: V-band extinction from host galaxy in magnitudes
    :param model_kwargs: kwargs shared by models frequency and r_v (extinction paramater defaults to 3.1)
    :param afterglow_kwargs: dictionary of  parameters required by the afterglow transient model specified by 'base_model'
        and any additional keyword arguments. Refer to model documentation for details.
    :param optical_kwargs: dictionary of parameters required by the optical transient model specifed by 'base_model'
        and any additional keyword arguments. Note the base model must correspond to the given model type.
        Refer to model documentation for details.
    :return: flux density signal with extinction added
    """

    from redback.model_library import all_models_dict
    optical_kwargs = model_kwargs['optical_kwargs']
    afterglow_kwargs = model_kwargs['afterglow_kwargs']
    model_kwargs['output_format']= 'flux_density'

    _afterglow_kwargs = afterglow_kwargs.copy()
    _afterglow_kwargs.update(model_kwargs)

    _optical_kwargs = optical_kwargs.copy()
    _optical_kwargs.update(model_kwargs)

    afterglow_function = all_models_dict[_afterglow_kwargs['base_afterglow_model']]
    afterglow = afterglow_function(time=time, redshift=redshift,  **_afterglow_kwargs)

    optical_function = all_models_dict[_optical_kwargs['base_optical_model']]
    optical = optical_function(time=time, redshift=redshift, **_optical_kwargs)

    combined = afterglow + optical
    r_v = model_kwargs.get('r_v', 3.1)
    # correct for extinction
    angstroms = nu_to_lambda(model_kwargs['frequency'])
    combined = em._perform_extinction(flux_density=combined, angstroms=angstroms, av_host=av, rv_host=r_v,
                                      redshift=redshift, **model_kwargs)
    return combined

@citation_wrapper('redback, and any citations for the specific model you use')
def afterglow_kilonova_sed(time, redshift, av, **model_kwargs):
    """
    function to combine the flux density signals of an afterglow and kilonova model with extinction added

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param av: V-band extinction from host galaxy in magnitudes
    :param model_kwargs: kwargs shared by models including frequency, lambda_array, and r_v (extinction parameter defaults to 3.1)
    :param afterglow_kwargs: dictionary of parameters required by the afterglow transient model specified by 'base_model'
        and any additional keyword arguments. Refer to model documentation for details.
    :param kilonova_kwargs: dictionary of parameters required by the kilonova transient model specified by 'base_model'
        and any additional keyword arguments. Note the base model must correspond to the given model type. Refer to model documentation
        for details.
    :param lambda_array: wavelength array in Angstroms, defaults to np.geomspace(100, 60000, 150)
    :param output_format: output format ('flux_density', 'magnitude', 'spectra'), defaults to 'flux_density'
    :return: combined afterglow and kilonova model output in the requested format. If output_format is 'spectra',
        returns namedtuple with time, lambdas, and spectra. Otherwise returns array in the specified format.
    """

    from redback.model_library import all_models_dict

    kilonova_kwargs = model_kwargs.get('kilonova_kwargs', {'base_model': 'mosfit_kilonova'})
    afterglow_kwargs = model_kwargs.get('afterglow_kwargs', {'base_model': 'tophat'})
    model_kwargs['output_format'] = model_kwargs.get('output_format', 'flux_density')

    temp_kwargs = model_kwargs.copy()
    temp_kwargs.pop('base_model', None)
    max_time = np.maximum(time.max(), 100)
    # Start the grid before the first requested epoch; the spline does not extrapolate.
    positive_times = np.atleast_1d(time)[np.atleast_1d(time) > 0]
    min_time = min(0.1, 0.9 * positive_times.min()) if positive_times.size else 0.1
    n_time = max(300, int(np.ceil(100 * np.log10(max_time / min_time))))
    time_observer_frame = np.geomspace(min_time, max_time, n_time)
    lambda_observer_frame = temp_kwargs.get('lambda_array', np.geomspace(100, 60000, 200))
    frequency = lambda_to_nu(lambda_observer_frame)
    times_mesh, frequency_mesh = np.meshgrid(time_observer_frame, frequency)
    temp_kwargs['frequency'] = frequency_mesh

    _afterglow_kwargs = afterglow_kwargs.copy()
    _afterglow_kwargs.update(temp_kwargs)
    _afterglow_kwargs['output_format'] = 'flux_density'

    afterglow_function = all_models_dict[_afterglow_kwargs['base_model']]
    afterglow = afterglow_function(time=times_mesh, redshift=redshift,  **_afterglow_kwargs).T
    fmjy = afterglow * uu.mJy
    spectra = fmjy.to(uu.erg / uu.cm ** 2 / uu.s / uu.Angstrom,
                      equivalencies=uu.spectral_density(wav=lambda_observer_frame * uu.Angstrom))
    afterglow = namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                         lambdas=lambda_observer_frame,
                                                         spectra=spectra)

    _kilonova_kwargs = kilonova_kwargs.copy()
    _kilonova_kwargs.update(temp_kwargs)
    _kilonova_kwargs['output_format'] = 'spectra'

    kilonova_function = all_models_dict[_kilonova_kwargs['base_model']]
    capped_times = np.where(times_mesh > 7e6/day_to_s, 7e6/day_to_s, times_mesh)
    kilonova_time_grid = np.unique(np.ravel(capped_times))
    kilonova = kilonova_function(
        time=kilonova_time_grid,
        redshift=redshift, **_kilonova_kwargs)
    
    # Interpolate kilonova spectra to match afterglow's time and lambda grid
    interpolator = RegularGridInterpolator(
        (kilonova.time, kilonova.lambdas),
        kilonova.spectra.value,
        bounds_error=False,
        fill_value=0.0
    )
    
    # Create grid points matching afterglow's time and lambda arrays
    time_grid, lambda_grid = np.meshgrid(afterglow.time, afterglow.lambdas, indexing='ij')
    points = np.column_stack([time_grid.ravel(), lambda_grid.ravel()])
    
    # Interpolate kilonova to afterglow grid
    kilonova_interpolated = interpolator(points).reshape(afterglow.spectra.shape) * kilonova.spectra.unit
    
    combined = namedtuple('output', ['time', 'lambdas', 'spectra'])(
        time=afterglow.time,
        lambdas=afterglow.lambdas,
        spectra=kilonova_interpolated + afterglow.spectra
    )

    # correct for host galaxy extinction
    r_v = model_kwargs.get('r_v', 3.1)
    angstroms = lambda_observer_frame
    combined_mJy = (combined.spectra).to(uu.mJy,
                     equivalencies=uu.spectral_density(wav=lambda_observer_frame * uu.Angstrom)).value
    combined = em._perform_extinction(flux_density=combined_mJy, angstroms=angstroms, av_host=av, rv_host=r_v,
                                      redshift=redshift, **model_kwargs)
    fmjy = combined * uu.mJy
    spectra = fmjy.to(uu.erg / uu.cm ** 2 / uu.s / uu.Angstrom,
                     equivalencies=uu.spectral_density(wav=lambda_observer_frame * uu.Angstrom))

    if model_kwargs['output_format'] == 'spectra':
        return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                    lambdas=lambda_observer_frame,
                                                                    spectra=spectra)
    else:
        if ('bands' in model_kwargs.keys()) or (model_kwargs['output_format'] == 'sncosmo_source'):
            return get_correct_output_format_from_spectra(time=time, time_eval=time_observer_frame,
                                                        spectra=spectra, lambda_array=lambda_observer_frame,
                                                        **model_kwargs)
        elif 'frequency' in model_kwargs.keys():
            lambda_to_eval = nu_to_lambda(model_kwargs['frequency'])
            lambda_to_eval = np.asarray(lambda_to_eval)
            if lambda_to_eval.shape == ():
                lambda_to_eval = np.ones(len(time)) * lambda_to_eval
            flux_interpolator = RegularGridInterpolator(
                (time_observer_frame, lambda_observer_frame),
                fmjy.value,
                bounds_error=False,
                fill_value=0.0
            )
            flux_density_interp = flux_interpolator(np.column_stack([time, lambda_to_eval]))
            if model_kwargs['output_format'] == 'flux_density':
                return flux_density_interp
            elif model_kwargs['output_format'] == 'magnitude':
                return calc_ABmag_from_flux_density(flux_density_interp).value
            else:
                raise ValueError("Output format must be 'flux_density' or 'magnitude' when providing 'frequency'.")
        else:
            raise ValueError("Must provide either 'bands' or 'frequency' in model_kwargs to get non-spectra output.")
