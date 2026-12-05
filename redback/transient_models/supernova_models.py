import numpy as np
import pandas as pd
from redback.transient_models.phenomenological_models import exponential_powerlaw, fallback_lbol
from redback.transient_models.magnetar_models import magnetar_only, basic_magnetar
from redback.transient_models.magnetar_driven_ejecta_models import _ejecta_dynamics_and_interaction
from redback.transient_models.shock_powered_models import  _shocked_cocoon, _csm_shock_breakout, _shocked_cocoon_csm, shocked_cocoon_csm_bolometric, shocked_cocoon_csm
import redback.interaction_processes as ip
import redback.sed as sed
from redback.sed import flux_density_to_spectrum, blackbody_to_spectrum
import redback.photosphere as photosphere
from astropy.cosmology import Planck18 as cosmo  # noqa
from redback.utils import (calc_kcorrected_properties, citation_wrapper, logger, get_csm_properties, nu_to_lambda, get_optimal_time_array,
                           lambda_to_nu, velocity_from_lorentz_factor, build_spectral_feature_list)
from redback.constants import day_to_s, solar_mass, km_cgs, au_cgs, speed_of_light, sigma_sb
from inspect import isfunction
import astropy.units as uu
from collections import namedtuple
from scipy.interpolate import interp1d, PchipInterpolator, RegularGridInterpolator
from scipy.linalg import solveh_banded
from scipy.optimize import brentq
from scipy.special import gamma as gamma_function, gammaincc

homologous_expansion_models = ['exponential_powerlaw_bolometric', 'arnett_bolometric',
                               'basic_magnetar_powered_bolometric','slsn_bolometric',
                               'general_magnetar_slsn_bolometric','csm_interaction_bolometric',
                               'type_1c_bolometric','type_1a_bolometric']

@citation_wrapper('https://zenodo.org/record/6363879#.YkQn3y8RoeY')
def sncosmo_models(time, redshift, model_kwargs=None, **kwargs):
    """
    A wrapper to SNCosmo models

    :param time: observer frame time in days
    :param redshift: redshift
    :param model_kwargs: all model keyword arguments in a dictionary
    :param kwargs: Additional keyword arguments for redback
    :param frequency: Frequency in Hz to evaluate model on, must be same shape as time array or a single value.
    :param sncosmo_model: String of the SNcosmo model to use.
    :param peak_time: SNe peak time in days
    :param cosmology: astropy cosmology object by default set to Planck18
    :param mw_extinction: Boolean for whether there is MW extinction or not. Default True
    :param host_extinction: Boolean for whether there is host extinction or not. Default True
            if used adds an extra parameter ebv which must also be in kwargs; host galaxy E(B-V). Set to 0.1 by default
    :param use_set_peak_magnitude: Boolean for whether to set the peak magnitude or not. Default False,
        if True the following keyword arguments also apply. Else the brightness is set by the model_kwargs.
    :param peak_abs_mag: SNe peak absolute magnitude default set to -19
    :param peak_abs_mag_band: Band corresponding to the peak abs mag limit, default to standard::b. Must be in SNCosmo
    :param magnitude_system: Mag system; default ab
    :return: set by output format - 'flux_density', 'magnitude', 'flux', 'sncosmo_source'
    """
    import sncosmo
    peak_time = kwargs.get('peak_time', 0)
    cosmology = kwargs.get('cosmology', cosmo)
    model_name = kwargs.get('sncosmo_model', 'salt2')
    host_extinction = kwargs.get('host_extinction', True)
    mw_extinction = kwargs.get('mw_extinction', True)
    use_set_peak_magnitude = kwargs.get('use_set_peak_magnitude', False)

    model = sncosmo.Model(source=model_name)
    model.set(z=redshift)
    model.set(t0=peak_time)

    if model_kwargs == None:
        _model_kwargs = {}
        for x in kwargs['model_kwarg_names']:
            _model_kwargs[x] = kwargs[x]
    else:
        _model_kwargs = model_kwargs

    model.update(_model_kwargs)

    if host_extinction:
        ebv = kwargs.get('ebv', 0.1)
        model.add_effect(sncosmo.CCM89Dust(), 'host', 'rest')
        model.set(hostebv=ebv)
    if mw_extinction:
        model.add_effect(sncosmo.F99Dust(), 'mw', 'obs')

    if use_set_peak_magnitude:
        peak_abs_mag = kwargs.get('peak_abs_mag', -19)
        peak_abs_mag_band = kwargs.get('peak_abs_mag_band', 'standard::b')
        magsystem = kwargs.get('magnitude_system', 'ab')
        model.set_source_peakabsmag(peak_abs_mag, band=peak_abs_mag_band, magsys=magsystem, cosmo=cosmology)

    if kwargs['output_format'] == 'flux_density':
        time_array = np.atleast_1d(np.asarray(time, dtype=float))
        frequency = np.atleast_1d(np.asarray(kwargs['frequency'], dtype=float))
        if len(frequency) not in (1, len(time_array)):
            raise ValueError('frequency array must be of length 1 or same size as time array')

        unique_frequency = np.sort(np.unique(frequency))
        angstroms = nu_to_lambda(unique_frequency)
        flux_lambda = model.flux(time_array, angstroms)

        if len(frequency) > 1:
            flux_lambda = pd.DataFrame(flux_lambda)
            flux_lambda.columns = unique_frequency
            flux_lambda = np.array([
                flux_lambda[freq].iloc[i] for i, freq in enumerate(frequency)])

        units = uu.erg / uu.s / uu.Hz / uu.cm ** 2.
        flux_nu = flux_lambda * nu_to_lambda(frequency) / frequency
        flux_density = (flux_nu << units).to(uu.mJy).flatten()
        return flux_density

    if kwargs['output_format'] == 'flux':
        bands = kwargs['bands']
        magnitude = model.bandmag(time=time, band=bands, magsys='ab')
        return np.nan_to_num(sed.bandpass_magnitude_to_flux(magnitude=magnitude, bands=bands))
    elif kwargs['output_format'] == 'magnitude':
        bands = kwargs['bands']
        magnitude = model.bandmag(time=time, band=bands, magsys='ab')
        return np.nan_to_num(magnitude)
    elif kwargs['output_format'] == 'sncosmo_source':
        return model

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2007A%26A...466...11G/abstract, sncosmo')
def salt2(time, redshift, x0, x1, c, peak_time, **kwargs):
    """
    A wrapper to the salt2 model in sncosmo

    :param time: time in days in observer frame (in mjd days)
    :param redshift: redshift
    :param x0: x0
    :param x1: x1
    :param c: c
    :param peak_time: peak time in mjd
    :param kwargs: Additional keyword arguments
    :param cosmology: astropy cosmology object by default set to Planck18
    :param mw_extinction: Boolean for whether there is MW extinction or not. Default True
    :param host_extinction: Boolean for whether there is host extinction or not. Default True
            if used adds an extra parameter ebv which must also be in kwargs; host galaxy E(B-V). Set to 0.1 by default
    :param use_set_peak_magnitude: Boolean for whether to set the peak magnitude or not. Default False,
        if True the following keyword arguments also apply. Else the brightness is set by the model_kwargs.
    :param peak_abs_mag: SNe peak absolute magnitude default set to -19
    :param peak_abs_mag_band: Band corresponding to the peak abs mag limit, default to standard::b. Must be in SNCosmo
    :param magnitude_system: Mag system; default ab
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :return: set by output format - 'flux_density', 'magnitude', 'flux', 'sncosmo_source'
    """
    kwargs['sncosmo_model'] = 'salt2'
    kwargs['peak_time'] = peak_time
    model_kwargs = {'x0':x0, 'x1':x1, 'c':c}
    out = sncosmo_models(time=time, redshift=redshift, model_kwargs=model_kwargs, **kwargs)
    return out

@citation_wrapper('https://arxiv.org/abs/1908.05228, SN1998bw papers..., sncosmo, redback')
def sn1998bw_template(time, redshift, amplitude, **kwargs):
    """
    A wrapper to the SN1998bw template. Only valid between 1100-11000 Angstrom and 0.01 to 90 days post explosion in rest frame

    Parameters
    ----------
    time
        time in days in observer frame (post explosion)
    redshift
        redshift
    amplitude
        amplitude scaling factor, where 1.0 is the original brightness of SN1998bw; and f_lambda is scaled by this factor
    kwargs
        Additional keyword arguments required by redback.
    frequency
        Required if output_format is 'flux_density'. frequency to calculate - Must be same length as time array or a single number).
    bands
        Required if output_format is 'magnitude' or 'flux'.
    output_format
        'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    cosmology
        Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    Returns
    -------
        set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'

    """
    import sncosmo
    model = sncosmo.Model(source='v19-1998bw')
    original_redshift = 0.0085
    cosmology = kwargs.get("cosmology", cosmo)
    original_dl =  (43*uu.Mpc).to(uu.cm).value

    # From roughly matching to Galama+ or Clocchiatti+1998bw light curves
    original_peak_time = 15
    model.set(z=original_redshift, t0=original_peak_time)
    model.set_source_peakmag(14.25, band='bessellb', magsys='ab')
    tts = np.geomspace(0.01, 90, 200)
    lls = np.linspace(1620, 11000, 300)
    f_lambda = model.flux(tts, lls) #erg/s/cm^2/Angstrom.
    # f_lambda is observer-frame flux: f = L / (4*pi*dl^2*(1+z)), so L = f*4*pi*dl^2*(1+z)
    l_lambda = f_lambda * 4 * np.pi * original_dl**2 * (1 + original_redshift)  # erg/s/Angstrom

    # We consider this the rest frame spectrum of 1998bw. Now we can redshift it and scale it.
    time_obs = tts * (1 + redshift)
    lambda_obs = lls * (1 + redshift)
    dl_new = cosmology.luminosity_distance(redshift).cgs.value
    f_lambda_obs = l_lambda / (4 * np.pi * dl_new**2)
    f_lambda_obs = amplitude * f_lambda_obs / (1 + redshift) # accounting for bandwidth stretching
    f_lambda_obs = f_lambda_obs * uu.erg / uu.s / uu.cm ** 2 / uu.Angstrom
    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        # work in obs frame
        ff_array = lambda_to_nu(lambda_obs)

        # Convert flux density to mJy
        fmjy = f_lambda_obs.to(uu.mJy, equivalencies=uu.spectral_density(wav=lambda_obs * uu.Angstrom)).value
        # Create interpolator on obs frame grid
        flux_interpolator = RegularGridInterpolator(
            (time_obs, ff_array),
            fmjy,
            bounds_error=False,
            fill_value=0.0)

        # Prepare points for interpolation
        if isinstance(frequency, (int, float)):
            frequency = np.ones_like(time) * frequency

        # Create points for evaluation
        points = np.column_stack((time, frequency))

        # Return interpolated flux density with (1+z) correction for observer frame
        return flux_interpolator(points)
    elif kwargs['output_format'] == 'spectra':
        return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_obs,
                                                                    lambdas=lambda_obs,
                                                                    spectra=f_lambda_obs)
    else:
        return sed.get_correct_output_format_from_spectra(time=time, time_eval=time_obs,
                                                          spectra=f_lambda_obs, lambda_array=lambda_obs,
                                                          **kwargs)


@citation_wrapper('Levan et al. 2026 (in prep), sn1998bw_template, sncosmo, redback')
def sn1998bw_template_with_extrapolation(time, redshift, amplitude, **kwargs):
    """
    A wrapper to the SN1998bw template now including extrapolation over a wider range of frequencies (Optical to NIR). 
    Now valid between 100 - 1,000,000 Angstroms and 0.1 to 200 days post explosion in rest frame.

    Parameters
    ----------
    time
        time in days in observer frame (post explosion)
    redshift
        redshift
    amplitude
        amplitude scaling factor, where 1.0 is the original brightness of SN1998bw; and f_lambda is scaled by this factor
    kwargs
        Additional keyword arguments required by redback.
    frequency
        Required if output_format is 'flux_density'. frequency to calculate - Must be same length as time array or a single number).
    bands
        Required if output_format is 'magnitude' or 'flux'.
    output_format
        'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    cosmology
        Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    Returns
    -------
        set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'

    """
    from astropy.modeling.models import BlackBody
    import sncosmo
    model = sncosmo.Model(source='v19-1998bw')
    original_redshift = 0.0085
    cosmology = kwargs.get("cosmology", cosmo)
    original_dl = (43.*uu.Mpc).to(uu.cm).value

    # From roughly matching to Galama+ or Clocchiatti+1998bw light curves
    original_peak_time = 15
    model.set(z=original_redshift, t0=original_peak_time)
    model.set_source_peakmag(14.25, band='bessellb', magsys='ab')
    #define extended time and wavelength ranges
    tts = np.geomspace(0.1, 120, 100)
    lls_rest = np.logspace(2, 6, 500) 
    f_lambda_grid = np.zeros((len(tts), len(lls_rest))) #erg/s/cm^2/Angstrom.
    #define reliable template range which extrapolates from points slightly within the boundary of the function to avoid harsh drop off 
    blue_lim, red_lim = 1700, 10000 
    #array of observer times and wavelengths 
    time_obs = tts * (1 + redshift)
    lambda_obs = lls_rest * (1 + redshift) 
    dl_new = cosmology.luminosity_distance(redshift).cgs.value
    # We consider this the rest frame spectrum of 1998bw. Now we can redshift it and scale it.
    for i, t_rest in enumerate(tts):
        
        #Introduce Blackbody for extrapolation
        T = 12000 * (max(t_rest, 1) / 15)**-0.35 
        T = np.clip(T, 3500, 25000)
        bb = BlackBody(temperature=T * uu.K)
        
        def bb_unit_lambda(w):
            return (bb(w * uu.Angstrom) * np.pi * uu.sr).to(
                uu.erg / (uu.s * uu.cm**2 * uu.Angstrom), 
                equivalencies=uu.spectral_density(w * uu.Angstrom)).value

        # Get template flux at edges
        f_blue_anchor = model.flux(t_rest, blue_lim)
        f_red_anchor = model.flux(t_rest, red_lim)
        
        s_blue = f_blue_anchor / bb_unit_lambda(blue_lim) if f_blue_anchor > 1e-20 else 0
        s_red = f_red_anchor / bb_unit_lambda(red_lim) if f_red_anchor > 1e-20 else 0

        f_row = np.zeros_like(lls_rest)
    
        mask_mid = (lls_rest >= blue_lim) & (lls_rest <= red_lim)
        f_row[mask_mid] = model.flux(t_rest, lls_rest[mask_mid])
        # IR Extrapolation (for J, H, K)
        f_row[lls_rest > red_lim] = bb_unit_lambda(lls_rest[lls_rest > red_lim]) * s_red
        # UV Extrapolation
        f_row[lls_rest < blue_lim] = bb_unit_lambda(lls_rest[lls_rest < blue_lim]) * s_blue
        # Scale to luminosity then back to new observer distance.
        # f_lambda is observer-frame: f = L / (4*pi*dl^2*(1+z)), so L = f*4*pi*dl^2*(1+z)
        l_lambda = f_row * 4 * np.pi * original_dl**2 * (1 + original_redshift)
        f_lambda_obs = amplitude * (l_lambda / (4 * np.pi * dl_new**2)) / (1 + redshift)
        f_lambda_grid[i, :] = f_lambda_obs

    # Final conversion and interpolation
    #set by output format - ‘flux_density’, ‘magnitude’, ‘spectra’, ‘flux’, ‘sncosmo_source’
    obs_wavelengths = lls_rest * (1 + redshift)
    if kwargs.get('output_format') == 'flux_density':
        # Convert flux density to mJy
        f_mjy = (f_lambda_grid * (uu.erg / (uu.s * uu.cm**2 * uu.Angstrom))).to(
            uu.mJy, equivalencies=uu.spectral_density(obs_wavelengths * uu.Angstrom)).value

        obs_freqs = 2.99792458e18 / obs_wavelengths
        # Create interpolator on obs frame grid
        interp = RegularGridInterpolator((time_obs, np.flip(obs_freqs)), np.flip(f_mjy, axis=1),
                                        bounds_error=False, fill_value=0.0)

        # Prepare points for interpolation
        f_eval = np.atleast_1d(kwargs.get('frequency'))
        t_eval = np.atleast_1d(time)
        if f_eval.size == 1:
            f_eval = np.full_like(t_eval, f_eval)
        # Create points for evaluation
        points = np.column_stack((t_eval, f_eval))
        # Return interpolated flux density with (1+z) correction for observer frame
        return interp(points)

    elif kwargs.get('output_format') == 'spectra':
            # Use the full grid, not the last row
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(
                time=time_obs,
                lambdas=lambda_obs,
                spectra=f_lambda_grid # Changed from f_lambda_obs
            )
    else:
        # Use the full grid here too
        return sed.get_correct_output_format_from_spectra(
            time=time, 
            time_eval=time_obs,
            spectra=f_lambda_grid, # Changed from f_lambda_obs
            lambda_array=lambda_obs,
            **kwargs
            )

@citation_wrapper('redback')
def exponential_powerlaw_bolometric(time, lbol_0, alpha_1, alpha_2, tpeak_d, **kwargs):
    """
    :param time: rest frame time in days
    :param lbol_0: bolometric luminosity scale in cgs
    :param alpha_1: first exponent
    :param alpha_2: second exponent
    :param tpeak_d: peak time in days
    :param kwargs: Must be all the kwargs required by the specific interaction_process
            e.g., for Diffusion: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
        Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :return: bolometric_luminosity
    """
    _interaction_process = kwargs.get("interaction_process", ip.Diffusion)
    lbol = exponential_powerlaw(time, a_1=lbol_0, alpha_1=alpha_1, alpha_2=alpha_2,
                                tpeak=tpeak_d, **kwargs)
    if _interaction_process is not None:
        dense_resolution = kwargs.get("dense_resolution", 1000)
        dense_times = np.geomspace(1e-5, time[-1]+100, dense_resolution)
        dense_lbols = exponential_powerlaw(dense_times, a_1=lbol_0, alpha_1=alpha_1, alpha_2=alpha_2,
                                tpeak=tpeak_d, **kwargs)
        interaction_class = _interaction_process(time=time, dense_times=dense_times, luminosity=dense_lbols, **kwargs)
        lbol = interaction_class.new_luminosity
    return lbol

@citation_wrapper('redback')
def sn_fallback(time, redshift, logl1, tr, **kwargs):
    """
    :param time: observer frame time in days
    :param redshift: source redshift
    :param logl1: bolometric luminosity scale in log10 (cgs)
    :param tr: transition time for luminosity
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
        e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, mej (solar masses), vej (km/s), floor temperature
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is ‘flux_density’.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is ‘magnitude’ or ‘flux’.
    :param output_format: ‘flux_density’, ‘magnitude’, ‘spectra’, ‘flux’, ‘sncosmo_source’
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - ‘flux_density’, ‘magnitude’, ‘spectra’, ‘flux’, ‘sncosmo_source’
    """
    kwargs["interaction_process"] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs["photosphere"] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs["sed"] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get("cosmology", cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = fallback_lbol(time=time, logl1=logl1, tr=tr)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
              frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300) # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = fallback_lbol(time=time, logl1=logl1, tr=tr)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('redback')
def sn_nickel_fallback(time, redshift, mej, f_nickel, logl1, tr, **kwargs):
    """
    :param time: observer frame time in days
    :param redshift: source redshift
    :param mej: total ejecta mass in solar masses
    :param f_nickel: fraction of nickel mass
    :param logl1: bolometric luminosity scale in log10 (cgs)
    :param tr: transition time for luminosity
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
        e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, mej (solar masses), vej (km/s), floor temperature
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is ‘flux_density’.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is ‘magnitude’ or ‘flux’.
    :param output_format: ‘flux_density’, ‘magnitude’, ‘spectra’, ‘flux’, ‘sncosmo_source’
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - ‘flux_density’, ‘magnitude’, ‘spectra’, ‘flux’, ‘sncosmo_source’
    """
    kwargs["interaction_process"] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs["photosphere"] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs["sed"] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get("cosmology", cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)       
        lbol = fallback_lbol(time=time, logl1=logl1, tr=tr) + _nickelcobalt_engine(time=time, f_nickel=f_nickel, mej=mej)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
              frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300) # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = fallback_lbol(time=time, logl1=logl1, tr=tr) + _nickelcobalt_engine(time=time, f_nickel=f_nickel, mej=mej)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)                                                              

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2018ApJS..236....6G/abstract')
def sn_exponential_powerlaw(time, redshift, lbol_0, alpha_1, alpha_2, tpeak_d, **kwargs):
    """
    :param time: observer frame time in days
    :param redshift: source redshift
    :param lbol_0: bolometric luminosity scale in cgs
    :param alpha_1: first exponent
    :param alpha_2: second exponent
    :param tpeak_d: peak time in days
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
        e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, mej (solar masses), vej (km/s), floor temperature
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = exponential_powerlaw_bolometric(time=time, lbol_0=lbol_0,
                                           alpha_1=alpha_1,alpha_2=alpha_2, tpeak_d=tpeak_d, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
              frequency=frequency, luminosity_distance=dl)

        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300) # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = exponential_powerlaw_bolometric(time=time, lbol_0=lbol_0,
                                           alpha_1=alpha_1,alpha_2=alpha_2, tpeak_d=tpeak_d, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

def _nickelcobalt_engine(time, f_nickel, mej, **kwargs):
    """
    :param time: time in days
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param kwargs: None
    :return: bolometric_luminosity
    """
    '1994ApJS...92..527N'
    ni56_lum = 6.45e43
    co56_lum = 1.45e43
    ni56_life = 8.8  # days
    co56_life = 111.3  # days
    nickel_mass = f_nickel * mej
    lbol = nickel_mass * (ni56_lum*np.exp(-time/ni56_life) + co56_lum * np.exp(-time/co56_life))
    return lbol

_NickelMixingGrid = namedtuple(
    '_NickelMixingGrid', ['velocity', 'velocity_cgs', 'velocity_edges_cgs', 'mass', 'nickel_mass'])


def _power_integral(lower, upper, exponent):
    """Integrate x**exponent between positive bounds."""
    if exponent == -1.0:
        return np.log(upper / lower)
    if lower == 0.0:
        return upper ** (exponent + 1.0) / (exponent + 1.0)
    return (upper ** (exponent + 1.0) - lower ** (exponent + 1.0)) / (exponent + 1.0)


def _broken_power_law_moments(edges, break_velocity, delta, n):
    """Return shell integrals of dM and v**2 dM for a broken power law."""
    x_edges = edges / break_velocity
    mass = np.zeros(len(edges) - 1)
    velocity_second_moment = np.zeros_like(mass)
    for ii, (lower, upper) in enumerate(zip(x_edges[:-1], x_edges[1:])):
        inner_upper = min(upper, 1.0)
        if inner_upper > lower:
            mass[ii] += _power_integral(lower, inner_upper, 2.0 - delta)
            velocity_second_moment[ii] += _power_integral(lower, inner_upper, 4.0 - delta)
        outer_lower = max(lower, 1.0)
        if upper > outer_lower:
            mass[ii] += _power_integral(outer_lower, upper, 2.0 - n)
            velocity_second_moment[ii] += _power_integral(outer_lower, upper, 4.0 - n)
    return break_velocity * mass, break_velocity ** 3 * velocity_second_moment


def _build_nickelmixing_grid(vmin, esn, mej, f_nickel, f_mixing, mass_len,
                             vmax, delta=1.0, n=12.0,
                             density_profile='broken_power_law', beta=3.0):
    """Build a mass- and energy-conserving homologous ejecta grid."""
    values = (vmin, esn, mej, f_nickel, f_mixing, vmax, delta, n, beta)
    if not np.all(np.isfinite(values)):
        raise ValueError("nickel-mixing grid parameters must be finite")
    if esn <= 0 or mej <= 0 or vmin <= 0 or vmax <= vmin:
        raise ValueError("esn, mej, and vmin must be positive, with vmax > vmin")
    if mass_len < 2:
        raise ValueError("mass_len must be at least 2")
    if not 0 <= f_nickel <= f_mixing <= 1 or f_mixing == 0:
        raise ValueError("nickel fractions must satisfy 0 <= f_nickel <= f_mixing <= 1 and f_mixing > 0")

    if density_profile in ('broken_power_law', 'broken_powerlaw'):
        if delta >= 3 or n <= 5:
            raise ValueError("broken power-law indices must satisfy delta < 3 and n > 5")
        num = 2 * (5 - delta) * (n - 5) * esn * 1e51
        denom = (3 - delta) * (n - 3) * mej * solar_mass
        break_velocity = np.sqrt(num / denom) / km_cgs
        velocity_edges = np.concatenate(([0.0], np.geomspace(vmin, vmax, mass_len)))
        mass_shape, energy_shape = _broken_power_law_moments(
            velocity_edges, break_velocity, delta, n)
    elif density_profile == 'exponential':
        velocity_scale = np.sqrt(esn * 1e51 / (6.0 * mej * solar_mass)) / km_cgs
        # Stop the grid at 12 e-folding velocities (as snmix; it holds all but
        # ~5e-4 of the mass). Out to the generic vmax the outer shells hold
        # ~1e-30 of the mass, which wastes resolution and makes the coupled
        # diffusion solve ill conditioned.
        outer_velocity = min(vmax, 12.0 * velocity_scale)
        if outer_velocity <= vmin:
            raise ValueError("vmin must be below 12 exponential velocity scales")
        velocity_edges = np.concatenate(([0.0], np.geomspace(vmin, outer_velocity, mass_len)))
        x_edges = velocity_edges / velocity_scale
        mass_shape = velocity_scale ** 3 * gamma_function(3) * -np.diff(gammaincc(3, x_edges))
        energy_shape = velocity_scale ** 5 * gamma_function(5) * -np.diff(gammaincc(5, x_edges))
    elif density_profile == 'power_law':
        velocity_edges = np.linspace(vmin, vmax, mass_len + 1)
        velocity = 0.5 * (velocity_edges[:-1] + velocity_edges[1:])
        widths = np.diff(velocity_edges)
        mass_shape = (velocity / vmin) ** (-beta) * widths
        energy_shape = mass_shape * velocity ** 2
    else:
        raise ValueError("density_profile must be 'broken_power_law', 'exponential', or 'power_law'")

    m_array = mej * mass_shape / np.sum(mass_shape)
    velocity = 0.5 * (velocity_edges[:-1] + velocity_edges[1:])
    positive_mass = mass_shape > 0
    velocity[positive_mass] = np.sqrt(
        np.divide(energy_shape[positive_mass], mass_shape[positive_mass]))
    kinetic_energy = 0.5 * np.sum(m_array * solar_mass * (velocity * km_cgs) ** 2)
    velocity_scale_correction = np.sqrt(esn * 1e51 / kinetic_energy)
    velocity *= velocity_scale_correction
    velocity_edges *= velocity_scale_correction
    if velocity_edges[-1] * km_cgs >= speed_of_light:
        raise ValueError(
            "energy-normalized ejecta grid reaches the speed of light; "
            "reduce vmax or change the density-profile parameters")

    mixed_mass = f_mixing * mej
    mass_inside = np.concatenate(([0.0], np.cumsum(m_array)[:-1]))
    mixed_shell_mass = np.clip(mixed_mass - mass_inside, 0.0, m_array)
    ni_array = mixed_shell_mass * (f_nickel / f_mixing)

    return _NickelMixingGrid(
        velocity=velocity,
        velocity_cgs=velocity * km_cgs,
        velocity_edges_cgs=velocity_edges * km_cgs,
        mass=m_array,
        nickel_mass=ni_array,
    )


def _compute_mass_and_nickel(vmin, esn, mej, f_nickel, f_mixing, mass_len,
                             vmax, delta=1.0, n=12.0):
    """Return the corrected broken-power-law ejecta and nickel distributions."""
    grid = _build_nickelmixing_grid(
        vmin=vmin, esn=esn, mej=mej, f_nickel=f_nickel,
        f_mixing=f_mixing, mass_len=mass_len, vmax=vmax,
        delta=delta, n=n, density_profile='broken_power_law')
    return grid.velocity, grid.velocity_cgs, grid.mass, grid.nickel_mass


def _angle_averaged_gamma_columns(velocity, velocity_edges, mass, n_angles=8):
    """Return isotropic gamma-ray columns at ``t=1 s`` for spherical shells.

    Emission from each source shell is represented at its mass-weighted RMS
    velocity. The angular paths through every density shell are integrated
    exactly for that representative source radius. Nickel occupying only part
    of a boundary shell, including shell zero, is not integrated over that
    sub-shell radial extent.
    """
    if n_angles < 2:
        raise ValueError("gamma_ray_angles must be at least 2")

    direction, weights = np.polynomial.legendre.leggauss(n_angles)
    source = np.asarray(velocity, dtype=float)[:, None, None]
    direction = direction[None, :, None]
    edges = np.asarray(velocity_edges, dtype=float)
    impact_squared = source ** 2 * (1.0 - direction ** 2)

    def chord_inside_sphere(radius):
        discriminant = radius[None, None, :] ** 2 - impact_squared
        intersects = discriminant > 0.0
        root = np.sqrt(np.where(intersects, discriminant, 1.0))
        exit_point = -source * direction + root
        entry_point = np.maximum(-source * direction - root, 0.0)
        return np.where(
            intersects, np.maximum(exit_point - entry_point, 0.0), 0.0)

    shell_path = (
        chord_inside_sphere(edges[1:]) - chord_inside_sphere(edges[:-1]))
    shell_volume = 4.0 * np.pi / 3.0 * np.diff(edges ** 3)
    density_at_one_second = np.asarray(mass) * solar_mass / shell_volume
    columns = np.sum(shell_path * density_at_one_second[None, None, :], axis=-1)
    return columns, weights / 2.0


def _nickelmixing(time, mej, esn, kappa, kappa_gamma, f_nickel, f_mixing,
                  temperature_floor, **kwargs):
    """
    :param time: time array to evaluate model on in source frame in seconds
    :param mej: ejecta mass in solar masses
    :param esn: explosion energy in foe
    :param kappa: gray opacity [cm²/g]. When recombination opacity is
        enabled, this is the high-temperature opacity.
    :param kappa_gamma: gamma-ray opacity (assumed constant)
    :param f_nickel: fraction of total ejecta mass that is nickel
    :param f_mixing: outer enclosed-mass fraction of the nickel-mixed region.
    :param temperature_floor: emergent blackbody temperature floor in K. Also
        the opacity transition temperature unless explicitly overridden.
    :param kwargs: Additional keyword arguments:
    :param density_profile: ``broken_power_law`` (default), ``exponential`` for
        Type Ia ejecta, or ``power_law``.
    :param use_recombination_opacity (bool): whether to transition from
        ``kappa`` to ``kappa_min`` as the ejecta cools through
        ``recombination_temperature``. Defaults to False.
    :param recombination_temperature: positive finite opacity transition
        temperature in K. Defaults to ``temperature_floor`` for compatibility.
        Setting it explicitly separates the opacity law from the SED floor.
    :param recombination_width: positive finite tanh transition width in K,
        defaults to 50000, preserving the historical broad transition.
    :param opacity_solver: ``extrapolated`` (default) evaluates the photospheric
        opacity closure using extrapolated shell energies and one energy solve
        per step. ``iterated`` solves opacity and energy self-consistently for
        convergence checks. The shell-leakage path remains first order in time.
        Both retain a single effective opacity set by the photospheric
        temperature, not a separate opacity from each shell's radiation temperature.
    :param delta (float): inner density profile exponent, used if use_broken_powerlaw is True.
    :param nn (float): outer density profile exponent, used if use_broken_powerlaw is True.
    :param beta (float): density-profile exponent for
        ``density_profile='power_law'``, defaults to 3.0. This is unrelated to
        ``diffusion_beta``.
    :param mass_len (int): number of mass shells, defaults to 400. Coupled
        diffusion requires at least 100 shells.
    :param vmax: provisional outer grid velocity before the global kinetic-
        energy normalization, in km/s. Defaults to 250000, or 150000 for the
        legacy ``power_law`` profile.
    :param vmin_frac: inner-grid scale relative to sqrt(2 E/M), defaults to 0.2.
    :param kappa_min: minimum opacity when cool, defaults to 0.001 cm²/g.
    :param diffusion_beta: legacy Arnett geometry constant used only by
        ``transport='shell_leakage'``, defaults to 13.8. Do not supply it for
        coupled diffusion.
    :param gamma_ray_angles: angular quadrature order for isotropic gamma-ray
        deposition, defaults to 8.
    :param transport: ``coupled_diffusion`` (default): finite-volume radiation
        diffusion between neighbouring optically thick shells, implicit in
        time, with a free-streaming photospheric boundary (as snmix's default);
        or ``shell_leakage``: each shell leaks independently through the
        radius-weighted shell closure with ``diffusion_beta``.
    :return: namedtuple with time_temp (days), lbol, t_photosphere, r_photosphere, tau, and v_photosphere.

    Notes
    -----
    Shell masses conserve the requested ejecta mass and kinetic energy.
    Nickel is uniform in mass fraction inside ``f_mixing``, including a
    fractional boundary shell. With ``coupled_diffusion`` (default) the shell
    energies are advanced implicitly with variable-step BDF2 (backward Euler on
    the first step), solved for the radiation energy density, and negative
    values are clipped to zero; with ``shell_leakage`` each shell uses a
    positive analytic update. For ``density_profile='exponential'`` the grid
    stops at 12 exponential velocity scales (or ``vmax`` if lower). Radioactive
    emission in each source shell is evaluated at that shell's mass-weighted
    RMS velocity.
    """
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or len(time) < 2 or np.any(~np.isfinite(time)) or np.any(time <= 0):
        raise ValueError("time must be a finite, positive one-dimensional array")
    if np.any(np.diff(time) <= 0):
        raise ValueError("time must be strictly increasing")

    tdays = time / day_to_s
    time_len = len(time)
    mass_len = int(kwargs.get('mass_len', 400))
    vmin_frac = kwargs.get('vmin_frac', 0.2)
    vmin = vmin_frac * np.sqrt(2 * esn * 1e51 / (mej * solar_mass)) / km_cgs
    use_broken_powerlaw = kwargs.get('use_broken_powerlaw', True)
    density_profile = kwargs.get(
        'density_profile', 'broken_power_law' if use_broken_powerlaw else 'power_law')
    vmax = kwargs.get(
        'vmax', 150000.0 if density_profile == 'power_law' else 250000.0)
    if 'use_gray_opacity' in kwargs:
        if 'use_recombination_opacity' in kwargs:
            raise ValueError(
                "Specify only use_recombination_opacity; use_gray_opacity is "
                "its deprecated inverse alias")
        logger.warning(
            "use_gray_opacity is deprecated; use "
            "use_recombination_opacity=not use_gray_opacity instead.")
        use_recombination_opacity = not kwargs['use_gray_opacity']
    else:
        use_recombination_opacity = kwargs.get(
            'use_recombination_opacity', False)
    delta = kwargs.get('delta', 1.0)
    nn = kwargs.get('nn', 12.0)
    beta = kwargs.get('beta', 3.0)
    gamma_ray_angles = int(kwargs.get('gamma_ray_angles', 8))
    transport = kwargs.get('transport', 'coupled_diffusion')
    if transport not in ('coupled_diffusion', 'shell_leakage'):
        raise ValueError("transport must be 'coupled_diffusion' or 'shell_leakage'")
    if transport == 'coupled_diffusion' and mass_len < 100:
        raise ValueError("coupled_diffusion requires mass_len >= 100")
    if transport == 'coupled_diffusion' and 'diffusion_beta' in kwargs:
        raise ValueError("diffusion_beta applies only to transport='shell_leakage'")
    if transport == 'shell_leakage':
        diffusion_beta = kwargs.get('diffusion_beta', 13.8)
        if not np.isfinite(diffusion_beta) or diffusion_beta <= 0:
            raise ValueError("diffusion_beta must be finite and positive")
    if 'diffusion_scale' in kwargs:
        raise ValueError(
            "diffusion_scale is obsolete; the corrected model uses the "
            "radius-weighted shell diffusion closure")

    kappa_max = kappa
    if use_recombination_opacity:
        kappa_min = kwargs.get('kappa_min', 0.001)
        if not np.isfinite(kappa_min) or kappa_min < 0:
            raise ValueError("kappa_min must be finite and non-negative")
        recombination_temperature = kwargs.get('recombination_temperature', temperature_floor)
        recombination_width = kwargs.get('recombination_width', 50000.)
        for name, value in [('recombination_temperature', recombination_temperature),
                            ('recombination_width', recombination_width)]:
            if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    grid = _build_nickelmixing_grid(
        vmin=vmin, esn=esn, mej=mej, f_nickel=f_nickel,
        f_mixing=f_mixing, mass_len=mass_len, vmax=vmax,
        delta=delta, n=nn, density_profile=density_profile, beta=beta)
    v_m = grid.velocity_cgs
    velocity_edges = grid.velocity_edges_cgs
    m_array = grid.mass
    ni_array = grid.nickel_mass

    # Radioactive decay luminosities and lifetimes (in erg/s/solar_mass and days, respectively)
    ni56_lum = 6.45e43  # in erg/s/solar mass
    co56_lum = 1.45e43
    ni56_life = 8.8  # days
    co56_life = 111.3  # days

    # Co56 decay energy carried by positron kinetic energy, deposited locally.
    co56_positron_fraction = 0.032

    # Energy deposition rate, split into gamma rays and locally trapped positrons.
    edot_gamma = (
        ni56_lum * np.exp(-tdays / ni56_life)
        + (1 - co56_positron_fraction) * co56_lum * np.exp(-tdays / co56_life))
    edot_positron = (
        co56_positron_fraction * co56_lum * np.exp(-tdays / co56_life))

    # Pre-allocate arrays
    energy_v = np.zeros((mass_len, time_len))
    lum_rad = np.zeros((mass_len, time_len))
    qdot_ni = np.zeros((mass_len, time_len))
    tau = np.zeros((mass_len, time_len))
    v_photosphere = np.zeros(time_len)
    r_photosphere = np.zeros(time_len)

    # Exact finite-volume radial columns scale as t^-2 in homologous ejecta.
    edge_cubes = velocity_edges[1:] ** 3 - velocity_edges[:-1] ** 3
    shell_column_geometry = (
        3.0 * m_array * solar_mass * np.diff(velocity_edges)
        / (4.0 * np.pi * edge_cubes))
    cumulative_column_geometry = np.cumsum(shell_column_geometry[::-1])[::-1]
    diffusion_geometry = np.cumsum((m_array * solar_mass / v_m)[::-1])[::-1]
    # Shell volumes, density times volume and interface geometry for the
    # coupled diffusion closure; all scale as powers of t in homologous ejecta.
    shell_volume_geometry = 4.0 * np.pi / 3.0 * edge_cubes
    mass_cgs = m_array * solar_mass
    log_velocity_reversed = np.log(v_m[::-1])

    # Gamma rays are emitted isotropically. Geometry is evaluated once because
    # every homologous column subsequently scales as t^-2.
    nickel_shells = ni_array > 0
    gamma_columns, gamma_weights = _angle_averaged_gamma_columns(
        velocity=v_m[nickel_shells], velocity_edges=velocity_edges,
        mass=m_array, n_angles=gamma_ray_angles)
    gamma_optical_depth = (
        kappa_gamma * gamma_columns[:, :, None] / time[None, None, :] ** 2)
    np.negative(gamma_optical_depth, out=gamma_optical_depth)
    np.exp(gamma_optical_depth, out=gamma_optical_depth)
    gamma_deposition = 1.0 - np.einsum(
        'a,sat->st', gamma_weights, gamma_optical_depth, optimize=True)
    qdot_ni[nickel_shells] = ni_array[nickel_shells, None] * (
        edot_gamma[None, :] * gamma_deposition + edot_positron[None, :])
    del gamma_columns, gamma_optical_depth, gamma_deposition

    opacity_solver = kwargs.get('opacity_solver', 'extrapolated')
    if opacity_solver not in ('extrapolated', 'iterated'):
        raise ValueError("opacity_solver must be 'extrapolated' or 'iterated'")
    if use_recombination_opacity and kappa_min > kappa_max:
        raise ValueError("kappa_min must not exceed kappa")

    for ii, t_now in enumerate(time):
        volume = shell_volume_geometry * t_now ** 3
        radius = v_m * t_now
        outer_radius = velocity_edges[1:] * t_now
        dt = 0. if ii == 0 else t_now - time[ii - 1]
        if ii <= 1:
            g, c1, c2, omega = 1., 1., 0., 0.
        else:
            omega = dt / (time[ii - 1] - time[ii - 2])
            g = (1 + omega) / (1 + 2 * omega)
            c1 = (1 + omega) ** 2 / (1 + 2 * omega)
            c2 = omega ** 2 / (1 + 2 * omega)
        if transport == 'coupled_diffusion' and ii > 0:
            predicted_energy = (1 + omega) * energy_v[:, ii - 1]
            if ii > 1:
                predicted_energy -= omega * energy_v[:, ii - 2]
            predicted_energy = np.maximum(predicted_energy, 0.)
        else:
            # The explicit leakage path already stores E(t_n) at this point.
            predicted_energy = energy_v[:, ii]

        def evaluate(opacity, solve=False):
            optical_depth = opacity * cumulative_column_geometry / t_now ** 2
            # Clamp to the shell-grid endpoints when tau=1 lies outside it.
            velocity = np.exp(np.interp(
                0., np.log(np.maximum(optical_depth[::-1], np.finfo(float).tiny)),
                log_velocity_reversed))
            photospheric_radius = velocity * t_now
            if transport == 'shell_leakage':
                escape_time = np.maximum(
                    opacity * diffusion_geometry / (diffusion_beta * speed_of_light * t_now)
                    + radius / speed_of_light, np.finfo(float).tiny)
                energy = energy_v[:, ii]
                luminosity = energy / escape_time
            else:
                extinction = np.maximum(opacity * mass_cgs / volume, 1e-300)
                weight_argument = np.log(np.maximum(optical_depth, 1e-12) / (2 / 3)) / .25
                thick_weight = 1 / (1 + np.exp(-weight_argument))
                half_width = np.maximum(outer_radius - radius, np.finfo(float).tiny)
                photospheric_conductance = 4 * np.pi * outer_radius ** 2 / (
                    4 / speed_of_light + half_width * 3 * extinction / speed_of_light)
                surface_weight = np.maximum(
                    thick_weight - np.append(thick_weight[1:], 0.), 0.)
                # The implicit solve needs no timestep-dependent escape clamp.
                escape = (surface_weight * photospheric_conductance
                          + (1 - thick_weight) * volume
                          / np.maximum(radius / speed_of_light, np.finfo(float).tiny))
                energy = predicted_energy
                if solve and ii > 0:
                    # Logarithmic conductance avoids inf * 0 in nearly empty
                    # outer shells, where diffusivity grows but thick weights vanish.
                    log_weight = -np.logaddexp(0., -weight_argument)
                    interface_radius = .5 * (radius[:-1] + radius[1:])
                    log_conductance = (
                        np.log(4 * np.pi * interface_radius ** 2 * speed_of_light / 3)
                        - np.log(.5 * (extinction[:-1] + extinction[1:]))
                        - np.log(np.diff(radius))
                        + .5 * (log_weight[:-1] + log_weight[1:]))
                    conductance = np.exp(np.minimum(log_conductance, 700.))
                    # Variable-step BDF2 for dE/dt = Q - A E, with a backward
                    # Euler startup. Solve for energy density with symmetric
                    # diagonal scaling of the positive-definite banded matrix.
                    step = g * dt
                    rhs = c1 * energy_v[:, ii - 1] + step * qdot_ni[:, ii]
                    if c2:
                        rhs -= c2 * energy_v[:, ii - 2]
                    diagonal = volume * (1 + step / t_now) + step * escape
                    diagonal[:-1] += step * conductance
                    diagonal[1:] += step * conductance
                    scale = np.sqrt(diagonal)
                    banded = np.zeros((2, mass_len))
                    banded[1] = 1.
                    banded[0, 1:] = -step * conductance / (scale[:-1] * scale[1:])
                    density = solveh_banded(banded, rhs / scale) / scale
                    energy = np.maximum(density * volume, 0.)
                luminosity = escape * energy / volume
            return energy, luminosity, optical_depth, photospheric_radius

        kappa_eff = kappa_max
        if use_recombination_opacity and ii > 0 and kappa_min < kappa_max:
            def opacity_residual(opacity):
                _, luminosity, _, photospheric_radius = evaluate(
                    opacity, solve=opacity_solver == 'iterated')
                total = np.sum(luminosity)
                temperature_opacity = (
                    (total / (4 * np.pi * photospheric_radius ** 2 * sigma_sb)) ** .25
                    if total > 0 else recombination_temperature)
                target = kappa_min + .5 * (kappa_max - kappa_min) * (
                    1 + np.tanh((temperature_opacity - recombination_temperature)
                                / recombination_width))
                return opacity - target

            # Solve only the scalar opacity closure for the predicted energy.
            # The default still performs exactly one banded energy solve/step.
            kappa_eff = brentq(opacity_residual, kappa_min, kappa_max,
                               xtol=max(1e-14, kappa_max * 1e-10))
        energy, luminosity, optical_depth, photospheric_radius = evaluate(kappa_eff, solve=True)
        energy_v[:, ii] = energy
        lum_rad[:, ii] = luminosity
        tau[:, ii] = optical_depth
        r_photosphere[ii] = photospheric_radius
        v_photosphere[ii] = photospheric_radius / t_now

        if transport == 'shell_leakage' and ii < time_len - 1:
            escape_time = np.maximum(
                kappa_eff * diffusion_geometry / (diffusion_beta * speed_of_light * t_now)
                + radius / speed_of_light, np.finfo(float).tiny)
            forward_dt = time[ii + 1] - t_now
            loss_rate = 1 / t_now + 1 / escape_time
            decay = np.exp(-loss_rate * forward_dt)
            energy_v[:, ii + 1] = (
                energy * decay + qdot_ni[:, ii] * (-np.expm1(-loss_rate * forward_dt)) / loss_rate)

    bolometric_luminosity = np.sum(lum_rad, axis=0)
    temperature = np.full(time_len, temperature_floor, dtype=float)
    valid = (r_photosphere > 0) & (bolometric_luminosity > 0)
    temperature[valid] = (
        bolometric_luminosity[valid]
        / (4.0 * np.pi * r_photosphere[valid] ** 2 * sigma_sb)) ** 0.25
    floor_mask = temperature < temperature_floor
    temperature[floor_mask] = temperature_floor
    floor_radius = floor_mask & (bolometric_luminosity > 0)
    r_photosphere[floor_radius] = np.sqrt(
        bolometric_luminosity[floor_radius]
        / (4.0 * np.pi * temperature_floor ** 4 * sigma_sb))
    dark = bolometric_luminosity <= 0
    r_photosphere[dark] = 0.0
    v_photosphere[dark] = 0.0

    outputs = namedtuple('output', ['time_temp', 'lbol', 't_photosphere',
                                    'r_photosphere', 'tau', 'v_photosphere', 'energy_v'])
    outputs.time_temp = time / day_to_s
    outputs.lbol = bolometric_luminosity
    outputs.t_photosphere = temperature
    outputs.r_photosphere = r_photosphere
    outputs.tau = tau
    outputs.energy_v = energy_v
    outputs.v_photosphere = v_photosphere
    return outputs

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2026MNRAS.552g1722S/abstract')
def nickelmixing_bolometric(time, mej, esn, kappa, kappa_gamma, f_nickel, f_mixing,
                            temperature_floor, **kwargs):
    """
    A model for the bolometric light curve of a supernova with nickel mixing.
    Note this model does not follow the paper precisely for computational reasons.

    :param time: time in source frame in days
    :param mej: ejecta mass in solar masses
    :param esn: energy of explosion in foe
    :param kappa: gray opacity
    :param kappa_gamma: gamma-ray opacity
    :param f_nickel: total nickel-to-ejecta mass ratio
    :param f_mixing: outer enclosed-mass fraction of the nickel-mixed region.
    :param kwargs: bolometric luminosity in erg/s
    :param beta: power law slope for mass distribution; m = m_0 * (v/v_min)^(-beta)
    :param stop_time: time to stop ODE at, default is 300 days
    :param mass_len: number of mass shells, defaults to 400. Coupled diffusion
        requires at least 100 shells.
    :param vmax: provisional outer grid velocity before the global kinetic-
        energy normalization, in km/s. Defaults to 250000, or 150000 for the
        legacy ``power_law`` profile
    :param dense_resolution: resolution of dense time array, default is 800
    :param density_profile: ``broken_power_law`` (default), ``exponential``, or ``power_law``.
    :param diffusion_beta: legacy Arnett geometry constant used only by
        ``transport='shell_leakage'``, defaults to 13.8. It is not part of the
        coupled finite-volume calculation.
    :param gamma_ray_angles: angular quadrature order for isotropic gamma-ray
        deposition, defaults to 8.
    :param transport: ``coupled_diffusion`` (default) or ``shell_leakage``;
        see ``_nickelmixing``.
    :param use_recombination_opacity: enable the phenomenological effective
        photospheric opacity (default False), not a shell-local ionization model.
    :param recombination_temperature: opacity transition temperature in K,
        defaults to ``temperature_floor``. Explicit values decouple the two.
    :param recombination_width: tanh transition width in K, default 50000.
        Both transition parameters must be finite and positive. Narrower
        transitions require a timestep convergence check.
    :return: bolometric luminosity

    Notes
    -----
    Nickel is uniform within the mixed region, with local mass fraction
    ``f_nickel / f_mixing``. Therefore, ``f_mixing`` must be at least
    ``f_nickel``.
    """
    time = np.asarray(time, dtype=float)
    dense_resolution = kwargs.get("dense_resolution", 800)
    stop_time = max(kwargs.get("stop_time", 300), np.max(time) * 1.01)
    time_temp = get_optimal_time_array(
        0.01, stop_time, dense_resolution, user_times=time, time_units="days")
    outputs = _nickelmixing(time_temp * 86400, mej=mej, esn=esn, kappa=kappa,
                               kappa_gamma=kappa_gamma, f_nickel=f_nickel,
                               f_mixing=f_mixing, temperature_floor=temperature_floor, **kwargs)
    lbol = outputs.lbol
    temp_times = outputs.time_temp
    func = PchipInterpolator(temp_times, lbol, extrapolate=True)
    return func(time)

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2026MNRAS.552g1722S/abstract')
def nickelmixing(time, redshift, mej, esn, kappa, kappa_gamma, f_nickel, f_mixing,
                 temperature_floor, **kwargs):
    """
    A model for the radioactive decay of a supernova with nickel mixing.
    Note this model does not follow the paper precisely for computational reasons.

    :param time: time in observer frame in days
    :param redshift: source redshift
    :param mej: ejecta mass in solar masses
    :param esn: energy of explosion in foe
    :param vmax: provisional outer grid velocity before the global kinetic-
        energy normalization, in km/s
    :param kappa: gray opacity
    :param kappa_gamma: gamma-ray opacity
    :param f_nickel: total nickel-to-ejecta mass ratio
    :param f_mixing: outer enclosed-mass fraction of the nickel-mixed region.
    :param kwargs: additional keyword arguments
    :param beta: power law slope for mass distribution; m = m_0 * (v/v_min)^(-beta)
    :param mass_len: number of mass shells, defaults to 400. Coupled diffusion
        requires at least 100 shells.
    :param density_profile: ``broken_power_law`` (default), ``exponential``, or ``power_law``.
    :param vmax: provisional outer grid velocity before the global kinetic-
        energy normalization, in km/s. Defaults to 250000, or 150000 for the
        legacy ``power_law`` profile
    :param stop_time: time to stop ODE at, default is 300 days
    :param dense_resolution: resolution of dense time array, default is 800
    :param diffusion_beta: legacy Arnett geometry constant used only by
        ``transport='shell_leakage'``, defaults to 13.8. It is not part of the
        coupled finite-volume calculation.
    :param gamma_ray_angles: angular quadrature order for isotropic gamma-ray
        deposition, defaults to 8.
    :param transport: ``coupled_diffusion`` (default) or ``shell_leakage``;
        see ``_nickelmixing``.
    :param use_recombination_opacity: enable the phenomenological effective
        photospheric opacity (default False), not a shell-local ionization model.
    :param recombination_temperature: opacity transition temperature in K,
        defaults to ``temperature_floor``. Explicit values decouple the two.
    :param recombination_width: tanh transition width in K, default 50000.
        Both transition parameters must be finite and positive. Narrower
        transitions require a timestep convergence check.
    :param frequency: Required if output_format is 'flux_density'.
    frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'

    Nickel is uniform within the mixed region, with local mass fraction
    ``f_nickel / f_mixing``. Therefore, ``f_mixing`` must be at least
    ``f_nickel``.
    """
    time = np.asarray(time, dtype=float)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    dense_resolution = kwargs.get("dense_resolution", 800)
    # Convert user times to source frame for optimal grid
    time_source_frame = time / (1. + redshift)
    stop_time = max(kwargs.get("stop_time", 300), np.max(time_source_frame) * 1.01)
    time_temp = get_optimal_time_array(0.01, stop_time, dense_resolution, user_times=time_source_frame, time_units="days")
    outputs = _nickelmixing(time_temp * 86400, mej=mej, esn=esn, kappa=kappa,
                                                     kappa_gamma=kappa_gamma, f_nickel=f_nickel,
                                                     f_mixing=f_mixing, temperature_floor=temperature_floor, **kwargs)
    time_temp = outputs.time_temp
    temperature = outputs.t_photosphere
    r_photosphere = outputs.r_photosphere
    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        # convert to source frame time and frequency
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        temp_func = interp1d(time_temp, y=temperature)
        rad_func = interp1d(time_temp, y=r_photosphere)
        temp = temp_func(time)
        rad = rad_func(time)
        flux_density = sed.blackbody_to_flux_density(temperature=temp, r_photosphere=rad, frequency=frequency, dl=dl)
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        spectra = blackbody_to_spectrum(
            temperature=temperature,
            r_photosphere=r_photosphere,
            frequency=frequency[:, None],
            dl=dl,
            redshift=redshift,
            lambda_observer_frame=lambda_observer_frame
        )
    if kwargs['output_format'] == 'spectra':
        return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                    lambdas=lambda_observer_frame,
                                                                    spectra=spectra)
    else:
        return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                      spectra=spectra, lambda_array=lambda_observer_frame,
                                                      **kwargs)

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def arnett_bolometric(time, f_nickel, mej, **kwargs):
    """
    :param time: time in days
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param kwargs: Must be all the kwargs required by the specific interaction_process
    :param interaction_process: Default is Diffusion.
        Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
        e.g., for Diffusion: kappa, kappa_gamma, vej (km/s), temperature_floor
    :return: bolometric_luminosity
    """
    _interaction_process = kwargs.get("interaction_process", ip.Diffusion)
    lbol = _nickelcobalt_engine(time=time, f_nickel=f_nickel, mej=mej)
    if _interaction_process is not None:
        dense_resolution = kwargs.get("dense_resolution", 1000)
        dense_times = np.geomspace(1e-5, time[-1]+100, dense_resolution)
        dense_lbols = _nickelcobalt_engine(time=dense_times, f_nickel=f_nickel, mej=mej)
        interaction_class = _interaction_process(time=time, dense_times=dense_times, luminosity=dense_lbols, mej=mej, **kwargs)
        lbol = interaction_class.new_luminosity
    return lbol

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def arnett(time, redshift, f_nickel, mej, **kwargs):
    """
    :param time: time in days
    :param redshift: source redshift
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
         e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300) # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def arnett_with_features(time, redshift, f_nickel, mej, **kwargs):
    """
    A version of the arnett model where SED has time-evolving spectral features.

    :param time: time in days
    :param redshift: source redshift
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
         e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is BlackbodyWithFeatures for Type Ia spectra.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :param feature_list: Optional list of spectral features. If None, uses default Type Ia features.

    Feature Parameters (dynamically numbered):
    Features are defined by groups of parameters with pattern: {param}_feature_{N}
    where N starts from 1. All features with the same N are grouped together.

    Required for each feature N:
    :param rest_wavelength_feature_N: Central wavelength in Angstroms
    :param sigma_feature_N: Gaussian width in Angstroms
    :param amplitude_feature_N: Amplitude (negative=absorption, positive=emission), percentage of continuum (e.g., -0.4 = 40% absorption)
    :param t_start_feature_N: Start time in source-frame days
    :param t_end_feature_N: End time in source-frame days

    Optional for each feature N (smooth mode only):
    :param t_rise_feature_N: Rise time in source-frame days (default: 2.0)
    :param t_fall_feature_N: Fall time in source-frame days (default: 5.0)

    General parameters:
    :param evolution_mode: 'smooth' or 'sharp' (default: 'smooth')
    :param use_default_features: If True and no custom features found, use defaults (default: True)

    Examples:
    --------
    # Single custom feature
    result = model(time, z, f_ni, mej,
                   rest_wavelength_feature_1=6355.0,
                   sigma_feature_1=400.0,
                   amplitude_feature_1=-0.4,
                   t_start_feature_1=0,
                   t_end_feature_1=30,
                   output_format='magnitude', bands='lsstg')

    # Multiple features
    result = model(time, z, f_ni, mej,
                   rest_wavelength_feature_1=6355.0, sigma_feature_1=400.0,
                   amplitude_feature_1=-0.4, t_start_feature_1=0, t_end_feature_1=40,
                   rest_wavelength_feature_2=3934.0, sigma_feature_2=300.0,
                   amplitude_feature_2=-0.5, t_start_feature_2=0, t_end_feature_2=60,
                   rest_wavelength_feature_3=8600.0, sigma_feature_3=500.0,
                   amplitude_feature_3=-0.3, t_start_feature_3=0, t_end_feature_3=50,
                   evolution_mode='smooth',
                   output_format='magnitude', bands='lsstg')

    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.BlackbodyWithSpectralFeatures)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    # Build feature list from numbered parameters
    feature_list = build_spectral_feature_list(**kwargs)

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)

        # Convert time from days to seconds for feature application
        time_seconds = time * 24 * 3600

        sed_1 = kwargs['sed'](
            temperature=photo.photosphere_temperature,
            r_photosphere=photo.r_photosphere,
            frequency=frequency,
            luminosity_distance=dl,
            time=time_seconds,
            feature_list=feature_list,
            evolution_mode=kwargs.get('evolution_mode', 'smooth')
        )
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)

    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 3000)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(
            frequency=lambda_to_nu(lambda_observer_frame),
            redshift=redshift,
            time=time_observer_frame
        )
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)

        # Convert time from days to seconds for feature application
        time_seconds = time * 24 * 3600

        sed_1 = kwargs['sed'](
            temperature=photo.photosphere_temperature,
            r_photosphere=photo.r_photosphere,
            frequency=frequency[:, None],
            luminosity_distance=dl,
            time=time_seconds,
            feature_list=feature_list,
            evolution_mode=kwargs.get('evolution_mode', 'smooth')
        )
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)

        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(
                time=time_observer_frame,
                lambdas=lambda_observer_frame,
                spectra=spectra
            )
        else:
            return sed.get_correct_output_format_from_spectra(
                time=time_obs,
                time_eval=time_observer_frame,
                spectra=spectra,
                lambda_array=lambda_observer_frame,
                **kwargs
            )

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract, Piro+2021')
def shock_cooling_and_arnett_bolometric(time, log10_mass, log10_radius, log10_energy,
                             f_nickel, mej, vej, kappa, kappa_gamma, temperature_floor, **kwargs):
    """
    Bolometric luminosity of shock cooling and arnett model

    :param time: time in days in source frame
    :param log10_mass: log10 mass of extended material in solar masses
    :param log10_radius: log10 radius of extended material in cm
    :param log10_energy: log10 energy of extended material in ergs
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param vej: velocity of ejecta in km/s
    :param kappa: opacity in cm^2/g
    :param kappa_gamma: gamma-ray opacity in cm^2/g
    :param temperature_floor: temperature floor in K
    :param kwargs: Additional keyword arguments
    :param nn: density power law slope
    :param delta: inner density power law slope
    :return: bolometric luminosity in erg/s
    """
    from redback.transient_models.shock_powered_models import shock_cooling_bolometric
    lbol_1 = shock_cooling_bolometric(time=time * day_to_s, log10_mass=log10_mass, log10_radius=log10_radius,
                                      log10_energy=log10_energy, **kwargs)
    lbol_2 = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, vej=vej, kappa=kappa,
                               kappa_gamma=kappa_gamma, temperature_floor=temperature_floor, **kwargs)
    return lbol_1 + lbol_2


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract, Piro+2021')
def shock_cooling_and_arnett(time, redshift, log10_mass, log10_radius, log10_energy,
                             f_nickel, mej, vej, kappa, kappa_gamma, temperature_floor, **kwargs):
    """
    Photometric light curve of shock cooling and arnett model

    :param time: time in days
    :param redshift: source redshift
    :param log10_mass: log10 mass of extended material in solar masses
    :param log10_radius: log10 radius of extended material in cm
    :param log10_energy: log10 energy of extended material in ergs
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param vej: velocity of ejecta in km/s
    :param kappa: opacity in cm^2/g
    :param kappa_gamma: gamma-ray opacity in cm^2/g
    :param temperature_floor: temperature floor in K
    :param kwargs: Additional keyword arguments
    :param nn: density power law slope
    :param delta: inner density power law slope
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = shock_cooling_and_arnett_bolometric(time, log10_mass=log10_mass, log10_radius=log10_radius,
                                                   log10_energy=log10_energy, f_nickel=f_nickel,
                                                   mej=mej, vej=vej, kappa=kappa, kappa_gamma=kappa_gamma,
                                                   temperature_floor=temperature_floor, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, vej=vej, temperature_floor=temperature_floor, **kwargs)

        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = shock_cooling_and_arnett_bolometric(time, log10_mass=log10_mass, log10_radius=log10_radius,
                                                   log10_energy=log10_energy, f_nickel=f_nickel,
                                                   mej=mej, vej=vej, kappa=kappa, kappa_gamma=kappa_gamma,
                                                   temperature_floor=temperature_floor, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, vej=vej, temperature_floor=temperature_floor, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('https://academic.oup.com/mnras/article/522/2/2764/7086123#443111844, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def shockcooling_morag_and_arnett_bolometric(time, v_shock, m_env, mej, f_rho, f_nickel, radius, kappa, **kwargs):
    """
    Assumes Shock cooling following Morag+ and arnett model for radioactive decay

    :param time: time in source frame in days
    :param v_shock: shock speed in km/s, also the ejecta velocity in the arnett calculation
    :param m_env: envelope mass in solar masses
    :param mej: ejecta mass in solar masses
    :param f_rho: f_rho. Typically, of order unity
    :param f_nickel: fraction of nickel mass
    :param radius: star/envelope radius in units of 10^13 cm
    :param kappa: opacity in cm^2/g
    :param kwargs: Additional parameters required by model
    :return: bolometric luminosity in erg/s
    """
    from redback.transient_models.shock_powered_models import shockcooling_morag_bolometric
    f_rho_m = f_rho * mej
    nickel_lbol = arnett_bolometric(time=time, f_nickel=f_nickel,
                                    mej=mej, interaction_process=ip.Diffusion, kappa=kappa, vej=v_shock, **kwargs)
    sbo_output = shockcooling_morag_bolometric(time=time, v_shock=v_shock, m_env=m_env, f_rho_m=f_rho_m,
                                                     radius=radius, kappa=kappa, **kwargs)
    lbol = nickel_lbol + sbo_output
    return lbol

@citation_wrapper('https://academic.oup.com/mnras/article/522/2/2764/7086123#443111844, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def shockcooling_morag_and_arnett(time, redshift, v_shock, m_env, mej, f_rho, f_nickel, radius, kappa, **kwargs):
    """
    Assumes Shock cooling following Morag+ and arnett model for radioactive decay

    :param time: time in observer frame in days
    :param redshift: source redshift
    :param v_shock: shock speed in km/s, also the ejecta velocity in the arnett calculation
    :param m_env: envelope mass in solar masses
    :param mej: ejecta mass in solar masses
    :param f_rho: f_rho. Typically, of order unity
    :param f_nickel: fraction of nickel mass
    :param radius: star/envelope radius in units of 10^13 cm
    :param kappa: opacity in cm^2/g
    :param kwargs: Additional parameters required by model
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = shockcooling_morag_and_arnett_bolometric(time=time, v_shock=v_shock, m_env=m_env, mej=mej,
                                                        f_rho=f_rho, f_nickel=f_nickel, radius=radius, kappa=kappa, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_shock, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = shockcooling_morag_and_arnett_bolometric(time=time, v_shock=v_shock, m_env=m_env, mej=mej,
                                                        f_rho=f_rho, f_nickel=f_nickel, radius=radius, kappa=kappa, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_shock, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:, None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                        lambdas=lambda_observer_frame,
                                                                        spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('https://iopscience.iop.org/article/10.3847/1538-4357/aa64df, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def shockcooling_sapirwaxman_and_arnett_bolometric(time, v_shock, m_env, mej, f_rho, f_nickel, radius, kappa, **kwargs):
    """
    Assumes Shock cooling following Sapir and Waxman and arnett model for radioactive decay

    :param time: time in source frame in days
    :param v_shock: shock speed in km/s, also the ejecta velocity in the arnett calculation
    :param m_env: envelope mass in solar masses
    :param mej: ejecta mass in solar masses
    :param f_rho: f_rho. Typically, of order unity
    :param f_nickel: fraction of nickel mass
    :param radius: star/envelope radius in units of 10^13 cm
    :param kappa: opacity in cm^2/g
    :param kwargs: Additional parameters required by model
    :param n: index of progenitor density profile, 1.5 (default) or 3.0
    :param RW: If True, use the simplified Rabinak & Waxman formulation (off by default)
    :return: bolometric luminosity in erg/s
    """
    from redback.transient_models.shock_powered_models import shockcooling_sapirandwaxman_bolometric
    f_rho_m = f_rho * mej
    nickel_lbol = arnett_bolometric(time=time, f_nickel=f_nickel,
                                    mej=mej, interaction_process=ip.Diffusion, kappa=kappa, vej=v_shock, **kwargs)
    sbo_output = shockcooling_sapirandwaxman_bolometric(time=time, v_shock=v_shock, m_env=m_env, f_rho_m=f_rho_m,
                                                     radius=radius, kappa=kappa, **kwargs)
    lbol = nickel_lbol + sbo_output
    return lbol

@citation_wrapper('https://iopscience.iop.org/article/10.3847/1538-4357/aa64df, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def shockcooling_sapirwaxman_and_arnett(time, redshift, v_shock, m_env, mej, f_rho, f_nickel, radius, kappa, **kwargs):
    """
    Assumes Shock cooling following Sapir and Waxman and arnett model for radioactive decay

    :param time: time in observer frame in days
    :param v_shock: shock speed in km/s, also the ejecta velocity in the arnett calculation
    :param m_env: envelope mass in solar masses
    :param mej: ejecta mass in solar masses
    :param f_rho: f_rho. Typically, of order unity
    :param f_nickel: fraction of nickel mass
    :param radius: star/envelope radius in units of 10^13 cm
    :param kappa: opacity in cm^2/g
    :param kwargs: Additional parameters required by model
    :param n: index of progenitor density profile, 1.5 (default) or 3.0
    :param RW: If True, use the simplified Rabinak & Waxman formulation (off by default)
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = shockcooling_sapirwaxman_and_arnett_bolometric(time=time, v_shock=v_shock, m_env=m_env, mej=mej,
                                                        f_rho=f_rho, f_nickel=f_nickel, radius=radius, kappa=kappa,
                                                        **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_shock, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = shockcooling_sapirwaxman_and_arnett_bolometric(time=time, v_shock=v_shock, m_env=m_env, mej=mej,
                                                        f_rho=f_rho, f_nickel=f_nickel, radius=radius, kappa=kappa,
                                                        **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_shock, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:, None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                        lambdas=lambda_observer_frame,
                                                                        spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('redback')
def basic_magnetar_powered_bolometric(time, p0, bp, mass_ns, theta_pb, **kwargs):
    """
    :param time: time in days in source frame
    :param p0: initial spin period
    :param bp: polar magnetic field strength in Gauss
    :param mass_ns: mass of neutron star in solar masses
    :param theta_pb: angle between spin and magnetic field axes
    :param kwargs: Must be all the kwargs required by the specific interaction_process
             e.g., for Diffusion: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
        Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :return: bolometric_luminosity
    """
    _interaction_process = kwargs.get("interaction_process", ip.Diffusion)
    lbol = basic_magnetar(time=time * day_to_s, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb)
    if _interaction_process is not None:
        dense_resolution = kwargs.get("dense_resolution", 1000)
        dense_times = np.geomspace(1e-5, time[-1]+100, dense_resolution)
        dense_lbols = basic_magnetar(time=dense_times * day_to_s, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb)
        interaction_class = _interaction_process(time=time, dense_times=dense_times, luminosity=dense_lbols,**kwargs)
        lbol = interaction_class.new_luminosity
    return lbol

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2017ApJ...850...55N/abstract')
def basic_magnetar_powered(time, redshift, p0, bp, mass_ns, theta_pb,**kwargs):
    """
    :param time: time in days in observer frame
    :param redshift: source redshift
    :param p0: initial spin period
    :param bp: polar magnetic field strength in Gauss
    :param mass_ns: mass of neutron star in solar masses
    :param theta_pb: angle between spin and magnetic field axes
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
         e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number.
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = basic_magnetar_powered_bolometric(time=time, p0=p0,bp=bp, mass_ns=mass_ns, theta_pb=theta_pb,**kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300) # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = basic_magnetar_powered_bolometric(time=time, p0=p0,bp=bp, mass_ns=mass_ns, theta_pb=theta_pb,**kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('redback')
def slsn_bolometric(time, p0, bp, mass_ns, theta_pb,**kwargs):
    """
    Same as basic magnetar_powered but with constraint on rotational_energy/kinetic_energy and nebula phase

    :param time: time in days in source frame
    :param p0: initial spin period
    :param bp: polar magnetic field strength in Gauss
    :param mass_ns: mass of neutron star in solar masses
    :param theta_pb: angle between spin and magnetic field axes
    :param kwargs: Must be all the kwargs required by the specific interaction_process
             e.g., for Diffusion: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :return: bolometric_luminosity
    """
    return basic_magnetar_powered_bolometric(time=time, p0=p0, bp=bp, mass_ns=mass_ns,
                                             theta_pb=theta_pb, **kwargs)


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2017ApJ...850...55N/abstract')
def slsn(time, redshift, p0, bp, mass_ns, theta_pb,**kwargs):
    """
    Same as basic magnetar_powered but with constraint on rotational_energy/kinetic_energy and nebula phase

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param p0: initial spin period
    :param bp: polar magnetic field strength in Gauss
    :param mass_ns: mass of neutron star in solar masses
    :param theta_pb: angle between spin and magnetic field axes
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
             e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
             and CutoffBlackbody: cutoff_wavelength, default is 3000 Angstrom
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is CutoffBlackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.CutoffBlackbody)
    cutoff_wavelength = kwargs.get('cutoff_wavelength', 3000)
    absorption_index = kwargs.get('absorption_index', 1.0)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = slsn_bolometric(time=time, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](time=time, luminosity=lbol, temperature=photo.photosphere_temperature,
                    r_photosphere=photo.r_photosphere,frequency=frequency, luminosity_distance=dl,
                    cutoff_wavelength=cutoff_wavelength, absorption_index=absorption_index)

        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)

    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = slsn_bolometric(time=time, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        full_sed = np.zeros((len(time), len(frequency)))
        ss = kwargs['sed'](time=time, temperature=photo.photosphere_temperature,
                        r_photosphere=photo.r_photosphere, frequency=frequency[:, None],
                        luminosity_distance=dl, cutoff_wavelength=cutoff_wavelength,
                        absorption_index=absorption_index, luminosity=lbol)
        full_sed = ss.flux_density.to(uu.mJy).value.T
        full_sed = full_sed * (1 + redshift)
        spectra = (full_sed * uu.mJy).to(uu.erg / uu.cm ** 2 / uu.s / uu.Angstrom,
                                    equivalencies=uu.spectral_density(wav=lambda_observer_frame * uu.Angstrom))
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2018ApJS..236....6G/abstract')
def magnetar_nickel(time, redshift, f_nickel, mej, p0, bp, mass_ns, theta_pb, **kwargs):
    """
    :param time: time in days in observer frame
    :param f_nickel: fraction of nickel mass
    :param mej: total ejecta mass in solar masses
    :param redshift: source redshift
    :param p0: initial spin period
    :param bp: polar magnetic field strength in Gauss
    :param mass_ns: mass of neutron star in solar masses
    :param theta_pb: angle between spin and magnetic field axes
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
             e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol_mag = basic_magnetar(time=time * day_to_s, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb)
        lbol_arnett = _nickelcobalt_engine(time=time, f_nickel=f_nickel, mej=mej)
        lbol = lbol_mag + lbol_arnett

        if kwargs['interaction_process'] is not None:
            dense_resolution = kwargs.get("dense_resolution", 1000)
            dense_times = np.geomspace(1e-5, time[-1]+100, dense_resolution)
            dense_lbols = _nickelcobalt_engine(time=dense_times, f_nickel=f_nickel, mej=mej)
            dense_lbols += basic_magnetar(time=dense_times * day_to_s, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb)
            interaction_class = kwargs['interaction_process'](time=time, dense_times=dense_times, luminosity=dense_lbols,
                                                              mej=mej, **kwargs)
            lbol = interaction_class.new_luminosity

        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)

        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency, luminosity_distance=dl)

        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        if kwargs['interaction_process'] is not None:
            dense_resolution = kwargs.get("dense_resolution", 1000)
            dense_times = np.geomspace(1e-5, time[-1] + 100, dense_resolution)
            dense_lbols = _nickelcobalt_engine(time=dense_times, f_nickel=f_nickel, mej=mej)
            dense_lbols += basic_magnetar(time=dense_times * day_to_s, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb)
            interaction_class = kwargs['interaction_process'](time=time, dense_times=dense_times, luminosity=dense_lbols,
                                                              mej=mej, **kwargs)
            lbol = interaction_class.new_luminosity
        else:
            lbol_mag = basic_magnetar(time=time * day_to_s, p0=p0, bp=bp, mass_ns=mass_ns, theta_pb=theta_pb)
            lbol_arnett = _nickelcobalt_engine(time=time, f_nickel=f_nickel, mej=mej)
            lbol = lbol_mag + lbol_arnett

        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)


@citation_wrapper('redback')
def homologous_expansion_supernova_model_bolometric(time, mej, ek, **kwargs):
    """
    Assumes homologous expansion to transform kinetic energy to ejecta velocity

    :param time: time in days in source frame
    :param mej: ejecta mass in solar masses
    :param ek: kinetic energy in ergs
    :param kwargs: Must be all the kwargs required by the specific interaction_process
        e.g., for Diffusion: kappa, kappa_gamma, vej (km/s), temperature_floor
        'base model' from homologous_expansion_models list
    :param interaction_process: Default is Diffusion.
        Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :return: bolometric_luminosity
    """
    from redback.model_library import modules_dict  # import model library in function to avoid circular dependency
    base_model = kwargs.get('base_model', 'arnett_bolometric')
    if isfunction(base_model):
        function = base_model
    elif base_model not in homologous_expansion_models:
        logger.warning('{} is not implemented as a base model'.format(base_model))
        raise ValueError('Please choose a different base model')
    elif isinstance(base_model, str):
        function = modules_dict['supernova_models'][base_model]
    else:
        raise ValueError("Not a valid base model.")
    v_ejecta = np.sqrt(10.0 * ek / (3.0 * mej * solar_mass)) / km_cgs
    kwargs['vej'] = v_ejecta
    kwargs['mej'] = mej
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    lbol = function(time, **kwargs)
    if kwargs['output_format'] in ['spectra', 'flux', 'flux_density', 'magnitude']:
        return lbol, kwargs
    else:
        return lbol

@citation_wrapper('redback')
def thin_shell_supernova_model_bolometric(time, mej, ek, **kwargs):
    """
    Assumes thin shell ejecta to transform kinetic energy into ejecta velocity

    :param time: time in days in source frame
    :param mej: ejecta mass in solar masses
    :param ek: kinetic energy in ergs
    :param kwargs: Must be all the kwargs required by the specific interaction_process
             e.g., for Diffusion: kappa, kappa_gamma, vej (km/s), temperature_floor,
             'base model' from homologous_expansion_models list
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :return: bolometric_luminosity
    """
    from redback.model_library import modules_dict  # import model library in function to avoid circular dependency
    base_model = kwargs.get('base_model', 'arnett_bolometric')
    if isfunction(base_model):
        function = base_model
    elif base_model not in homologous_expansion_models:
        logger.warning('{} is not implemented as a base model'.format(base_model))
        raise ValueError('Please choose a different base model')
    elif isinstance(base_model, str):
        function = modules_dict['supernova_models'][base_model]
    else:
        raise ValueError("Not a valid base model.")
    v_ejecta = np.sqrt(2.0 * ek / (mej * solar_mass)) / km_cgs
    kwargs['vej'] = v_ejecta
    kwargs['mej'] = mej

    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    lbol = function(time, **kwargs)
    if kwargs['output_format'] in ['spectra', 'flux', 'flux_density', 'magnitude']:
        return lbol, kwargs
    else:
        return lbol


@citation_wrapper('redback')
def homologous_expansion_supernova(time, redshift, mej, ek, **kwargs):
    """
    Assumes homologous expansion to transform kinetic energy to ejecta velocity

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param mej: ejecta mass in solar masses
    :param ek: kinetic energy in ergs
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
        e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
        'base model' from homologous_expansion_models list
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol, kwargs = homologous_expansion_supernova_model_bolometric(time=time, mej=mej, ek=ek, **kwargs)
        photo = kwargs['photosphere'] (time=time, luminosity=lbol, **kwargs)

        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency, luminosity_distance=dl)

        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol, kwargs = homologous_expansion_supernova_model_bolometric(time=time, mej=mej, ek=ek, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)

        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('redback')
def thin_shell_supernova(time, redshift, mej, ek, **kwargs):
    """
    Assumes thin shell ejecta to transform kinetic energy into ejecta velocity

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param mej: ejecta mass in solar masses
    :param ek: kinetic energy in ergs
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
             e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
             'base model' from homologous_expansion_models list
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol, kwargs = thin_shell_supernova_model_bolometric(time=time, mej=mej, ek=ek, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency, luminosity_distance=dl)

        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)

    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol, kwargs = thin_shell_supernova_model_bolometric(time=time, mej=mej, ek=ek, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

def _csm_engine(time, mej, csm_mass, vej, eta, rho, kappa, r0, **kwargs):
    """
    :param time: time in days in source frame
    :param mej: ejecta mass in solar masses
    :param csm_mass: csm mass in solar masses
    :param vej: ejecta velocity in km/s
    :param eta: csm density profile exponent
    :param rho: csm density profile amplitude
    :param kappa: opacity
    :param r0: radius of csm shell in AU
    :param kwargs: Additional keyword arguments:
            efficiency: in converting between kinetic energy and luminosity, default 0.5
            delta: default 1,
            nn: default 12,
    :return: named tuple with 'lbol', 'r_photosphere', 'mass_csm_threshold'.
             All quantities are in CGS units: lbol in erg/s, r_photosphere in cm,
             mass_csm_threshold in grams (the optically-thick CSM mass, tau > 2/3).
    """
    mej = mej * solar_mass
    csm_mass = csm_mass * solar_mass
    r0 = r0 * au_cgs
    vej = vej * km_cgs
    Esn = 3. * vej ** 2 * mej / 10.
    ti = 1.

    delta = kwargs.get('delta', 1)
    nn = kwargs.get('nn', 12)
    efficiency = kwargs.get('efficiency', 0.5)

    csm_properties = get_csm_properties(nn, eta)
    AA = csm_properties.AA
    Bf = csm_properties.Bf
    Br = csm_properties.Br

    # Derived parameters
    # scaling constant for CSM density profile
    qq = rho * r0 ** eta
    # outer CSM shell radius
    radius_csm = ((3.0 - eta) / (4.0 * np.pi * qq) * csm_mass + r0 ** (3.0 - eta)) ** (1.0 / (3.0 - eta))
    # photosphere radius
    r_photosphere = abs((-2.0 * (1.0 - eta) / (3.0 * kappa * qq) + radius_csm ** (1.0 - eta)) ** (1.0 / (1.0 - eta)))

    # mass of the optically thick CSM (tau > 2/3).
    mass_csm_threshold = np.abs(4.0 * np.pi * qq / (3.0 - eta) * (
            r_photosphere ** (3.0 - eta) - r0 ** (3.0 - eta)))

    # g**n is scaling parameter for ejecta density profile
    g_n = (1.0 / (4.0 * np.pi * (nn - delta)) * (
            2.0 * (5.0 - delta) * (nn - 5.0) * Esn) ** ((nn - 3.) / 2.0) / (
                   (3.0 - delta) * (nn - 3.0) * mej) ** ((nn - 5.0) / 2.0))

    # time at which shock breaks out of optically thick CSM - forward shock
    t_FS = (abs((3.0 - eta) * qq ** ((3.0 - nn) / (nn - eta)) * (
            AA * g_n) ** ((eta - 3.0) / (nn - eta)) /
                (4.0 * np.pi * Bf ** (3.0 - eta))) ** (
                    (nn - eta) / ((nn - 3.0) * (3.0 - eta))) * (mass_csm_threshold) ** (
                    (nn - eta) / ((nn - 3.0) * (3.0 - eta))))

    # time at which reverse shock sweeps up all ejecta - reverse shock
    t_RS = (vej / (Br * (AA * g_n / qq) ** (
            1.0 / (nn - eta))) *
            (1.0 - (3.0 - nn) * mej /
             (4.0 * np.pi * vej **
              (3.0 - nn) * g_n)) ** (1.0 / (3.0 - nn))) ** (
                   (nn - eta) / (eta - 3.0))

    mask_RS = t_RS - time * day_to_s > 0
    mask_FS = t_FS - time * day_to_s > 0

    lbol_FS = 2.0 * np.pi / (nn - eta) ** 3 * g_n ** ((5.0 - eta) / (nn - eta)) * qq ** ((nn - 5.0) / (nn - eta)) \
              * (nn - 3.0) ** 2 * (nn - 5.0) * Bf ** (5.0 - eta) * AA ** ((5.0 - eta) / (nn - eta)) * (time * day_to_s + ti) \
              ** ((2.0 * nn + 6.0 * eta - nn * eta - 15.) / (nn - eta))

    lbol_RS = 2.0 * np.pi * (AA * g_n / qq) ** ((5.0 - nn) / (nn - eta)) * Br ** (5.0 - nn) * g_n * ((3.0 - eta) / (nn - eta)) \
              ** 3 * (time * day_to_s + ti) ** ((2.0 * nn + 6.0 * eta - nn * eta - 15.0) / (nn - eta))
    lbol_FS[~mask_FS] = 0
    lbol_RS[~mask_RS] = 0

    lbol = efficiency * (lbol_FS + lbol_RS)

    csm_output = namedtuple('csm_output', ['lbol', 'r_photosphere', 'mass_csm_threshold'])
    csm_output.lbol = lbol
    csm_output.r_photosphere = r_photosphere
    csm_output.mass_csm_threshold = mass_csm_threshold
    return csm_output


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2013ApJ...773...76C/abstract, https://ui.adsabs.harvard.edu/abs/2017ApJ...849...70V/abstract, https://ui.adsabs.harvard.edu/abs/2020RNAAS...4...16J/abstract')
def csm_interaction_bolometric(time, mej, csm_mass, vej, eta, rho, kappa, r0, **kwargs):
    """
    :param time: time in days in source frame
    :param mej: ejecta mass in solar masses
    :param csm_mass: csm mass in solar masses
    :param vej: ejecta velocity in km/s
    :param eta: csm density profile exponent
    :param rho: csm density profile amplitude
    :param kappa: opacity
    :param r0: radius of csm shell in AU
    :param kwargs: Additional keyword arguments:
            efficiency: in converting between kinetic energy and luminosity, default 0.5
            delta: default 1,
            nn: default 12,
            dense_resolution: resolution of dense engine time array, default 1000
            dense_time_min: minimum dense engine time in days, default min(0.1, min(time))
            stop_time: maximum dense engine time in days, default max(time) + 100
            csm_diffusion_method: CSM diffusion integral method. Default is "cumulative".
                Use "quadrature" for the legacy per-time integral.
            If interaction process is different kwargs must include other keyword arguments that are required.
    :param interaction_process: Default is CSMDiffusion.
        Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :return: bolometric_luminosity
    """
    time = np.atleast_1d(time)
    _interaction_process = kwargs.get("interaction_process", ip.CSMDiffusion)

    if _interaction_process is not None:
        dense_resolution = kwargs.get("dense_resolution", 1000)
        stop_time = kwargs.get("stop_time", np.max(time) + 100)
        dense_time_min = kwargs.get("dense_time_min", min(0.1, np.min(time)))
        dense_times = get_optimal_time_array(
            dense_time_min, stop_time, dense_resolution, user_times=time, time_units="days")
        csm_output = _csm_engine(time=dense_times, mej=mej, csm_mass=csm_mass, vej=vej,
                                 eta=eta, rho=rho, kappa=kappa, r0=r0, **kwargs)
        dense_lbols = csm_output.lbol
        r_photosphere = csm_output.r_photosphere
        mass_csm_threshold = csm_output.mass_csm_threshold
        interaction_class = _interaction_process(time=time, dense_times=dense_times, luminosity=dense_lbols,
                                                kappa=kappa, r_photosphere=r_photosphere,
                                                mass_csm_threshold=mass_csm_threshold, csm_mass=csm_mass, **kwargs)
        lbol = interaction_class.new_luminosity
    else:
        csm_output = _csm_engine(time=time, mej=mej, csm_mass=csm_mass, vej=vej,
                                 eta=eta, rho=rho, kappa=kappa, r0=r0, **kwargs)
        lbol = csm_output.lbol
    return lbol


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2013ApJ...773...76C/abstract, https://ui.adsabs.harvard.edu/abs/2017ApJ...849...70V/abstract, https://ui.adsabs.harvard.edu/abs/2020RNAAS...4...16J/abstract')
def csm_interaction(time, redshift, mej, csm_mass, vej, eta, rho, kappa, r0, **kwargs):
    """
    :param time: time in days in observer frame
    :param redshift: source redshift
    :param mej: ejecta mass in solar masses
    :param csm_mass: csm mass in solar masses
    :param vej: ejecta velocity in km/s
    :param eta: csm density profile exponent
    :param rho: csm density profile amplitude
    :param kappa: opacity
    :param r0: radius of csm shell in AU
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
             e.g., for Diffusion and TemperatureFloor: kappa_gamma, temperature_floor
             'base model' from homologous_expansion_models list
    :param interaction_process: Default is CSMDiffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.CSMDiffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)

        lbol = csm_interaction_bolometric(time=time, mej=mej, csm_mass=csm_mass, vej=vej, eta=eta,
                                          rho=rho, kappa=kappa, r0=r0, **kwargs)

        photo = kwargs['photosphere'](time=time, luminosity=lbol, vej=vej, **kwargs)

        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency, luminosity_distance=dl)

        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 500, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = csm_interaction_bolometric(time=time, mej=mej, csm_mass=csm_mass, vej=vej, eta=eta,
                                          rho=rho, kappa=kappa, r0=r0, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, vej=vej, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:, None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2013ApJ...773...76C/abstract, https://ui.adsabs.harvard.edu/abs/2017ApJ...849...70V/abstract, https://ui.adsabs.harvard.edu/abs/2020RNAAS...4...16J/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def csm_nickel_bolometric(time, mej, f_nickel, csm_mass, ek, eta, rho, kappa, r0, **kwargs):
    """
    Bolometric luminosity for CSM and nickel engine with homologous expansion.
    Nickel photons diffuse through both the ejecta and the optically-thick CSM shell.
    The nickel engine luminosity is computed with the true mej (so nickel_mass = f_nickel * mej
    is correct), but the Diffusion interaction process uses mej_eff = mej + mass_csm_threshold
    to capture the additional diffusion delay through the optically-thick CSM shell.
    Note: _csm_engine converts all inputs to CGS internally, so mass_csm_threshold
    is returned in grams; dividing by solar_mass converts it back to solar masses
    before adding to mej.

    :param time: time in days in source frame
    :param mej: ejecta mass in solar masses
    :param f_nickel: fraction of nickel mass
    :param csm_mass: csm mass in solar masses
    :param ek: kinetic energy in ergs
    :param eta: csm density profile exponent
    :param rho: csm density profile amplitude
    :param kappa: opacity
    :param r0: radius of csm shell in AU
    :param kwargs: kappa_gamma, csm_diffusion_method, and any kwarg to change
        any other input physics/parameters from default.
    :return: bolometric_luminosity
    """
    time = np.atleast_1d(time)
    vej = np.sqrt(2.0 * ek / (mej * solar_mass)) / km_cgs
    dense_resolution = kwargs.get("dense_resolution", 1000)
    stop_time = kwargs.get("stop_time", np.max(time) + 100)
    dense_time_min = kwargs.get("dense_time_min", min(0.01, np.min(time)))
    dense_times = get_optimal_time_array(
        dense_time_min, stop_time, dense_resolution, user_times=time, time_units="days")
    csm_output = _csm_engine(time=dense_times, mej=mej, csm_mass=csm_mass, vej=vej,
                             eta=eta, rho=rho, kappa=kappa, r0=r0, **kwargs)
    mej_eff = mej + csm_output.mass_csm_threshold / solar_mass
    # Compute nickel engine luminosity with true mej (so nickel_mass = f_nickel * mej is correct),
    # then diffuse through mej_eff (ejecta + optically-thick CSM) for the correct timescale.
    # Passing mej_eff to arnett_bolometric would incorrectly inflate the nickel mass.
    dense_nickel_lbol = _nickelcobalt_engine(time=dense_times, f_nickel=f_nickel, mej=mej)
    nickel_lbol = ip.Diffusion(time=time, dense_times=dense_times, luminosity=dense_nickel_lbol,
                               mej=mej_eff, vej=vej, kappa=kappa, **kwargs).new_luminosity
    csm_lbol = ip.CSMDiffusion(time=time, dense_times=dense_times, luminosity=csm_output.lbol,
                               kappa=kappa, r_photosphere=csm_output.r_photosphere,
                               mass_csm_threshold=csm_output.mass_csm_threshold,
                               csm_mass=csm_mass, **kwargs).new_luminosity
    return nickel_lbol + csm_lbol


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2013ApJ...773...76C/abstract, https://ui.adsabs.harvard.edu/abs/2017ApJ...849...70V/abstract, https://ui.adsabs.harvard.edu/abs/2020RNAAS...4...16J/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def csm_nickel(time, redshift, mej, f_nickel, csm_mass, ek, eta, rho, kappa, r0, **kwargs):
    """
    Assumes csm and nickel engine with homologous expansion

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param mej: ejecta mass in solar masses
    :param csm_mass: csm mass in solar masses
    :param ek: kinetic energy in ergs
    :param eta: csm density profile exponent
    :param rho: csm density profile amplitude
    :param kappa: opacity
    :param r0: radius of csm shell in AU
    :param kwargs: kappa_gamma, temperature_floor, and any kwarg to
                change any other input physics/parameters from default.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    vej = np.sqrt(2.0 * ek / (mej * solar_mass)) / km_cgs

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = csm_nickel_bolometric(time=time, mej=mej, f_nickel=f_nickel, csm_mass=csm_mass,
                                     ek=ek, eta=eta, rho=rho, kappa=kappa, r0=r0, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=vej, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = csm_nickel_bolometric(time=time, mej=mej, f_nickel=f_nickel, csm_mass=csm_mass,
                                     ek=ek, eta=eta, rho=rho, kappa=kappa, r0=r0, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=vej, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)


@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2018ApJS..236....6G/abstract')
def type_1a(time, redshift, f_nickel, mej, **kwargs):
    """
    A nickel powered explosion with line absorption and cutoff blackbody SED for SNe 1A.

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param f_nickel: fraction of nickel mass
    :param mej: ejecta mass in solar masses
    :param kwargs: kappa, kappa_gamma, vej (km/s),
        temperature_floor (K), cutoff_wavelength (default is 3000 Angstrom)
    :param line_wavelength: line wavelength in angstrom, default is 7.5e3 Angstrom in observer frame
    :param line_width: line width in angstrom, default is 500
    :param line_time: line time, default is 50
    :param line_duration: line duration, default is 25
    :param line_amplitude: line amplitude, default is 0.3
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number.
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be an astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    cutoff_wavelength = kwargs.get('cutoff_wavelength', 3000)
    absorption_index = kwargs.get('absorption_index', 1.0)
    line_wavelength = kwargs.get('line_wavelength', 7.5e3)
    line_width = kwargs.get('line_width', 500)
    line_time = kwargs.get('line_time', 50)
    line_duration = kwargs.get('line_duration', 25)
    line_amplitude = kwargs.get('line_amplitude', 0.3)

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej,
                                 interaction_process=ip.Diffusion, **kwargs)

        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, **kwargs)
        sed_1 = sed.CutoffBlackbody(time=time, luminosity=lbol, temperature=photo.photosphere_temperature,
                                    r_photosphere=photo.r_photosphere, frequency=frequency, luminosity_distance=dl,
                                    cutoff_wavelength=cutoff_wavelength, absorption_index=absorption_index)
        sed_2 = sed.Line(time=time, luminosity=lbol, frequency=frequency, luminosity_distance=dl,
                         sed=sed_1, line_wavelength=line_wavelength,
                         line_width=line_width, line_time=line_time,
                         line_duration=line_duration, line_amplitude=line_amplitude)
        flux_density = sed_2.flux_density.flatten()
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambdas_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambdas_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej,
                                 interaction_process=ip.Diffusion, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, **kwargs)
        # Here we construct the CutoffBlackbody SED with frequency reshaped to (n_freq, 1)
        ss = sed.CutoffBlackbody(time=time, temperature=photo.photosphere_temperature,
                                 r_photosphere=photo.r_photosphere, frequency=frequency[:, None],
                                 luminosity_distance=dl, cutoff_wavelength=cutoff_wavelength,
                                 absorption_index=absorption_index, luminosity=lbol)
        line_sed = sed.Line(time=time, luminosity=lbol, frequency=frequency[:, None],
                            luminosity_distance=dl, sed=ss,
                            line_wavelength=line_wavelength,
                            line_width=line_width,
                            line_time=line_time,
                            line_duration=line_duration,
                            line_amplitude=line_amplitude)
        full_sed = line_sed.flux_density.to(uu.mJy).value
        full_sed = full_sed * (1 + redshift)
        # The following line converts the full SED (in mJy) to erg/s/cm^2/Angstrom.
        spectra = (full_sed * uu.mJy).to(uu.erg / uu.cm ** 2 / uu.s / uu.Angstrom,
                                         equivalencies=uu.spectral_density(
                                             wav=(lambdas_observer_frame.reshape(-1, 1) * uu.Angstrom))).T
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambdas_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambdas_observer_frame,
                                                              **kwargs)

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2018ApJS..236....6G/abstract')
def type_1c(time, redshift, f_nickel, mej, pp, **kwargs):
    """
    A nickel powered explosion with synchrotron and blackbody SED's for SNe 1C.

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param f_nickel: fraction of nickel mass
    :param mej: ejecta mass in solar masses
    :param pp: power law index for synchrotron
    :param kwargs: kappa, kappa_gamma, vej (km/s), temperature_floor (K), nu_max (default is 1e9 Hz)
        source_radius (default is 1e13), f0: synchrotron normalisation (default is 1e-26).
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    nu_max = kwargs.get('nu_max', 1e9)
    f0 = kwargs.get('f0', 1e-26)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej,
                                 interaction_process=ip.Diffusion, **kwargs)

        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature,
                              r_photosphere=photo.r_photosphere,frequency=frequency, luminosity_distance=dl)
        sed_2 = sed.Synchrotron(frequency=frequency, luminosity_distance=dl, pp=pp, nu_max=nu_max,f0=f0)
        flux_density = sed_1.flux_density + sed_2.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej,
                                 interaction_process=ip.Diffusion, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature,
                              r_photosphere=photo.r_photosphere,frequency=frequency[:,None], luminosity_distance=dl)
        sed_2 = sed.Synchrotron(frequency=frequency[:, None], luminosity_distance=dl, pp=pp, nu_max=nu_max, f0=f0)
        flux_density = sed_1.flux_density + sed_2.flux_density
        fmjy = flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('redback')
def general_magnetar_slsn_bolometric(time, l0, tsd, nn, **kwargs):
    """
    :param time: time in days in source frame
    :param l0: magnetar energy normalisation in ergs
    :param tsd: magnetar spin down damping timescale in source frame days
    :param nn: braking index
    :param kwargs: Must be all the kwargs required by the specific interaction_process,
             e.g., for Diffusion: kappa, kappa_gamma, vej (km/s)
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :return: bolometric_luminosity
    """
    _interaction_process = kwargs.get("interaction_process", ip.Diffusion)

    lbol = magnetar_only(time=time * day_to_s, l0=l0, tau=tsd * day_to_s, nn=nn)
    if _interaction_process is not None:
        dense_resolution = kwargs.get("dense_resolution", 1000)
        dense_times = np.geomspace(1e-5, time[-1]+100, dense_resolution)
        dense_lbols = magnetar_only(time=dense_times * day_to_s, l0=l0, tau=tsd * day_to_s, nn=nn)
        interaction_class = _interaction_process(time=time, dense_times=dense_times,
                                                 luminosity=dense_lbols,**kwargs)
        lbol = interaction_class.new_luminosity
    return lbol

@citation_wrapper('redback')
def general_magnetar_slsn(time, redshift, l0, tsd, nn, ** kwargs):
    """
    :param time: time in days in observer frame
    :param redshift: source redshift
    :param l0: magnetar energy normalisation in ergs
    :param tsd: magnetar spin down damping timescale in source frame in days
    :param nn: braking index
    :param kwargs: Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
             e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
    :param interaction_process: Default is Diffusion.
            Can also be None in which case the output is just the raw engine luminosity, or another interaction process.
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is blackbody.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    kwargs['interaction_process'] = kwargs.get("interaction_process", ip.Diffusion)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.Blackbody)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = general_magnetar_slsn_bolometric(time=time, l0=l0, tsd=tsd, nn=nn, **kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency = frequency, luminosity_distance = dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = general_magnetar_slsn_bolometric(time=time, l0=l0, tsd=tsd, nn=nn, ** kwargs)
        photo = kwargs['photosphere'](time=time, luminosity=lbol, **kwargs)
        sed_1 = kwargs['sed'](temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                    frequency=frequency[:,None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2022MNRAS.516.4949S/abstract, https://ui.adsabs.harvard.edu/abs/2024MNRAS.527.6455O/abstract')
def general_magnetar_driven_supernova_bolometric(time, mej, E_sn, kappa, l0, tau_sd, nn, kappa_gamma, **kwargs):   
    """
    :param time: time in source frame in days
    :param mej: ejecta mass in solar units
    :param E_sn: initial supernova ejecta kinetic energy in erg
    :param kappa: opacity
    :param l0: initial magnetar spin-down luminosity in erg/s
    :param tau_sd: magnetar spin-down timescale in seconds
    :param nn: braking index
    :param kappa_gamma: gamma-ray opacity used to calculate magnetar thermalisation efficiency
    :param kwargs: Additional parameters - Must be all the kwargs required by the specific interaction_process  used
             e.g., for Diffusion: kappa, kappa_gamma, vej (km/s)
    :param pair_cascade_switch: whether to account for pair cascade losses, default is False
    :param ejecta albedo: ejecta albedo; default is 0.5
    :param pair_cascade_fraction: fraction of magnetar luminosity lost to pair cascades; default is 0.05
    :param initial_internal_energy: initial ejecta thermal energy in erg. By default this equals
        the initial kinetic energy implied by ``E_sn``, preserving the published implementation.
    :param dynamics_method: integration method passed to :func:`scipy.integrate.solve_ivp`. By default,
        ``RK45`` is used with an automatic ``LSODA`` retry if it produces an invalid physical state.
    :param dynamics_rtol: relative tolerance for the ejecta dynamics integration, default ``3e-8``
    :param dynamics_atol: optional absolute tolerance for the ejecta dynamics integration
    :param dynamics_resolution: source-grid resolution, default 1000; increase for precision checks
    :param output_format: ``dynamics_output`` to return the full dynamics; otherwise return luminosity
    :param f_nickel: Ni^56 mass as a fraction of ejecta mass
    :return: bolometric luminsoity or dynamics output
    """              
    kwargs.setdefault('dynamics_rtol', 3e-8)
    pair_cascade_switch = kwargs.get('pair_cascade_switch', False)
    dynamics_resolution = kwargs.get('dynamics_resolution', 1000)
    if int(dynamics_resolution) != dynamics_resolution:
        raise ValueError("dynamics_resolution must be an integer")
    dynamics_resolution = int(dynamics_resolution)
    if dynamics_resolution < 100:
        raise ValueError("dynamics_resolution must be at least 100")
    user_times = np.atleast_1d(np.asarray(time)) * day_to_s
    user_times = user_times[(user_times >= 1.0) & (user_times <= 1.0e8)]
    time_temp = get_optimal_time_array(
        1e0, 1e8, dynamics_resolution,
        user_times=user_times if user_times.size else None)
    magnetar_luminosity = magnetar_only(time=time_temp, l0=l0, tau=tau_sd, nn=nn)
    beta = np.sqrt(E_sn / (0.5 * mej * solar_mass)) / speed_of_light
    ejecta_radius = kwargs.pop('ejecta_radius', 1.0e11)
    n_ism = kwargs.pop('n_ism', 1.0e-5)
    
    output = _ejecta_dynamics_and_interaction(time=time_temp, mej=mej,
                                              beta=beta, ejecta_radius=ejecta_radius,
                                              kappa=kappa, n_ism=n_ism, magnetar_luminosity=magnetar_luminosity,
                                              kappa_gamma=kappa_gamma, pair_cascade_switch=pair_cascade_switch,
                                              use_gamma_ray_opacity=True, use_r_process=False, **kwargs)
    lbol_func = interp1d(time_temp, y=output.bolometric_luminosity)
    time = time * day_to_s    
    lbol = lbol_func(time)
    
    dynamics_output = namedtuple(
        'dynamics_output',
        ['v_ej', 'radius', 'tau', 'time', 'bolometric_luminosity', 'kinetic_energy', 'erad_total',
         'thermalisation_efficiency', 'magnetar_luminosity', 'erot_total'],
    )(
        v_ej=velocity_from_lorentz_factor(output.lorentz_factor) / km_cgs,
        radius=output.radius,
        tau=output.tau,
        time=output.time,
        bolometric_luminosity=output.bolometric_luminosity,
        kinetic_energy=output.kinetic_energy,
        erad_total=output.erad_total,
        thermalisation_efficiency=output.thermalisation_efficiency,
        magnetar_luminosity=magnetar_luminosity,
        erot_total=np.trapezoid(magnetar_luminosity, x=time_temp),
    )

    if kwargs['output_format'] == 'dynamics_output':
        return dynamics_output
    else:
        return lbol

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2022MNRAS.516.4949S/abstract, https://ui.adsabs.harvard.edu/abs/2024MNRAS.527.6455O/abstract')
def general_magnetar_driven_supernova(time, redshift, mej, E_sn, kappa, l0, tau_sd, nn, kappa_gamma, **kwargs):
    """
    :param time: time in observer frame in days
    :param redshift: redshift
    :param mej: ejecta mass in solar units
    :param E_sn: initial supernova ejecta kinetic energy in erg
    :param ejecta_radius: initial ejecta radius
    :param kappa: opacity
    :param n_ism: ism number density
    :param l0: initial magnetar spin-down luminosity (in erg/s)
    :param tau_sd: magnetar spin down damping timescale (in seconds)
    :param nn: braking index
    :param kappa_gamma: gamma-ray opacity used to calculate magnetar thermalisation efficiency
    :param kwargs: Additional parameters - Must be all the kwargs required by the specific interaction_process, photosphere, sed methods used
             e.g., for Diffusion and TemperatureFloor: kappa, kappa_gamma, vej (km/s), temperature_floor
             and CutoffBlackbody: cutoff_wavelength, default is 3000 Angstrom
    :param pair_cascade_switch: whether to account for pair cascade losses, default is False
    :param ejecta albedo: ejecta albedo; default is 0.5
    :param pair_cascade_fraction: fraction of magnetar luminosity lost to pair cascades; default is 0.05
    :param initial_internal_energy: initial ejecta thermal energy in erg. By default this equals
        the initial kinetic energy implied by ``E_sn``, preserving the published implementation.
    :param dynamics_method: integration method passed to :func:`scipy.integrate.solve_ivp`. By default,
        ``RK45`` is used with an automatic ``LSODA`` retry if it produces an invalid physical state.
    :param dynamics_rtol: relative tolerance for the ejecta dynamics integration, default ``3e-8``
    :param dynamics_atol: optional absolute tolerance for the ejecta dynamics integration
    :param dynamics_resolution: source-grid resolution, default 1000; increase for precision checks
    :param output_format: whether to output flux density or AB magnitude
    :param frequency: (frequency to calculate - Must be same length as time array or a single number)
    :param f_nickel: Ni^56 mass as a fraction of ejecta mass
    :param photosphere: Default is TemperatureFloor.
            kwargs must have vej or relevant parameters if using different photosphere model
    :param sed: Default is CutoffBlackbody.
    :param cosmology: cosmology used to calculate luminosity distance, default Planck18
    :return: flux density or AB magnitude or dynamics output
    """
    kwargs.setdefault('dynamics_rtol', 3e-8)
    kwargs['photosphere'] = kwargs.get("photosphere", photosphere.TemperatureFloor)
    kwargs['sed'] = kwargs.get("sed", sed.CutoffBlackbody)
    cutoff_wavelength = kwargs.get('cutoff_wavelength', 3000)
    absorption_index = kwargs.get('absorption_index', 1.0)
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    pair_cascade_switch = kwargs.get('pair_cascade_switch', False)
    ejecta_radius = kwargs.pop('ejecta_radius', 1.0e11)
    n_ism = kwargs.pop('n_ism', 1.0e-5)
    dynamics_resolution = kwargs.get('dynamics_resolution', 1000)
    if int(dynamics_resolution) != dynamics_resolution:
        raise ValueError("dynamics_resolution must be an integer")
    dynamics_resolution = int(dynamics_resolution)
    if dynamics_resolution < 100:
        raise ValueError("dynamics_resolution must be at least 100")
    
    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        user_times = np.atleast_1d(np.asarray(time)) * day_to_s
        user_times = user_times[(user_times >= 1.0) & (user_times <= 1.0e8)]
        time_temp = get_optimal_time_array(
            1e0, 1e8, dynamics_resolution,
            user_times=user_times if user_times.size else None)
        magnetar_luminosity = magnetar_only(time=time_temp, l0=l0, tau=tau_sd, nn=nn)
        beta = np.sqrt(E_sn / (0.5 * mej * solar_mass)) / speed_of_light
        output = _ejecta_dynamics_and_interaction(time=time_temp, mej=mej,
                                              beta=beta, ejecta_radius=ejecta_radius,
                                              kappa=kappa, n_ism=n_ism, magnetar_luminosity=magnetar_luminosity,
                                              kappa_gamma=kappa_gamma, pair_cascade_switch=pair_cascade_switch,
                                              use_gamma_ray_opacity=True, use_r_process=False, **kwargs)                                                                                
        vej = velocity_from_lorentz_factor(output.lorentz_factor)/km_cgs 
        kwargs['vej'] = vej                                      
        if kwargs['photosphere'] is photosphere.TemperatureFloor:
            kwargs['vej'] = output.radius / (km_cgs * time_temp)
        photo = kwargs['photosphere'](
            time=time_temp/day_to_s, luminosity=output.bolometric_luminosity, **kwargs)
        temp_func = interp1d(time_temp/day_to_s, y=photo.photosphere_temperature)
        rad_func = interp1d(time_temp/day_to_s, y=photo.r_photosphere)
        bol_func = interp1d(time_temp/day_to_s, y=output.bolometric_luminosity)
        temp = temp_func(time)
        rad = rad_func(time)  
        lbol = bol_func(time)
        sed_1 = kwargs['sed'](time=time, luminosity=lbol, temperature=temp,
                                              r_photosphere=rad, frequency=frequency, luminosity_distance=dl,
                                              cutoff_wavelength=cutoff_wavelength, absorption_index=absorption_index)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(500, 60000, 200))
        user_times = np.atleast_1d(np.asarray(time_obs)) * day_to_s / (1.0 + redshift)
        user_times = user_times[(user_times >= 1.0) & (user_times <= 1.0e8)]
        time_temp = get_optimal_time_array(
            1e0, 1e8, dynamics_resolution,
            user_times=user_times if user_times.size else None)
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                              redshift=redshift, time=time_observer_frame)
        magnetar_luminosity = magnetar_only(time=time_temp, l0=l0, tau=tau_sd, nn=nn)
        beta = np.sqrt(E_sn / (0.5 * mej * solar_mass)) / speed_of_light
        output = _ejecta_dynamics_and_interaction(time=time_temp, mej=mej,
                                              beta=beta, ejecta_radius=ejecta_radius,
                                              kappa=kappa, n_ism=n_ism, magnetar_luminosity=magnetar_luminosity,
                                              kappa_gamma=kappa_gamma, pair_cascade_switch=pair_cascade_switch,
                                              use_gamma_ray_opacity=True, use_r_process=False, **kwargs)
        vej = velocity_from_lorentz_factor(output.lorentz_factor)/km_cgs 
        kwargs['vej'] = vej
        if kwargs['photosphere'] is photosphere.TemperatureFloor:
            kwargs['vej'] = output.radius / (km_cgs * time_temp)
        photo = kwargs['photosphere'](
            time=time_temp/day_to_s, luminosity=output.bolometric_luminosity, **kwargs)
        if kwargs['output_format'] == 'dynamics_output':                                      
            erot_total = np.trapezoid(magnetar_luminosity, x=time_temp)
            erad_total = np.trapezoid(output.bolometric_luminosity, x=time_temp)
            dynamics_output = namedtuple(
                'dynamics_output',
                ['time', 'bolometric_luminosity', 'photosphere_temperature',
                 'radius', 'tau', 'kinetic_energy', 'erad_total', 'thermalisation_efficiency',
                 'v_ej', 'magnetar_luminosity', 'erot_total', 'r_photosphere'],
            )
            return dynamics_output(
                time=output.time,
                bolometric_luminosity=output.bolometric_luminosity,
                photosphere_temperature=photo.photosphere_temperature,
                radius=output.radius,
                tau=output.tau,
                kinetic_energy=output.kinetic_energy,
                erad_total=erad_total,
                thermalisation_efficiency=output.thermalisation_efficiency,
                v_ej=vej,
                magnetar_luminosity=magnetar_luminosity,
                erot_total=erot_total,
                r_photosphere=photo.r_photosphere,
            )
        else: 
            full_sed = np.zeros((len(time), len(frequency)))
            ss = kwargs['sed'](time=time_temp/day_to_s, temperature=photo.photosphere_temperature,
                            r_photosphere=photo.r_photosphere, frequency=frequency[:, None],
                            luminosity_distance=dl, cutoff_wavelength=cutoff_wavelength,
                            absorption_index=absorption_index, luminosity=output.bolometric_luminosity)
            full_sed = ss.flux_density.to(uu.mJy).value.T
            full_sed = full_sed * (1 + redshift)
            spectra = (full_sed * uu.mJy).to(uu.erg / uu.cm ** 2 / uu.s / uu.Angstrom,
                                        equivalencies=uu.spectral_density(wav=lambda_observer_frame * uu.Angstrom))
            if kwargs['output_format'] == 'spectra':
                return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame/day_to_s,
                                                                          lambdas=lambda_observer_frame,
                                                                          spectra=spectra)   
            else: 
                return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame/day_to_s,
                                                     spectra=spectra, lambda_array=lambda_observer_frame,
                                                     **kwargs)

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2022ApJ...933..238M/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def csm_shock_and_arnett_bolometric(time, mej, f_nickel, csm_mass, v_min, beta, shell_radius,
                                    shell_width_ratio, kappa, **kwargs):
    """
    Assumes CSM interaction for a shell-like CSM with a hard outer boundary and arnett model for radioactive decay

    :param time: time in days in source frame
    :param mej: ejecta mass in solar masses
    :param f_nickel: fraction of nickel mass
    :param csm_mass: csm mass in solar masses
    :param v_min: ejecta velocity in km/s
    :param beta: velocity ratio in c (beta < 1)
    :param shell_radius: radius of shell in 10^14 cm
    :param kappa: opacity
    :param shell_width_ratio: shell width ratio (deltaR/R0)
    :param kwargs: kappa_gamma, temperature_floor, and any kwarg to
                change any other input physics/parameters from default.
    :return: bolometric luminosity in erg/s
    """
    from redback.transient_models.shock_powered_models import csm_shock_breakout_bolometric
    nickel_lbol = arnett_bolometric(time=time, f_nickel=f_nickel,
                                    mej=mej, interaction_process=ip.Diffusion, kappa=kappa, vej=v_min, **kwargs)
    sbo_output = csm_shock_breakout_bolometric(time=time, v_min=v_min, beta=beta,
                                    kappa=kappa, csm_mass=csm_mass, shell_radius=shell_radius,
                                    shell_width_ratio=shell_width_ratio, **kwargs)
    lbol = nickel_lbol + sbo_output
    return lbol

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2022ApJ...933..238M/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def csm_shock_and_arnett(time, redshift, mej, f_nickel, csm_mass, v_min, beta, shell_radius,
               shell_width_ratio, kappa, **kwargs):
    """
    Assumes CSM interaction for a shell-like CSM with a hard outer boundary and arnett model for radioactive decay
    Assumes one single photosphere from the sum of the bolometric luminosities

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param mej: ejecta mass in solar masses
    :param f_nickel: fraction of nickel mass
    :param csm_mass: csm mass in solar masses
    :param v_min: ejecta velocity in km/s
    :param beta: velocity ratio in c (beta < 1)
    :param shell_radius: radius of shell in 10^14 cm
    :param kappa: opacity
    :param shell_width_ratio: shell width ratio (deltaR/R0)
    :param kwargs: kappa_gamma, temperature_floor, and any kwarg to
                change any other input physics/parameters from default.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        lbol = csm_shock_and_arnett_bolometric(time=time, mej=mej, f_nickel=f_nickel, csm_mass=csm_mass,
                                               v_min=v_min, beta=beta, shell_radius=shell_radius,
                                               shell_width_ratio=shell_width_ratio, kappa=kappa, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_min, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency, luminosity_distance=dl)
        flux_density = sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 3000, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        lbol = csm_shock_and_arnett_bolometric(time=time, mej=mej, f_nickel=f_nickel, csm_mass=csm_mass,
                                               v_min=v_min, beta=beta, shell_radius=shell_radius,
                                               shell_width_ratio=shell_width_ratio, kappa=kappa, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_min, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature, r_photosphere=photo.r_photosphere,
                              frequency=frequency[:, None], luminosity_distance=dl)
        fmjy = sed_1.flux_density.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                        lambdas=lambda_observer_frame,
                                                                        spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2022ApJ...933..238M/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def csm_shock_and_arnett_two_rphots(time, redshift, mej, f_nickel, csm_mass, v_min, beta, shell_radius,
               shell_width_ratio, kappa, **kwargs):
    """
    Assumes CSM interaction for a shell-like CSM with a hard outer boundary and arnett model for radioactive decay.
    Assumes the photospheres for the CSM-interaction and the Arnett model are different.

    :param time: time in days in observer frame
    :param redshift: source redshift
    :param mej: ejecta mass in solar masses
    :param f_nickel: fraction of nickel mass
    :param csm_mass: csm mass in solar masses
    :param v_min: ejecta velocity in km/s
    :param beta: velocity ratio in c (beta < 1)
    :param shell_radius: radius of shell in 10^14 cm
    :param kappa: opacity
    :param shell_width_ratio: shell width ratio (deltaR/R0)
    :param kwargs: kappa_gamma, temperature_floor, and any kwarg to
                change any other input physics/parameters from default.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)

        output = _csm_shock_breakout(time=time, csm_mass=csm_mass*solar_mass, v_min=v_min, beta=beta, kappa=kappa,
                                     shell_radius=shell_radius, shell_width_ratio=shell_width_ratio, **kwargs)
        r_phot = output.r_photosphere
        temp = output.temperature
        flux_density = sed.blackbody_to_flux_density(temperature=temp, r_photosphere=r_phot, dl=dl, frequency=frequency)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, vej=v_min, kappa=kappa,
                                 interaction_process=ip.Diffusion, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_min, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature,
                              r_photosphere=photo.r_photosphere, frequency=frequency, luminosity_distance=dl)
        flux_density += sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        time_obs = time
        lambda_observer_frame = kwargs.get('lambda_array', np.geomspace(100, 60000, 100))
        time_temp = get_optimal_time_array(0.1, 300, 300)  # in days
        time_observer_frame = time_temp * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        output = _csm_shock_breakout(time=time, csm_mass=csm_mass * solar_mass, v_min=v_min, beta=beta, kappa=kappa,
                                     shell_radius=shell_radius, shell_width_ratio=shell_width_ratio, **kwargs)
        fmjy = sed.blackbody_to_flux_density(temperature=output.temperature,
                                             r_photosphere=output.r_photosphere, frequency=frequency[:, None], dl=dl)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, vej=v_min, kappa=kappa,
                                 interaction_process=ip.Diffusion, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=v_min, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature,
                              r_photosphere=photo.r_photosphere, frequency=frequency[:, None], luminosity_distance=dl)
        fmjy += sed_1.flux_density
        fmjy = fmjy.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                        lambdas=lambda_observer_frame,
                                                                        spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

def shocked_cocoon_and_arnett(time, redshift, mej_c, vej_c, eta, tshock, shocked_fraction, cos_theta_cocoon, kappa,
                              mej, f_nickel, vej, **kwargs):
    """
    Emission from a shocked cocoon and arnett model for radioactive decay.
    We assume two different photospheres here.

    :param time: Time in days in observer frame
    :param redshift: redshift
    :param mej_c: cocoon mass (in solar masses)
    :param vej_c: cocoon material velocity (in c)
    :param eta: slope for the cocoon density profile
    :param tshock: shock breakout time (in seconds)
    :param shocked_fraction: fraction of the cocoon shocked
    :param cos_theta_cocoon: cosine of the cocoon opening angle
    :param kappa: opacity
    :param mej: supernova ejecta mass (in solar masses)
    :param f_nickel: fraction of nickel for ejecta mass
    :param vej: supernova ejecta velocity (in km/s)
    :param kwargs: Extra parameters used by model e.g., kappa_gamma, temperature_floor, and any kwarg to
                change any other input physics/parameters from default.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    time_obs = time

    if kwargs['output_format'] == 'flux_density':
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, redshift=redshift, time=time)
        output = _shocked_cocoon(time=time, mej=mej_c, vej=vej_c, eta=eta,
                                 tshock=tshock, shocked_fraction=shocked_fraction,
                                 cos_theta_cocoon=cos_theta_cocoon, kappa=kappa)
        flux_density = sed.blackbody_to_flux_density(temperature=output.temperature, r_photosphere=output.r_photosphere,
                                                     dl=dl, frequency=frequency)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, vej=vej,
                                 interaction_process=ip.Diffusion, kappa=kappa, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=vej, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature,
                              r_photosphere=photo.r_photosphere, frequency=frequency, luminosity_distance=dl)
        flux_density += sed_1.flux_density
        return flux_density.to(uu.mJy).value * (1 + redshift)
    else:
        lambda_observer_frame = kwargs.get('frequency_array', np.geomspace(100, 60000, 200))
        time_temp = get_optimal_time_array(1e-2, 300, 300)
        time_observer_frame = time_temp
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        output = _shocked_cocoon(time=time, mej=mej_c, vej=vej_c, eta=eta,
                                 tshock=tshock, shocked_fraction=shocked_fraction,
                                 cos_theta_cocoon=cos_theta_cocoon, kappa=kappa)
        fmjy = sed.blackbody_to_flux_density(temperature=output.temperature,
                                             r_photosphere=output.r_photosphere, frequency=frequency[:, None], dl=dl)
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, vej=vej,
                                 interaction_process=ip.Diffusion, kappa=kappa, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=vej, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature,
                              r_photosphere=photo.r_photosphere, frequency=frequency[:, None], luminosity_distance=dl)
        fmjy += sed_1.flux_density
        fmjy = fmjy.T
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                        lambdas=lambda_observer_frame,
                                                                        spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)

@citation_wrapper("https://ui.adsabs.harvard.edu/abs/2025arXiv250602107S/abstract, https://ui.adsabs.harvard.edu/abs/2023PASJ...75..634M/abstract")
def typeII_bolometric(time, progenitor, ni_mass, log10_mdot, beta, rcsm, esn, **kwargs):
    """
    Bolometric luminosity for a Type II supernova based on Sarin et al. 2025 surrogate model
    to stella grid in Moriya et al. 2023

    :param time: Time in days in source frame
    :param progenitor: in solar masses
    :param ni_mass: in solar masses
    :param log10_mdot: in solar masses per year
    :param beta: dimensionless
    :param rcsm: in 10^14 cm
    :param esn: in 10^51
    :param kwargs: None
    :return: bolometric luminosity in erg/s
    """
    from redback_surrogates.supernovamodels import typeII_lbol
    tt, lbol = typeII_lbol(time=time, progenitor=progenitor, ni_mass=ni_mass,
                      log10_mdot=log10_mdot, beta=beta, rcsm=rcsm, esn=esn, **kwargs)
    lbol_func = interp1d(tt, y=lbol, bounds_error=False, fill_value='extrapolate')
    return lbol_func(time)

@citation_wrapper("https://ui.adsabs.harvard.edu/abs/2025arXiv250602107S/abstract, https://ui.adsabs.harvard.edu/abs/2023PASJ...75..634M/abstract")
def typeII_photosphere_properties(time, progenitor, ni_mass, log10_mdot, beta, rcsm, esn, **kwargs):
    """
    Photosphere properties for a Type II supernova based on Sarin et al. 2025 surrogate model
    to stella grid in Moriya et al. 2023

    :param time: Time in days in source frame
    :param progenitor: in solar masses
    :param ni_mass: in solar masses
    :param log10_mdot: in solar masses per year
    :param beta: dimensionless
    :param rcsm: in 10^14 cm
    :param esn: in 10^51
    :param kwargs: None
    :return: photosphere properties (temperature in K, radius in cm)
    """
    from redback_surrogates.supernovamodels import typeII_photosphere
    tt, temp, rad = typeII_photosphere(time=time, progenitor=progenitor, ni_mass=ni_mass,
                      log10_mdot=log10_mdot, beta=beta, rcsm=rcsm, esn=esn, **kwargs)
    temp_func = interp1d(tt, y=temp, bounds_error=False, fill_value='extrapolate')
    rad_func = interp1d(tt, y=rad, bounds_error=False, fill_value='extrapolate')
    return temp_func(time), rad_func(time)

@citation_wrapper("https://ui.adsabs.harvard.edu/abs/2025arXiv250602107S/abstract, https://ui.adsabs.harvard.edu/abs/2023PASJ...75..634M/abstract")
def typeII_surrogate_sarin25(time, redshift, progenitor, ni_mass, log10_mdot, beta, rcsm, esn, **kwargs):
    """
    Type II supernova model based on Sarin et al. 2025 surrogate model
    to stella grid in Moriya et al. 2023

    :param time: Time in days in observer frame
    :param redshift: redshift
    :param progenitor: in solar masses
    :param ni_mass: in solar masses
    :param log10_mdot: in solar masses per year
    :param beta: dimensionless
    :param rcsm: in 10^14 cm
    :param esn: in 10^51
    :param kwargs: Additional parameters for the model, such as:
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    from redback_surrogates.supernovamodels import typeII_spectra
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs

    # Get the rest-frame spectrum using typeII_spectra
    spectra_output = typeII_spectra(
        progenitor=progenitor,
        ni_mass=ni_mass,
        log10_mdot=log10_mdot,
        beta=beta,
        rcsm=rcsm,
        esn=esn,
        **kwargs
    )

    # Extract components from the output (note: .frequency is actually wavelengths in Angstroms)
    luminosity_density = spectra_output.spectrum  # erg/s/Hz (luminosity density at rest-frame frequencies)
    lambda_rest = spectra_output.frequency.value  # Angstroms (rest-frame wavelengths)
    time_rest = spectra_output.time.value  # days (rest frame)

    # Apply cosmological dimming: L_nu / (4*pi*d_L^2) gives flux that still needs (1+z) correction
    flux_density = luminosity_density / (4 * np.pi * dl ** 2)

    # Handle different output formats
    if kwargs.get('output_format') == 'flux_density':
        # Use redback's K-correction utilities
        frequency = kwargs['frequency']
        frequency, time = calc_kcorrected_properties(frequency=frequency, time=time, redshift=redshift)

        # Convert rest-frame wavelengths to rest-frame frequencies for interpolation
        nu_rest = lambda_to_nu(lambda_rest)

        # Convert flux density to mJy
        fmjy = flux_density.to(uu.mJy).value

        # Create interpolator on rest-frame grid
        flux_interpolator = RegularGridInterpolator(
            (time_rest, nu_rest),
            fmjy,
            bounds_error=False,
            fill_value=0.0
        )

        # Prepare points for interpolation
        if isinstance(frequency, (int, float)):
            frequency = np.ones_like(time) * frequency

        # Create points for evaluation
        points = np.column_stack((time, frequency))

        # Return interpolated flux density with (1+z) correction for observer frame
        return flux_interpolator(points) * (1 + redshift)

    else:
        # Create denser grid for output (in rest frame)
        time_rest_dense = np.geomspace(np.min(time_rest), np.max(time_rest), 200)
        lambda_rest_dense = np.geomspace(np.min(lambda_rest), np.max(lambda_rest), 200)

        # Create interpolator for the flux density in rest frame
        flux_interpolator = RegularGridInterpolator(
            (time_rest, lambda_rest),
            flux_density.value,
            bounds_error=False,
            fill_value=0.0
        )

        # Create meshgrid for new grid points
        tt_mesh, ll_mesh = np.meshgrid(time_rest_dense, lambda_rest_dense, indexing='ij')
        points_to_evaluate = np.column_stack((tt_mesh.ravel(), ll_mesh.ravel()))

        # Interpolate flux density onto denser grid
        interpolated_values = flux_interpolator(points_to_evaluate)
        interpolated_flux = interpolated_values.reshape(tt_mesh.shape) * flux_density.unit

        # Convert to observer frame: times and wavelengths
        time_observer_frame = time_rest_dense * (1 + redshift)
        lambda_observer_frame = lambda_rest_dense * (1 + redshift)

        # Apply (1+z) correction to flux and convert units
        # After dividing by (1+z), flux is in observer frame at observer-frame wavelengths
        flux_observer = interpolated_flux * (1 + redshift)
        spectra = flux_observer.to(
            uu.erg / uu.cm ** 2 / uu.s / uu.Angstrom,
            equivalencies=uu.spectral_density(wav=lambda_observer_frame * uu.Angstrom)
        )

        # Create output structure
        if kwargs.get('output_format') == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(
                time=time_observer_frame,
                lambdas=lambda_observer_frame,
                spectra=spectra
            )
        else:
            # Get correct output format using redback utility
            return sed.get_correct_output_format_from_spectra(
                time=time,  # Original observer frame time for evaluation
                time_eval=time_observer_frame,
                spectra=spectra,
                lambda_array=lambda_observer_frame,
                time_spline_degree=1,
                **kwargs
            )

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2025ApJ...986L...4H/abstract, https://ui.adsabs.harvard.edu/abs/2025ApJ...988...30H/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def shocked_cocoon_csm_and_arnett_bolometric(time, E_eng, t_eng, theta_0, M_csm, R_csm, kappa, f_nickel, mej, vej, **kwargs):
    """
    :param time: time in source frame in days
    :param E_eng: jet energy (erg)
    :param t_eng: jet activity timescale (s)
    :param theta_0: jet opening angle (radians)
    :param M_csm: CSM mass (solar masses)
    :param R_csm: CSM outer radius (cm)
    :param kappa: opacity (cm^2/g)
    :param f_nickel: Fraction of ejecta made of 56Ni
    :param mej: ejecta mass (solar masses)
    :param vej: ejecta velocity (km/s) 
    :param kwargs: Extra parameters used by model e.g., kappa_gamma, temperature_floor, and any kwarg to
                change any other input physics/parameters from default.
    :return: bolometric luminosity'
    """
    coc_lbol = shocked_cocoon_csm_bolometric(time = time, E_eng = E_eng, t_eng = t_eng, 
                                 theta_0 = theta_0, M_csm = M_csm, R_csm = R_csm, kappa = kappa, **kwargs)
    sn_lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, vej=vej,
                                 interaction_process=ip.Diffusion, kappa=kappa, **kwargs)
    return coc_lbol + sn_lbol                          

@citation_wrapper('https://ui.adsabs.harvard.edu/abs/2025ApJ...986L...4H/abstract, https://ui.adsabs.harvard.edu/abs/2025ApJ...988...30H/abstract, https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract')
def shocked_cocoon_csm_and_arnett(time, redshift, E_eng, t_eng, theta_0, M_csm, R_csm, kappa, f_nickel, mej, vej, **kwargs):
    """
    :param time: time in observer frame in days
    :param redshift: redshift
    :param E_eng: jet energy (erg)
    :param t_eng: jet activity timescale (s)
    :param theta_0: jet opening angle (radians)
    :param M_csm: CSM mass (solar masses)
    :param R_csm: CSM outer radius (cm)
    :param kappa: opacity (cm^2/g)
    :param f_nickel: Fraction of ejecta made of 56Ni
    :param mej: ejecta mass (solar masses)
    :param vej: ejecta velocity (km/s) 
    :param kwargs: Extra parameters used by model e.g., kappa_gamma, temperature_floor, and any kwarg to
                change any other input physics/parameters from default.
    :param frequency: Required if output_format is 'flux_density'.
        frequency to calculate - Must be same length as time array or a single number).
    :param bands: Required if output_format is 'magnitude' or 'flux'.
    :param output_format: 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    :param lambda_array: Optional argument to set your desired wavelength array (in Angstroms) to evaluate the SED on.
    :param cosmology: Cosmology to use for luminosity distance calculation. Defaults to Planck18. Must be a astropy.cosmology object.
    :return: set by output format - 'flux_density', 'magnitude', 'spectra', 'flux', 'sncosmo_source'
    """
    cosmology = kwargs.get('cosmology', cosmo)
    dl = cosmology.luminosity_distance(redshift).cgs.value
    
    if kwargs['output_format'] == 'flux_density':
        coc_fmjy = shocked_cocoon_csm(time = time, redshift = redshift, E_eng = E_eng, t_eng = t_eng, 
                                 theta_0 = theta_0, M_csm = M_csm, R_csm = R_csm, kappa = kappa, **kwargs)  
        sn_fmjy = arnett(time=time, redshift = redshift, f_nickel=f_nickel, mej=mej, vej=vej,
                                 interaction_process=ip.Diffusion, kappa=kappa, **kwargs)
        return coc_fmjy + sn_fmjy  
    else: 
        time_obs = time
        lambda_observer_frame = kwargs.get('frequency_array', np.geomspace(100, 60000, 200))  
        output = _shocked_cocoon_csm(E_eng = E_eng, t_eng = t_eng, theta_0 = theta_0, 
                                        M_csm = M_csm, R_csm = R_csm, kappa = kappa, **kwargs)  
        t_array = output.time_array
        T = output.T_photosphere
        Rph = output.r_photosphere

        zarr = np.zeros(30)
        tadd = np.linspace(t_array[-1]+5,t_array[-1]+1000,30)
        Rlate = np.ones(30)*1e16
        t_obs = np.concatenate(([0], t_array, tadd))
        T = np.concatenate(([0], T, zarr))
        Rph = np.concatenate(([0], Rph, Rlate))    
        
        time_observer_frame = t_obs * (1. + redshift)
        frequency, time = calc_kcorrected_properties(frequency=lambda_to_nu(lambda_observer_frame),
                                                     redshift=redshift, time=time_observer_frame)
        fmjy = sed.blackbody_to_flux_density(temperature=T,
                                             r_photosphere=Rph, frequency=frequency[:, None], dl=dl)  
        lbol = arnett_bolometric(time=time, f_nickel=f_nickel, mej=mej, vej=vej,
                                 interaction_process=ip.Diffusion, kappa=kappa, **kwargs)
        photo = photosphere.TemperatureFloor(time=time, luminosity=lbol, vej=vej, **kwargs)
        sed_1 = sed.Blackbody(temperature=photo.photosphere_temperature,
                              r_photosphere=photo.r_photosphere, frequency=frequency[:, None], luminosity_distance=dl)
        fmjy += sed_1.flux_density
        fmjy = fmjy.T                                                                            
        spectra = flux_density_to_spectrum(fmjy, redshift, lambda_observer_frame)
        if kwargs['output_format'] == 'spectra':
            return namedtuple('output', ['time', 'lambdas', 'spectra'])(time=time_observer_frame,
                                                                        lambdas=lambda_observer_frame,
                                                                        spectra=spectra)
        else:
            return sed.get_correct_output_format_from_spectra(time=time_obs, time_eval=time_observer_frame,
                                                              spectra=spectra, lambda_array=lambda_observer_frame,
                                                              **kwargs)


# Explicit exports are exhaustive: retain local models as well as model re-exports.
__all__ = [
    name for name, function in globals().items()
    if not name.startswith('_') and isfunction(function) and function.__module__ == __name__
] + [
    'exponential_powerlaw', 'fallback_lbol', 'magnetar_only', 'basic_magnetar',
    'shocked_cocoon_csm_bolometric', 'shocked_cocoon_csm',
]
