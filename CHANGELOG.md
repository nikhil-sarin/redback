# All notable changes will be documented in this file

## [Unreleased]

### Added
- Optional `recombination_temperature` and `recombination_width` controls for
  `nickelmixing` and `nickelmixing_bolometric`. An explicit transition
  temperature separates the effective opacity prescription from the emergent
  blackbody temperature floor. Defaults retain the existing transition at
  `temperature_floor` with a width of 50000 K; recombination remains disabled
  by default. No transport, SED, prior or solver defaults change. The opacity
  remains a phenomenological photospheric prescription, not a shell-local
  ionization calculation. Check timestep convergence when narrowing the width.

## [1.22.0] 2026-12-04

This release changes scientific model predictions and asymmetric-error
likelihoods. Fits using two-row measurement errors or mergernova
`magnetar_heating="all_layers"` should be rerun. Other affected models are
listed below; convergence checks remain important for precision analyses.

Known limitations: zero shocked mass in the cocoon component and an aligned,
zero-power SLSN engine can still produce non-finite photometry. Both limits
are tracked by strict expected-failure tests, not accepted reference matches.

### Scientific model changes
- Fix Gaussian likelihood handling of asymmetric error bars. Previously,
  upper and lower errors were incorrectly treated as two independent
  measurements, producing overly tight constraints. The likelihood now uses
  the upper error when the model lies above the measurement and the lower
  error when it lies below, with appropriate normalization. Fits using
  two-row error arrays should be rerun; symmetric one-error-per-point fits
  are unchanged.
- Extend the two- and three-component kilonova integration grids to include
  every requested positive epoch, including before 0.01 source-frame seconds
  and after 7e6 seconds. Start integration before the earliest requested epoch;
  do not extrapolate flux densities or freeze late-time band magnitudes.
- Reject non-finite numerical likelihood results with negative infinity,
  rather than converting NaNs to zero or infinities to finite extrema.
  Model exceptions continue to propagate. Preserve the valid Poisson
  zero-count, zero-rate limit using `xlogy`.
- Interpolate the nickel-mixing photosphere at optical depth unity in log
  space. For coupled diffusion with recombination opacity, evaluate the
  photospheric opacity closure from linearly extrapolated shell energies,
  retaining one energy solve per step and second-order time convergence.
  An optional `opacity_solver="iterated"` provides a self-consistent reference.
  Remove the timestep-dependent transparent-shell light-crossing clamp.
  The explicit `shell_leakage` transport remains first order in time.
- Replace explicit Euler stepping in the TDE cooling envelope with adaptive
  Radau integration of positive mass and energy. Terminate on a downward
  circularization-radius crossing or when the envelope becomes optically thin;
  retain later downward crossings even when the initial radius is below the
  threshold. The viscosity prior is unchanged. Cooling-envelope rise wrappers
  return zero flux (infinite magnitude) after termination, not extrapolated
  negative flux.
- Add an optional initial-optical-depth constraint to cooling-envelope priors
  to restrict inference to the optically thick photosphere approximation.
  Direct calls outside this regime raise `ValueError`; likelihood exception
  handling is unchanged. Retry failed cooling-envelope integration once
  with tighter tolerances and a smaller
  initial step; persistent numerical failures and configuration errors still
  raise instead of silently rejecting samples. The alpha prior is unchanged.
- Use a fixed 4000-point source-frame grid, stable exponential midpoint energy
  steps, and an interpolated optical-depth photosphere in `metzger_kilonova_model`.
  Evaluate the final luminosity, radius, and temperature rather than leaving
  their last entries uninitialized. `dense_resolution` remains configurable.
- Set the general magnetar-driven supernova dynamics default relative tolerance to
  `3e-8`, selected against a 0.005-mag numerical-error budget rather than
  the more expensive `3e-9`. Keep the conditional stiff-solver retry and
  explicit solver/tolerance overrides for precision checks. Other callers of
  the shared dynamics helper retain `3e-9` pending model-specific validation.
- Integrate the shared simple-component and Rosswog-heating kilonova diffusion
  kernel exactly for piecewise-linear heating in squared diffusion time. This
  avoids under-resolving the late-time kernel and preserves the constant-heating
  limit on coarse grids. Start with zero luminosity at the first integration
  epoch rather than copying the next epoch backwards. Restore the two-component
  and cocoon models' source-frame range to `7e6` seconds (about 81 days).
- Integrate the shared magnetar-driven ejecta equations with adaptive ODE
  stepping and use a 1000-point source grid concentrated over the requested
  observing span by default. The resolution and solver tolerances remain
  configurable for precision checks.
- Require the magnetar rotational energy to exceed one per cent of the initial
  supernova explosion energy in constrained general-magnetar-driven supernova
  priors, and raise their initial-luminosity lower bound to `1e43` erg/s.
- Fix resolution-dependent numerics in the redback-implemented structured-jet
  afterglows (`tophat_redback`, `gaussian_redback`, `powerlaw_redback`, and their
  variants, including the refreshed models):
  - the lateral-spreading radius correction now uses the jet opening angle rather
    than the grid cell width, which made the post-jet-break flux scale roughly as
    1/res;
  - lateral spreading now scales every cell's solid angle homologously with the
    jet, rather than widening each cell by `ex/res`, which made the self-absorbed
    radio flux depend on resolution;
  - the azimuthal grid now closes at 2π (it dropped one cell for, e.g.,
    res = 25, 50, 100).

  The light curves now converge with `res` (to about 1e-4 between res 50 and 400,
  against factors of a few before). Post-break flux changes by up to about one
  order of magnitude, while early-time and peak fluxes change by about 10%.
  Pass `legacy_numerics=True` to reproduce the previous behaviour.

### Bug fixes
- Conserve deposited magnetar power in the Metzger mergernova's optional
  `magnetar_heating="all_layers"` mode by distributing it over shell mass
  intervals, instead of injecting the full power into each shell. The default
  `first_layer` prescription is unchanged; fits using `all_layers` should be
  rerun. Report thermalisation efficiency
  directly so a zero-power engine does not produce an undefined ratio.
- Preserve exactly cold, unheated ejecta in the adaptive dynamics solver.
- Return zero temperature and flux for fully faded Piro shock cooling when
  both luminosity and photospheric radius underflow to zero.
- Preserve legitimate supernova model re-exports for extinction lookups while
  continuing to exclude imported utilities, and correct the shock-breakout
  bolometric prior's shell-width label so it renders after prior parsing.
- Reject non-finite reference data and model predictions in both regression
  comparison paths and their reference generators. Strengthen asymmetric-error
  side-selection tests and retain the transparent-shell convergence test from
  the nickel-mixing escape-time correction.
  Replace six previously non-finite reference cases with documented finite
  inputs. Keep the unresolved zero-cocoon and aligned-SLSN zero-source limits
  visible as strict expected-failure tests rather than successful snapshots.
- Correct the Piro-Haynie-Yao shock-cooling photospheric radius to switch branches
  at the photospheric transition, using its correct timescale and inner-density
  exponent, including the continuous `delta=1` limit.
- Convert the Metzger magnetar-driven mergernova trapping mass and velocity to
  cgs units. Also evaluate its final dynamical output point.
- Require a positive jet opening angle in the accelerated afterglow helper and
  default direct calls to the corrected, non-legacy spreading prescription.
- Correct both photometric paths of `shockcooling_sapirwaxman_and_arnett`
  to use Sapir-Waxman shock cooling rather than the Morag model, and clarify
  that its input times are in the observer frame.
- Keep private helpers and imported utilities out of the built-in model registry,
  and allow modules to declare model exports with `__all__`.
- Correct FRED and CSM shock-breakout prior parameter identities and add default
  priors for standalone bolometric nickel-mixing, CSM, and general-magnetar models.
- Make the general-magnetar energy constraint braking-index dependent and use
  the engine's tabulated ejecta/CSM coefficients in CSM constraints.
- Remove the unimplemented `csm_truncation_shock` model and unused TDE fallback
  stub.
- Return valid dynamics result objects, use physical ejecta velocity in
  pair-cascade losses, and use the evolved ejecta radius for supernova
  photospheres.
- Restore configurable cosmology and constrained-prior support for the general
  magnetar-driven supernova models, and clarify their source-frame time and
  initial-energy conventions.
- Correct the general-magnetar SLSN luminosity-prior lower bound from the
  unphysical `1e-40` to `1e40` erg/s in both photometric and bolometric models.

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.21.0...v1.22.0

## [1.21.0] 2026-11-15
Version 1.21.0 release of redback

### New features
- Replace the default independent-shell leakage closure in `nickelmixing` and
  `nickelmixing_bolometric` with coupled finite-volume diffusion using
  variable-step BDF2. The previous approximation remains available with
  `transport="shell_leakage"`; coupled diffusion requires at least 100 mass
  shells and defaults to 400.
- Add `AstroColibriDataGetter` and `redback.get_data.get_astrocolibri_data(...)` to download multi-survey optical photometry (ATLAS, ZTF, LSST, ASAS-SN, AAVSO) for any transient known to Astro-COLIBRI, together with `OpticalTransient.from_astrocolibri_data(...)` to load it. Lightcurve requests require a personal Astro-COLIBRI user id (`uid` or `ASTROCOLIBRI_UID`) and count against the daily API quota; non-detections can optionally be kept as upper limits via `include_upper_limits=True`.
- Add `nicholl_bns_rk24`, a kilonova model based on `nicholl_bns`, but using direct component tidal deformabilities and the Rosswog & Korobkin (2024) heating rate, along with a corrected prompt-collapse threshold using the remnant radius in geometrical units. The existing `nicholl_bns` model retains the original MOSFiT/Nicholl et al. (2021) threshold implementation.

### Scientific model changes
- Rework the nickel-mixing supernova models around a mass- and kinetic-energy-
  conserving ejecta grid and a uniform nickel mass fraction inside the sampled
  enclosed-mass coordinate. Gamma-ray deposition is angle averaged, cobalt
  positron energy is deposited locally, and the default shell and timestep
  resolutions are converged to within two per cent of higher-resolution runs.
- Add the physical `f_nickel <= f_mixing` constraint to constrained
  nickel-mixing priors, and extend the `kappa_gamma` prior down to `1e-4`
  cm^2/g.
- Include the factor of two required by the normalized Arnett diffusion kernel
  shared by Redback's simple component and Rosswog-heating kilonova models. Their
  bolometric luminosities now approach the deposited heating rate in the
  transparent, constant-heating limit and agree with the normalization used by
  MOSFiT/Villar. The dedicated `mosfit_rprocess` and `mosfit_kilonova` models
  already used this normalization and are unchanged.

### Bug fixes
- Make the `general_magnetar_slsn` spin-down-time prior and rotational-energy
  constraint consistently use the model's source-frame-day convention.
- Order SED epoch observations, uncertainties, and fitted curves by effective
  frequency, and invert magnitude-mode plot axes.
- Sort converted OTTER photometry globally by time while preserving the
  alignment of every data column.
- Fix `redback.get_data.get_data(...)`: the catch-all router looked up its dispatch table with the transient name where the transient type is expected, raising a `KeyError` for every real call, and could not pass `transient_type` through to the generic getters (astrocolibri, fink, lasair). It now takes `(transient, transient_type, instrument)` and forwards all keyword arguments to the underlying data getter, raising a helpful `ValueError` for unknown combinations.
- Corrected the swapped prior ranges for `kappa_blue` and `kappa_red` in `nicholl_bns.prior`.
- Fixed the parameter name from `zeta` to `epsilon` in both `nicholl_bns.prior` and `nicholl_bns_rk24.prior`.
- Restore `StudentTLikelihood`, which was unintentionally removed in v1.13.0 while deduplicating likelihood classes. It now supports the `log_likelihood(parameters)` interface and returns `-inf` for non-positive `nu`.
- Support both current and legacy LALSimulation neutron-star-family APIs and
  evaluate tidal deformabilities directly from the selected family, returning
  zero above the maximum neutron-star mass.

### Compatibility and deprecations
- `diffusion_scale` is no longer accepted by the corrected nickel-mixing
  models. Use `transport="shell_leakage"` to request the previous independent-
  shell transport; its `diffusion_beta` geometry constant does not apply to
  coupled diffusion.
- `use_gray_opacity` is deprecated in favor of the inverse
  `use_recombination_opacity` option.

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.20.0...v1.21.0

## [1.20.0] 2026-09-10
Version 1.20.0 release of redback

### New features
- Add bounded MAP and maximum-likelihood point estimation through `redback.fit_model(..., fit_method="map")` and `fit_method="mle"`, returning standard `RedbackResult` objects
- Add support for Laplace approximate-posterior inference through Bilby's `bilby-laplace` sampler plugin
- Add `GaussianLikelihoodOnMagnitudeFlux` for fitting magnitude-mode models with Gaussian residuals in flux-density space
- Add the structured `estimate_sed()` API with blackbody, cutoff-blackbody, and direct-integration methods, covariance-aware uncertainties, extinction-aware forward modelling, diagnostics, and compatibility wrappers
- Make the base `Afterglow` class preserve generic transient names while retaining GRB normalization in `SGRB` and `LGRB`

### Bug fixes
- Fix time-zero masking for list-valued per-epoch model arguments
- Fix SNcosmo flux-density evaluation at scalar frequencies and the boundary equality condition
- Validate upper-limit values and significance levels before evaluating upper-limit likelihoods
- Preserve causal kilonova diffusion output up to the first invalid heating epoch
- Fix sampled peak-time handling in phase models
- Stabilize OTTER dataframe conversion
- Fix Fink directory routing and pandas 3 compatibility in Open Data system handling

### Packaging and stability
- Migrate package metadata to `pyproject.toml` with an import-free version source
- Require Python 3.11 or newer
- Split optional dependencies into `afterglow`, `data`, `docs`, `speed`, and `ml` extras
- Add clean wheel, source-distribution, and optional-extra installation checks
- Add deterministic conversion regression tests for Fink, Lasair, and Open Data
- Raise combined test coverage above 90% and enforce the threshold without integer rounding
- Move live Fink service checks to a dedicated scheduled workflow
- Deprecate `Likelihood.find_maximum_likelihood_parameters` in favor of `fit_model`

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.18.0...v1.20.0

## [1.18.0] 2026-07-27
Version 1.18.0 release of redback

### New features
- Add model metadata registry (`BUILTIN_MODEL_METADATA`) with `output_formats`, `supports_constraints`, `speed`, `max_time_days`, and other fields for 43 core models
- Add `cutoff_blackbody` method to `estimate_bb_params` and `estimate_bolometric_luminosity`
- Add FXT (Fast X-ray Transient) count-spectrum transient class supporting OGIP files, rate-density inputs, and simulator data
- Add constrained prior loading via `get_priors(model, constraint=True)` — automatically attaches bilby `Constraint` priors for models with built-in physical constraints (`csm_interaction`, `slsn`, `basic_magnetar_powered`, `general_magnetar_slsn`, `gaussianrise_tde`, `cooling_envelope`, `gaussianrise_cooling_envelope`, and more)
- Add `cooling_envelope_constraints` for TDE cooling-envelope physical bounds on `eta` and `beta`
- Add `max_time_days` field to `ModelMetadata`

### Bug fixes
- Fix `MagnitudePlotter._filters` returning `[None]` for bands-less transients, causing `KeyError` in `bands_to_frequency`
- Fix `list_of_band_indices` crashing when `bands is None`
- Fix duplicate redback log lines caused by `logger.propagate=True` with a root handler present
- Fix `magnetar_nickel` dense time grid and missing diffusion in spectra path
- Fix `fit_model` to use `get_priors()` instead of hardcoded `priors/` path; raise a clear error when no prior is found
- Fix prompt prior builders
- Fix prior bounds and model robustness for 6 previously failing models
- Fix `sn1998bw_template` bandwidth stretching factor and reference distance (43 Mpc reference distance)
- Fix FXT unused directory creation
- Fix blackbody numerical stability at high frequencies via `_inverse_expm1` helper
- Suppress spurious `lalsimulation` import warning

### Improvements
- Remove `_constraint_map`; constraints now always applied via `_apply_constraints`
- Stabilize transient model prior draws
- Rename vegas prior files to match model function names
- Add model prior health CI coverage and zero-mass kilonova regression tests
- Add `ExtraTutorial.ipynb` demo notebook. 
- Expand docs for model metadata, constrained priors, FXT transient, and X-ray spectral fitting

## [1.17.0] 2026-06-19
Version 1.17.0 release of redback

## Added and changed
* `CutoffBlackbody`: new `absorption_index` parameter (default 1.0) for variable UV suppression slope below the cutoff wavelength. Normalisation rewritten using `scipy.special.gammainc`/`gammaincc` — analytically exact for any `absorption_index` value. `absorption_index >= 4` raises `ValueError`. Passes `absorption_index` through in `slsn`, `type_1a`, and `general_magnetar_driven_supernova`.
* `sn1998bw_template` / `sn1998bw_template_with_extrapolation`: fix bandwidth stretching factor `*(1+z)` → `/(1+z)` for correct observer-frame flux density.
* New `smooth_evolving_blackbody` phenomenological model: temperature and radius each follow a gamma-distribution-shaped profile peaking exactly at `t_peak`.
* LightCurveLynx integration: new end-to-end example `examples/lightcurvelynx_inference_example.py` demonstrating OpSim simulation → `redback` fitting, including injection-recovery of host extinction and explosion time. Requires `lightcurvelynx >= 0.4.3`.
* `docs/simulation.txt`: new LightCurveLynx section covering unit conventions, `phase_bounds`, `obs_time_window_offset`, pre-explosion non-detections, `t0_kilonova_extinction`, and MW/host extinction.
* `docs/examples.txt`: LightCurveLynx inference example added to examples list.
* Regression test tolerance relaxed from `1e-10` to `1e-5` to avoid spurious failures from floating-point noise across numpy versions.
* Analysis tests: pass `show=False` to all plot calls to prevent figure windows during testing.

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.16.0...v1.17.0

## [1.16.0] 2026-05-11
Version 1.16.0 release of redback

## Added and changed
* Added multimessenger analysis framework: `MultiMessengerTransient`, `MultiMessengerLikelihood`, `create_joint_prior`, and `MultiMessengerResult` classes (#310)
* Overhauled non-detection interface to be more automatic and robust (#361, #362)
* Hardened multimessenger non-detection support with scalarized constraint/sample handling
* Added Fink API smoke tests (live and mocked empty-response)
* Improved multimessenger result coverage and example
* CSM interaction: adaptive grid for diffusion evaluation, significant speed-up
* CSM nickel: nickel now diffuses through CSM ejecta for dense CSM regime
* CSM photosphere consistency check added
* Filter table cleanup: removed duplicate Gaia/G and DES entries, grouped rows more coherently
* Extinction model lists now auto-generated
* Smarter corner plots
* Preserved time errors for upper-limit fallback
* Updated CSM nickel citations

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.15.3...v1.16.0

## [1.15.3] 2026-04-10
Version 1.15.3 release of redback

## Fixed
* Fixed package_data to include `non_default_priors` and `guillochon_tde_data` directories (#358)
* Used recursive glob pattern for `guillochon_tde_data` in package_data
* Added package_data regression tests for `non_default_priors` and `guillochon_tde_data`

## [1.15.2] 2026-03-31
Version 1.15.2 release of redback

## Added and changed
* Added astro-otter integration: new transient class constructor, example, and docs (#356)
* Added SN1998bw spectral template model with extinction function and updated priors (#355)
* Added optimal time array construction for kilonova models and new two-component model
* Added reference file regression test for future model stability
* Added caching for temperature time arrays
* Updated FINK API to support LSST and ZTF data
* Added utility function to automate generation of dense time arrays for physics models
* Added magnitude plotter logic to adjust to upper/lower limits (#354)

## What's Changed
* astro-otter integration by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/356
* 98bw template by @nellgrab in https://github.com/nikhil-sarin/redback/pull/355
* Magnitude plotter fix by @conoromand in https://github.com/nikhil-sarin/redback/pull/354

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.15.1...v1.15.2

## [1.15.1] 2026-03-12
Version 1.15.1 release of redback

## Fixed and changed
* Fixed cosmological K-correction: spectral flux densities now correctly use F_ν,obs = (1+z) × L_ν,rest / (4π d_L²) per Hogg 2002 (previously some redback behaviour assumed the wrong scaling)
* Changed basic_magnetar parameterisation to match MOSFiT: L = 2 E_rot/t_p / (1 + 2t/t_p)²
* Fixed sampler/model kwargs handling and spectra output in general magnetar-driven ejecta model
* Updated broken test to reflect new feature behaviour

## What's Changed
* K-corr bugfix + parameterisation change for basic magnetar by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/350
* Hotfix v1.15 (sampler/model kwargs and spectra output fix) by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/349

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.15.0...v1.15.1

## [1.15.0] 2026-03-05
Version 1.15.0 release of redback

## Added and changed
* Added X-ray/gamma-ray spectral fitting pipeline using OGIP standard data (PHA, ARF, RMF)
* Added plugin system for external model packages using entry points
* Added SpectralTemplateMatcher for spectral template matching
* Added combined afterglow + kilonova SED function
* Added powerlaw_plus_blackbody component access via `component` kwarg
* Fixed numpy 2.x compatibility (trapz → trapezoid bulk replace)
* Fixed slsn constraint wiring and prior sampling on Python 3.13+
* Fixed get_correct_output_format_from_spectra for single frequency input
* Fixed calc_ABmag_from_flux_density import location
* Multiprocessing documentation improvements

## What's Changed
* Add X-ray/gamma-ray spectral fitting pipeline by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/343
* Changes for PR326 (afterglow+KN SED) by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/338
* Add plugin system for external model packages by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/315
* Add SpectralTemplateMatcher by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/318
* Prior plugins, constraint fixes, numpy 2.x compat by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/347
* Multiprocessing documentation by @lauracotter in https://github.com/nikhil-sarin/redback/pull/346

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.14.0...v1.15.0

## [1.14.0] 2026-02-03
Version 1.14.0 release of redback

## Added and changed
* Added VegasAfterglow integration: 6 unified afterglow models with comprehensive priors and documentation
* Added spectral line profile models and velocity fitting tools (P-Cygni profiles, Voigt profiles)
* Replaced Swift data retrieval with swifttools API (removed Selenium dependency)
* Enhanced logging throughout the package for improved debugging and monitoring
* Added frequency parameter support to LightCurveLynx data reader
* Added toy partial TDE support for cooling envelope models
* Improved mixing models and TDE model stability
* Fixed spectral plotting options for data visualization
* Refactored afterglow_models into organized submodule structure
* Comprehensive test coverage improvements across all new features
* Multiple bug fixes for array handling in shock and TDE models

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.13.1...v1.14.0

## [1.13.1] 2026-01-27
Version 1.13.1 release of redback

## Changed
* Automatically link __version__ to setup.py for single source of truth

## What's Changed
* Automatically link __version__ to setup.py by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/336

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.13.0...v1.13.1

## [1.13.0] 2026-01-27
Version 1.13.0 release of redback

## Added and changed
* Added high-energy spectra models (gamma-ray) with photon counting observations
* Added full population synthesis workflow with custom rates and realistic distributions
* Added learned surrogate models (Type II supernova surrogates)
* Added comprehensive simulation classes (SimulateTransientWithCadence, SimulateGammaRayTransient)
* Added radio/X-ray support to simulation framework
* Added template-based models (SN 1998bw)
* Added LightCurveLynx data reader
* Added extensive plotter customization options
* Added nickel mixing models with temperature-dependent opacities
* Added flexible SED models with spectral features (blackbody + lines)
* Added mixture and student-t likelihoods for robust fitting
* Fixed learned model units and k-correction issues
* Fixed SVD convergence issue in nicholl_bns model
* Fixed missing factors in general synchrotron models
* Fixed thermal_synchrotron syntax
* Fixed afterglow SED model time array behavior
* Numba-ified afterglow models for performance improvements
* Automated PyPI releases via GitHub Actions
* Updated Python 3.13 compatibility
* Comprehensive test coverage improvements (85%+)
* CI/CD improvements: speed optimizations, parallel testing, disk space management

## What's Changed
* Add cocoon cooling proper by @conoromand in https://github.com/nikhil-sarin/redback/pull/334
* Add plotter customization options by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/316
* Fix learned model units by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/331
* Fix thermal_synchrotron syntax by @conoromand in https://github.com/nikhil-sarin/redback/pull/330
* Fix missing factors in general synchrotron by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/329
* Add learned surrogates by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/312
* Update plotting defaults by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/327
* Fix SVD convergence in nicholl_bns by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/321
* Fix afterglow SED model by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/322
* Speed up CI workflow by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/320
* Update flux mode by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/313
* Fix CI disk space issues by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/314
* Update docstrings by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/306
* Remove duplicate likelihood classes by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/308
* Add template based models by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/301
* Numba-ify afterglow models by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/287
* Add reference result tests by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/292
* Automate PyPI releases by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/298
* Add k-corrections by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/299
* Update workflow to Python 3.13 by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/300
* Add LightCurveLynx reader by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/293
* Add nickel mixing model by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/291
* Add flexible SED by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/290
* Fix parallelisation by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/289
* Add conditional JIT by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/288

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.12.1...v1.13.0

## [1.12.1] 2025-08-28
Version 1.12.1 release of redback

## Added and changed
* Added partial disruptions to cooling envelope TDE model
* Added few new parameterisations for TDE model
* Added some phenomenological models
* Changed heating rate kilonova model grid file to use npz format
* Changed dependency on numpy/scipy 
* Several new models
* Type II supernova surrogate model based on Sarin et al. 2025
* New non-detection likelihood + example 

## What's Changed
* added nickel + fallback model by @conoromand in https://github.com/nikhil-sarin/redback/pull/273
* Fixed variable name to prevent noise-term problems by @conoromand in https://github.com/nikhil-sarin/redback/pull/274
* Vectorized magnetar by @conoromand in https://github.com/nikhil-sarin/redback/pull/275
* Fix for effective widths by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/271
* Stellar interactions by @conoromand in https://github.com/nikhil-sarin/redback/pull/276
* Non detection likelihood + plotting options + extinction functionality overhaul by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/277
* Type ii surr by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/278
* Update afterglow_models.py by @GPLamb in https://github.com/nikhil-sarin/redback/pull/279
* Extra spectrum models by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/280
* Remove extra day_to_s division by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/281
* Update cooling envelope model + misc by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/283
* Fix basic install by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/285

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.12.0...v1.12.1

## [1.12] 2025-04-13
Version 1.12 release of redback

## Added and changed
* Bugfix for shock cooling and arnett
* Added bolometric version of shock cooling and arnett
* Added basic salt2 model direct interface
* Added some unit tests

## What's Changed
* shock cooling and arnett bolometric + bugfix  by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/268

## [1.1] 2025-04-13
Version 1.1 release of redback

## Added and changed
* Added new models for TDE, CSM and shock cooling
* New thermal synchrotron model 
* New interface for spectra analysis
* New interface/functionality for GP-based interpolation. 
* New interface for user-defined cosmology 
* New interface for estimating blackbody temperature and radius, and bolometric luminosity estimation. 
* StudentT and MixtureModel Likelihoods 
* Several new examples

## What's Changed
* Spectral analysis features by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/256
* added Chavalier/Fransson synchrotron by @conoromand in https://github.com/nikhil-sarin/redback/pull/255
* Added vectorized Fitted and TDEmass by @conoromand in https://github.com/nikhil-sarin/redback/pull/259
* MQ24 thermal synchrotron by @conoromand in https://github.com/nikhil-sarin/redback/pull/257
* GP implementation by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/253
* Update some filters andbugfix by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/262
* New shock cooling models and some changes by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/264
* utils and docs for UserCosmology functionality by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/265
* A big overhaul by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/266

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/v1.03...v1.1

## [1.0.3] 2025-02-019
Version 1.0.3 release of redback

## What's Changed
* fixed the lanthanide angle, vej units, and time conversion issues in 'nicholl_bns', 'mosfit_rprocess', and 'mosfit_kilonova' models by @Xiaofei13 in https://github.com/nikhil-sarin/redback/pull/223
* Fix setup.py to install dependencies by @robertdstein in https://github.com/nikhil-sarin/redback/pull/225
* Add astroquery as optional dependency by @robertdstein in https://github.com/nikhil-sarin/redback/pull/227
* Rtd hotfix and misc by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/229
* Implementation of TDE model in mosfit following Guillochon+13 etc by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/230
* Rename model by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/231
* hotfix by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/232
* Fbots and etc by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/233
* fix output format error by @wfw23 in https://github.com/nikhil-sarin/redback/pull/214
* BUGFIX: sncosmo models predicting nan magnitudes by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/235
* Csm cocoon and stuff by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/236
* Lateral spreading revision by @GPLamb in https://github.com/nikhil-sarin/redback/pull/243
* ReadTheDocs-312 by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/244
* Change docstring/default prior  by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/237
* Deleted an extra ckm unit; changed the default start time in the rest… by @Xiaofei13 in https://github.com/nikhil-sarin/redback/pull/238
* Get set for v1.03 by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/241
* Switch to the new Fink API URL by @JulienPeloton in https://github.com/nikhil-sarin/redback/pull/246
* Sbo and arnett model by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/248
* Synchrotron + PWN by @conoromand in https://github.com/nikhil-sarin/redback/pull/247
* Jetsimpy and TDE Synchrotron by @conoromand in https://github.com/nikhil-sarin/redback/pull/249
* Change sbo arnett range + misc  by @nikhil-sarin in https://github.com/nikhil-sarin/redback/pull/250
* Fitted by @conoromand in https://github.com/nikhil-sarin/redback/pull/251
* Tdemass by @conoromand in https://github.com/nikhil-sarin/redback/pull/252

## New Contributors
* @robertdstein made their first contribution in https://github.com/nikhil-sarin/redback/pull/225
* @JulienPeloton made their first contribution in https://github.com/nikhil-sarin/redback/pull/246

**Full Changelog**: https://github.com/nikhil-sarin/redback/compare/V1.02...v1.03

## [1.0.2] 2024-04-18
Version 1.0.2 release of redback

### Added
- Tophat_redback surrogate model
- New SNCosmo fitting and lightcurve generation example
- New ToO simulations example 
- New heating rate for kilonova following Rosswog and Korobkin 2022c
- New kilonova models using Rosswog and Korobkin 2022c heating rate prescription 
- Fractional error likelihood. 
- Phenomenological model for emission/absorption lines in spectrum.

### Changed
- Changed inbuilt constraints to be easier for end users to define in priors
- Logger now outputs info as standard
- Maximum likelihood estimation for all likelihoods
- Bugfix for SNCosmo source when evaluating magnitudes with spectrum that go to zero. 
- Update simulation interface for changing noise types.  
- Fix CSM prior and logic for forward and reverse shock masks. 
- LASAIR API

## [1.0.0] 2023-08-25
Version 1.0.1 release of redback

### Changed
- Plotting behaviour for band scaling with magnitudes.
- Added reference and citation to redback paper now on arXiv to documentation/tutorials/readme

## [1.0.0] 2023-08-24
Version 1.0.0 release of redback

### Added
- Simulation interface for generic transients or for Surveys such as ZTF and LSST
- New TDE model (cooling envelope)
- New magnetar driven model for SLSN/Ic-BL/Fbot
- ~15 new afterglow models 
- New kilonova afterglow models
- Joint kilonova + afterglow models
- Added ability to add filters to redback and SNcosmo
- Plotting spectrum tools
- Several new examples
- Several new plotting options e.g., band scaling
- Redback paper is submitted!

### Changed
- Plotting max likelihood and random sample colour to a 
different colour to the data now requires an additional keyword argument 

## [0.5.0] 2023-04-14
Version 0.5.0 release of redback

### Added
- A lot of unit tests
- All models with different output formats are tested for whether they can be evaluated, plotted for random draws from the prior

### Changed
- Interfaces for Fink and Lasair.
- Plotting options e.g., what bands to plot, labels 

## [0.4.0] 2023-02-07
Version 0.4.0 release of redback

### Added
- New models for type 1A 
- type 1c supernovae model 
- mosfit r-process model
- mosfit kilonova model
- Nicholl BNS model 
- Power law stratified kilonova 
- Redback surrogate models for Bulla BNS, NSBH and Kasen BNS simulations
- Interface with redback surrogates

### Changed
- Phase models explicitly output 0 for t < t0 
- Extinction models now work with new SNCosmo style interface
- Updated shock powered models 
- Updated default frequency array for spectra, and added option to change it as a keyword argument
- Cleaner interface to fit models in magnitude/flux space

## [0.3.1] 2022-12-22
Version 0.3.1 release of redback

### Changed
- Fitting compatibility with `SNCosmo` filter definitions.

## [0.3.0] 2022-12-05
Version 0.3.0 release of redback

### Added
- Fink broker data getter
- New model interface allows spectra, SNcosmosource, flux output for all optical models. Backward compatible with old flux density approximation output.
- Optical transients can now be fit in flux space with proper calculation of filters
- Overhaul of plotting flux for optical transients. 
- Plot spectra for optical transients in analysis 
- New models for TDE, kilonovae and shocked ejecta

### Changed
- Lasair data getter. This may be removed in a future release.

## [0.2.1] 2022-03-12
Version 0.2.1 release of redback

### Added
- Pypi installation
- Standardized logging 
- Several new models

## [0.2.0] 2022-03-11
Version 0.2.0 release of redback

### Added
- Basic functionality
- Several examples 
- Docs
