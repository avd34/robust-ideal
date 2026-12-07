# Robust IDEAL for complex GRE

`fit_IDEAL.m` estimates complex water and fat maps and a field-frequency map from multi-echo GRE data. It supports a single fat peak or a weighted multipeak spectrum, uneven echo times, optional R2* estimation, signal-error-checked fitting, GPU voxel chunks, and alternating bipolar readout phase correction.

The fitter is a single MATLAB file with local helper functions. A GPU is optional; GPU fitting requires Parallel Computing Toolbox and a supported device.

## Inputs and outputs

The recommended call keeps the fat spectrum and iteration count in `idealOpts`:

```matlab
[water,fat,freq,iter,model,R2s_fit,bipolar] = ...
    fit_IDEAL(iField,TE(:),freq0,R2s0,idealOpts);
```

`iField` is complex with echoes in its last dimension, typically `[Nx Ny Nz Necho]`. `TE` is a vector of echo times in **seconds**. `freq0` is an initial field map in **Hz**, and `R2s0` is an initial R2* map in **1/s**; either seed may be a scalar or a spatial map. Set `idealOpts.CF` to the Larmor frequency in **Hz** and `idealOpts.peaksPpm` to signed fat frequencies relative to water in **ppm**. Internally, each offset is converted to `peaksPpm*CF*1e-6` Hz.

`water`, `fat`, and `model` are complex. `freq` is in Hz. `R2s_fit` is in 1/s and equals the supplied seed when `fit_r2star=false`. `bipolar` is empty when `fit_bipolar=false`. The fitted alternating phase is `exp(1i*(-1)^(echo-1)*bipolar.phase_map)`; the first echo has positive sign.

## Complete options example

This example is configured for raw bipolar data and a four-peak fat spectrum. Replace the spectrum, seeds, and readout dimension for your acquisition. `Mask` is a spatial tissue mask and may contain both water and fat; automatic calibration selects water-rich voxels from the incoming signal.

```matlab
addpath('path/to/robust-ideal','-begin');
which fit_IDEAL

idealOpts = struct();
idealOpts.CF = CF;
idealOpts.peaksPpm = [-3.5 -2.515625 -1.640625 0.390625];
idealOpts.fat_amplitudes = [0.70 0.12 0.14 0.04];
idealOpts.max_iter = 10;

idealOpts.fit_r2star = true;
idealOpts.robust_fit = true;
idealOpts.initial_echoes = [];
if numel(TE) >= 4
    idealOpts.initial_echoes = min(6,numel(TE)-1);
end
idealOpts.max_r2star = [];             % no R2* ceiling
idealOpts.amplitude_ridge = 1e-4;
idealOpts.max_amplitude_ratio = 5;
idealOpts.amplitude_error_budget = 0.05;

idealOpts.use_gpu = false;             % set true when a GPU is available
idealOpts.gpu_chunk_bytes = [];        % automatic chunk size
idealOpts.show_progress = true;
idealOpts.progress_interval = 2;      % seconds

idealOpts.fit_bipolar = true;          % set false for monopolar echoes
idealOpts.bipolar_readout_dim = 1;
idealOpts.bipolar_mask = logical(Mask);
idealOpts.bipolar_phase0 = [];         % automatic initialization
idealOpts.bipolar_echo_index = 2;
idealOpts.bipolar_max_slope = 0.1;     % radians per readout voxel
idealOpts.bipolar_outer_iterations = 1;
idealOpts.bipolar_init_voxels = 512;
idealOpts.bipolar_per_slice = true;
idealOpts.bipolar_shared_slope = true; % one slope across the 3D volume
idealOpts.bipolar_calibrate = true;    % build a water-rich mask from iField
idealOpts.bipolar_calibration_echoes = min(5,numel(TE));
idealOpts.bipolar_calibration_iterations = 30;
idealOpts.bipolar_calibration_preliminary_threshold = 0.85;
idealOpts.bipolar_calibration_water_threshold = 0.90;

[water,fat,freq,iter,model,R2s_fit,bipolar] = ...
    fit_IDEAL(iField,TE(:),freq0,R2s0,idealOpts);
```

For monopolar data, set `fit_bipolar=false`; the other `bipolar_*` fields may then be omitted. For 3D data with slice-specific offsets, `bipolar_per_slice=true` requires a four-dimensional `[Nx Ny Nz Necho]` array and `bipolar_readout_dim` of 1 or 2. The default shared-slope model keeps one physical readout gradient across the volume while allowing an intercept per slice. Inspect `bipolar.phase_map`, `bipolar.intercept_rad`, and `bipolar.calibration.mask` when calibrating.

## Option summary

| Option | Default | Effect |
| --- | --- | --- |
| `max_iter` | `30` | Maximum IDEAL iterations |
| `fat_amplitudes` | equal weights summing to 1 | Complex relative amplitude of each peak; supply one per `peaksPpm` entry |
| `fit_r2star` | `false` | Fit nonnegative R2* initialized by `R2s0` |
| `robust_fit` | `false` | Check field steps against signal error and stabilize the water/fat fit when fitting R2* |
| `initial_echoes` | `[]` | Use an early-echo field seed before full-echo robust fitting; requires `robust_fit=true` and `3 <= initial_echoes < Necho` |
| `max_r2star` | `[]` | Optional upper limit in 1/s; empty means no limit |
| `amplitude_ridge` | `1e-4` | Relative water/fat ridge during robust R2* fitting |
| `max_amplitude_ratio` | `5` | Trigger for a minimum-amplitude refit |
| `amplitude_error_budget` | `0.05` | Maximum extra normalized signal error for that refit |
| `use_gpu` | `false` | Fit voxel chunks on a GPU and return CPU arrays |
| `gpu_chunk_bytes` | automatic | Input bytes per GPU chunk |
| `show_progress` | `true` | Report stages and iterations |
| `progress_interval` | `2` | Minimum seconds between routine progress messages |
| `fit_bipolar` | `false` | Fit a shared alternating readout phase |
| `bipolar_mask` | signal-derived when empty | ROI used to estimate the phase, not to limit water/fat outputs |
| `bipolar_calibrate` | `false` | Build a water-rich phase ROI from the input echoes |
| `bipolar_per_slice` | `false` | Permit a phase intercept per third-dimension slice |
| `bipolar_shared_slope` | `true` | Share one readout slope across slices when `bipolar_per_slice=true` |

The remaining bipolar controls and their defaults are described by `help fit_IDEAL`. Without automatic calibration and without `bipolar_mask`, phase initialization uses voxels above 5% of the maximum echo magnitude. Automatic calibration uses a slice-relative signal floor. Fat-rich voxels can bias an uncalibrated phase estimate, so inspect the fitted phase and calibration mask.

## Other call forms

| Call | Fat offsets |
| --- | --- |
| `fit_IDEAL(S,TE,CF,F0,R2S0,OPTS)` | `OPTS.peaksPpm` |
| `fit_IDEAL(S,TE,FATPPM,CF,F0,R2S0,MAX_ITER,OPTS)` | ppm; `OPTS` may be omitted |
| `fit_IDEAL(S,TE,FATHZ,F0,R2S0,MAX_ITER,OPTS)` | Hz, for older callers |

The supplied fat amplitudes are used as given. Normalize them to sum to 1 if the fitted fat map should represent total fat signal at `TE=0`.

## Provenance

This standalone file is copied from `L:\Playground\SPURS_ROMEO_Optimization\spurs_gc_experimental\fit_IDEAL.m` (also packaged in `D:\_codes\spurs_mst_robust_ideal`). This repository contains only the robust IDEAL fitter and its documentation; SPURS, phase unwrapping, and data files are separate.
