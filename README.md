# Robust IDEAL for multi-echo GRE MRI

[fit_IDEAL.m](fit_IDEAL.m) uses iterative least squares to separate water and fat in complex multi-echo GRE data and estimate the field map. In the same run, it can also estimate R2\* and the alternating phase from bipolar readouts. The echoes can be unevenly spaced, and you can specify a weight for each peak in the fat spectrum. The code runs on a CPU or GPU.

[In vivo results](#in-vivo-results) · [Run the digital phantom](#run-the-digital-phantom) · [Fit your own data](#fit-your-own-data) · [Troubleshooting](#troubleshooting)

## Signal model

IDEAL fits the complex signal across echoes at each voxel. For echo $n$ acquired at time $t_n$ in seconds, the signal model is

$$
S_n =
\left(W + F \sum_{k=1}^{K} a_k e^{i 2\pi \Delta f_k t_n}\right)
e^{(i 2\pi f - R_2^{*})t_n}
e^{i(-1)^{n-1}(m x + b)}
+ \varepsilon_n .
$$

- $W$ and $F$ are the complex water and fat amplitudes at zero echo time.
- The $K$ fat peaks have fixed weights $a_k$ and signed frequency offsets $\Delta f_k$ in Hz relative to water. Each offset equals `peaksPpm(k) * CF * 1e-6`.
- $f$ is the local off-resonance frequency in Hz. Water and fat share a common decay rate $R_2^{*}$ in s⁻¹.
- $m x + b$ gives the bipolar phase in radians. The readout coordinate $x$ is in voxels, with zero at the readout center. The model adds the ramp on odd echoes and subtracts it on even echoes. In the abdominal example, all slices share the slope $m$, and each slice has its own intercept $b$.
- $\varepsilon_n$ is the complex residual at echo $n$.

If you turn off R2\* fitting, the decay rate stays at the value you supply. Turning off bipolar correction sets the phase ramp to zero.

## In vivo results

All four figures show the same abdominal slice from a six-echo bipolar acquisition. The first echo was at 1.75 ms, and successive echoes were 2.30 ms apart. While this specific dataset cannot be shared, you can run the reconstruction with known ground truth using the [digital phantom](#run-the-digital-phantom).

### 1. Water, fat, field and R2\*

![First-echo abdominal magnitude and separated water and fat images above the field, R2-star and fitted bipolar phase maps.](docs/figures/01_reconstruction_overview.png)

The top row compares the measured magnitude at the first echo with the fitted water and fat magnitudes extrapolated to TE = 0. Below them are the field map, R2\* map, and fitted phase ramp along the readout direction.

### 2. Effect of bipolar correction

![Uncorrected and corrected water, fat, field and R2-star maps with signed differences below. The fat map changes most near the lateral edges.](docs/figures/02_bipolar_comparison.png)

Both fits used the same initialization. The only difference was that bipolar correction was off in the first row and on in the second. Each column uses the same scale for both rows.

In the uncorrected reconstruction of this slice, the fat signal rises toward both sides of the abdomen. The rise is less pronounced after correction. The bottom row shows the change (corrected minus uncorrected) on a separate scale centered at zero.

### 3. Phase across all six echoes

![Six echo columns showing measured phase, the fitted alternating phase ramp and corrected phase on a shared grayscale scale.](docs/figures/03_bipolar_phase.png)

The fitted phase ramp in the middle row flips sign from one echo to the next. Removing that ramp from the measured complex signal gives the corrected phase in the bottom row. All panels show phase wrapped to [−π, π] radians.

For echo `n`, the correction is equivalent to

```matlab
phi = (-1)^(n-1) * bipolar.phase_map;
iField_corrected(:,:,:,n) = iField(:,:,:,n) .* exp(-1i * phi);
```

Fat shifts in opposite directions when the readout reverses. Correcting the alternating phase leaves this spatial displacement unchanged.

### 4. Phase in a water-rich voxel

![A yellow ring marks the selected voxel. Measured phase alternates above and below the fitted line while corrected phase follows it closely.](docs/figures/04_voxel_phase.png)

The voxel marked in yellow is expected to have a low fat fraction. The red and blue curves trace its unwrapped phase before and after correction. The dashed line is a linear fit to the corrected phase. After that line is subtracted from both curves, the measured phase residual alternates between about +0.7 and −0.7 rad. The corrected residual stays near zero.

## Run the digital phantom

From the repository root, run these scripts in order in the same MATLAB workspace. They generate everything you need locally, including the initial field and R2\* maps. No experimental data are required.

```matlab
run('examples/generate_phantom.m')
run('examples/run_phantom_recon.m')
run('examples/generate_phantom_figures.m')
```

The reconstruction script stores the root-mean-square errors relative to ground truth in `idealRecon.rmse` and `idealRecon.phaseRMSE`. The plotting script saves the phantom figures in [docs/phantom_figures](docs/phantom_figures). The in vivo images are in [docs/figures](docs/figures).

## Fit your own data

Add the folder containing `fit_IDEAL.m` to your MATLAB path. The file includes all its helper functions. To run the example on a CPU, set `idealOpts.use_gpu = false`. For GPU fitting, you need Parallel Computing Toolbox and a supported GPU.

| Input | Meaning |
| --- | --- |
| `iField` | Complex signal with echoes last, typically `[Nx Ny Nz Necho]` |
| `TE` | At least three strictly increasing, nonnegative echo times in seconds |
| `freq0` | Initial frequency in Hz, as a scalar, spatial map or `[]` for zero |
| `R2s0` | Initial nonnegative R2\* in s⁻¹, as a scalar, spatial map or `[]` for zero |
| `CF` | Scanner center frequency in Hz |
| `Mask` | Spatial tissue mask with one value per voxel, excluding the echo dimension |

### Four-peak bipolar example

This example uses four-dimensional data with the readout along dimension 1. All slices share one phase slope, but each has its own phase offset. Set the fat spectrum and readout dimension to match your acquisition.

```matlab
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

idealOpts.use_gpu = true;              % set false for CPU fitting
idealOpts.gpu_chunk_bytes = [];        % automatic chunk size
idealOpts.show_progress = false;
idealOpts.progress_interval = 10;      % seconds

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

[water,fat,freq,iter,model,R2s_fit,bipolar,ill_conditioned,iField_corrected] = ...
    fit_IDEAL(iField,TE(:),freq0,R2s0,idealOpts);
```

Specify fat peak offsets relative to water, keeping their signs. The code converts them to Hz using `peaksPpm * CF * 1e-6`. For a multipeak spectrum, supply one amplitude per peak. The code uses these values as given, so normalize them to sum to one if you want `fat` to represent the total fat signal at TE = 0.

For monopolar data, set `idealOpts.fit_bipolar = false` and omit the `bipolar_*` options.

### Outputs

| Output | Meaning |
| --- | --- |
| `water`, `fat` | Complex amplitudes at TE = 0 |
| `freq` | Fitted field frequency in Hz |
| `iter` | IDEAL iteration count, reported as the maximum across chunks or slices |
| `model` | Predicted complex signal including the fitted bipolar phase when enabled |
| `R2s_fit` | R2\* in s⁻¹, equal to the supplied seed when R2\* fitting is disabled |
| `bipolar` | Phase map, coefficients and diagnostics, or `[]` when disabled |
| `ill_conditioned` | Flags voxels where the final regularized water/fat system has a nonpositive determinant. This flag cannot tell you whether water and fat swapped or the fit converged. |
| `iField_corrected` | Measured complex echoes with alternating phase removed, equal to the input when correction is disabled |

## Option summary

| Option | Default | Effect |
| --- | --- | --- |
| `max_iter` | `30` | Maximum IDEAL iterations |
| `fat_amplitudes` | `1` for a single peak | Multiple peaks require one explicit amplitude per peak |
| `fit_r2star` | `false` | Fit nonnegative R2* initialized by `R2s0` |
| `robust_fit` | `false` | Check field steps against signal error and stabilize the water/fat fit when fitting R2* |
| `initial_echoes` | `[]` | Estimate a starting field map from the first few echoes before fitting all echoes. Requires `robust_fit=true` and `3 <= initial_echoes < Necho` |
| `max_r2star` | `[]` | Upper limit in s⁻¹. Leave empty for no limit |
| `amplitude_ridge` | `1e-4` | Relative water/fat ridge during robust R2* fitting |
| `max_amplitude_ratio` | `5` | Trigger for a minimum-amplitude refit |
| `amplitude_error_budget` | `0.05` | Maximum extra normalized signal error for that refit |
| `use_gpu` | `false` | Fit voxel chunks on a GPU and return CPU arrays |
| `gpu_chunk_bytes` | automatic | Input bytes per GPU chunk |
| `show_progress` | `true` | Report stages and iterations |
| `progress_interval` | `2` | Minimum seconds between routine progress messages |
| `fit_bipolar` | `false` | Fit a shared alternating readout phase |
| `bipolar_mask` | Derived from the signal if empty | Only selected voxels contribute to the phase estimate. The fit still estimates water and fat throughout the volume. |
| `bipolar_calibrate` | `false` | Build a water-rich phase ROI from the input echoes |
| `bipolar_per_slice` | `false` | Permit a phase intercept per third-dimension slice |
| `bipolar_shared_slope` | `true` | Share one readout slope across slices when `bipolar_per_slice=true` |

### Bipolar readout direction

Set `bipolar_readout_dim` to the axis along which the phase ramp varies. For per-slice fits, choose `1` (the default) or `2`. A single fit across the volume also allows `3`. The model fits a linear ramp along only one readout axis.


## Troubleshooting

If the bipolar fit fails or the phase ramp looks implausible, first check the echo times, readout dimension and tissue coverage.

1. Supply a logical mask or a finite real numeric array matching the spatial dimensions of `iField`. Include reliable tissue across the readout direction and exclude background, signal voids and severe artifacts.
2. If `bipolar_calibrate = true`, the code searches within the mask for water-rich voxels. Check `bipolar.calibration.mask` to see which voxels it selected. If you turn calibration off, mask the water-rich tissue yourself.
3. Inspect `bipolar.phase_map`, `bipolar.mask_voxels` and, for per-slice fitting, `bipolar.borrowed_slices`. Slices with too little reliable signal may borrow estimates from neighboring slices or use a volume-wide fit.
4. If you have an independent phase estimate, set `bipolar_phase0 = [slope, intercept]`. Give the slope in radians per voxel and the phase at the readout center in radians.

Run `help fit_IDEAL` for the full option reference and calibration details.

## License

[BSD 3-Clause](LICENSE)
