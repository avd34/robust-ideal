function [water, fat, freq, iter, model, R2s_fit, bipolar, ill_conditioned, iField_corrected]= fit_IDEAL(s0,t,f0,R2s,opts)
%FIT_IDEAL Separate water and fat in complex multi-echo GRE MRI data.
%
%   [W,F,FREQ,ITER,MODEL,R2S_FIT,BIPOLAR,ILL_CONDITIONED,IFIELD_CORRECTED] = ...
%       FIT_IDEAL(S,TE,F0,R2S0,OPTS)
%
%   Estimates complex water and fat amplitudes and the field map using
%   iterative least-squares fitting (IDEAL). Optional features include
%   R2* fitting (R2*-IDEAL), robust signal-error-checked optimization,
%   GPU acceleration and correction of the bipolar readout phase.
%
%   INPUTS
%     S        Complex multi-echo signal, with echoes along the last
%              dimension. At least three echoes are required.
%     TE       Echo times in seconds, one value per echo.
%              Use nonnegative, strictly increasing echo times.
%     F0       Initial field map in Hz. Scalar, spatial map or [] for zero.
%     R2S0     Initial nonnegative R2* map in 1/s. Scalar, spatial map
%              or [] for zero. Held fixed when fit_r2star=false.
%     OPTS     Scalar structure containing the options described below.
%              OPTS.CF and OPTS.peaksPpm are required to define the
%              chemical spectrum of fat.
%
%   OUTPUTS
%     W, F     Complex water and fat amplitudes extrapolated to TE = 0.
%     FREQ     Estimated field map in Hz.
%     ITER     Number of IDEAL iterations. GPU and slice-wise fitting
%              report the maximum over the corresponding component fits.
%              Excludes the total number of calibration and search trials.
%     MODEL    Complex fitted signal, with the same dimensions as S.
%              Includes the fitted bipolar phase when enabled.
%     R2S_FIT  Estimated R2* map in 1/s, or the supplied R2S0 when fixed.
%     BIPOLAR  Structure containing the fitted phase map in radians,
%              phase coefficients and fitting diagnostics. Empty when
%              fit_bipolar=false.
%     ILL_CONDITIONED
%              Logical spatial map identifying voxels where the final
%              regularized water/fat normal matrix has a nonpositive
%              determinant. This flag does not indicate convergence,
%              water/fat swaps or general fitting accuracy.
%     IFIELD_CORRECTED
%              Measured complex signal with the fitted alternating
%              bipolar phase removed from each echo. Preserves the
%              dimensions and magnitude of S. Equals S when bipolar
%              correction is disabled. Computed only when requested
%              to save memory.
%
%   FAT SPECTRUM (OPTS)
%     CF                   Scanner center frequency in Hz (required).
%     peaksPpm             Signed fat peak offsets relative to water
%                          in ppm (required). Use -3.5 for a conventional
%                          single-peak fat model.
%     fat_amplitudes       Real or complex amplitude for each fat peak.
%                          Required for multiple peaks. A single peak
%                          defaults to unit amplitude. At least one
%                          amplitude must be nonzero.
%
%     Frequency offsets are converted to Hz as peaksPpm*CF*1e-6.
%     The fat basis is sum_k A(k)*exp(1i*2*pi*FATHZ(k)*TE).
%     Supplied amplitudes are used without normalization. Normalize
%     them to sum to 1 if F should represent total fat at TE = 0.
%
%   FIT OPTIONS (OPTS)
%     max_iter             Maximum IDEAL iterations (default 30).
%     fit_r2star           Fit nonnegative R2* (default false).
%                          When enabled, frequency and R2* updates are
%                          checked against signal error even when
%                          robust_fit=false.
%     robust_fit           Enable signal-error-checked frequency updates
%                          and additional amplitude stabilization during
%                          R2* fitting (default false).
%     initial_echoes       Number of early echoes used to estimate an
%                          alternative initial field map (default []).
%                          Requires robust_fit=true and a value from
%                          3 through Necho-1. The supplied and estimated
%                          initial field maps are evaluated using all
%                          echoes. The estimate producing the lower
%                          signal SSE is selected independently at each
%                          voxel to initialize the full fit.
%     max_r2star           Optional upper limit on fitted R2* in 1/s
%                          (default [], no upper limit).
%     amplitude_ridge      Relative ridge regularization for robust
%                          R2* fitting (default 1e-4).
%     max_amplitude_ratio  Amplitude stabilization threshold for
%                          (abs(W)+abs(F))/max(abs(S)) across echoes
%                          at each voxel (default 5). Set to Inf to
%                          disable the additional amplitude refit.
%     amplitude_error_budget
%                          Maximum permitted increase in signal SSE
%                          normalized by measured signal energy during
%                          amplitude stabilization (default 0.05).
%
%   GPU OPTIONS (OPTS)
%     use_gpu              Perform voxel fitting in GPU chunks
%                          (default false). Requires Parallel Computing
%                          Toolbox and a supported GPU.
%     gpu_chunk_bytes      Maximum input bytes per GPU chunk. Defaults
%                          to the smaller of 16e6 bytes and 1/64 of
%                          available GPU memory. Chunk size is reduced
%                          automatically after a GPU memory allocation
%                          failure.
%
%   PROGRESS OPTIONS (OPTS)
%     show_progress        Print fitting progress in the MATLAB Command
%                          Window (default true).
%     progress_interval    Minimum time in seconds between routine
%                          iteration or GPU-chunk updates (default 2).
%                          Stage changes are always printed when
%                          show_progress=true.
%
%   BIPOLAR READOUT OPTIONS (OPTS)
%     fit_bipolar          Estimate alternating odd/even readout phase
%                          (default false).
%     bipolar_readout_dim  Readout dimension of S (default 1).
%     bipolar_mask         Spatial mask used for phase estimation.
%                          Supply a logical or real finite numeric array
%                          with one value per spatial voxel, excluding
%                          the echo dimension. Nonzero values select
%                          voxels. Empty enables automatic selection.
%                          With bipolar_calibrate=true, the mask limits
%                          the region used for automatic calibration.
%                          With bipolar_calibrate=false, the supplied
%                          mask is used directly for phase estimation.
%                          Water and fat are fitted at all voxels.
%     bipolar_phase0       Initial [slope,intercept] in rad/voxel and
%                          radians, respectively. Empty enables
%                          automatic phase initialization.
%     bipolar_echo_index   Center echo for the initial three-echo phase
%                          estimate (default 2).
%     bipolar_max_slope    Phase slope limit in rad/voxel (default 0.1).
%     bipolar_outer_iterations
%                          Maximum number of signal-error-checked phase
%                          update iterations (default 1).
%     bipolar_init_voxels  Profile-search sample size (default 512).
%     bipolar_per_slice    Estimate slice-specific phase intercepts
%                          (default false). Requires [Nx Ny Nz Necho]
%                          data and readout dimension 1 or 2.
%     bipolar_shared_slope
%                          Share one readout slope across slices when
%                          bipolar_per_slice=true (default true).
%                          Set false for independent slice slopes.
%
%     For echo n, the bipolar signal contribution is
%
%         exp(1i*(-1)^(n-1)*(slope*x + intercept))
%
%     where x is the readout index centered in the image.
%     The first echo has positive phase polarity.
%
%     Without calibration or a supplied mask, automatic phase estimation
%     uses voxels whose maximum echo magnitude exceeds 5% of the smaller
%     of the peak magnitude and 15 times the 90th percentile of finite,
%     positive voxel magnitudes.
%
%     The bipolar model corrects alternating phase errors only.
%     Opposite chemical-shift displacements of fat along the readout
%     direction in odd and even echoes are not modeled.
%
%   AUTOMATIC BIPOLAR CALIBRATION (OPTS)
%     bipolar_calibrate    Estimate a water-rich phase ROI from S
%                          (default false). Calibration uses two
%                          early-echo IDEAL passes with R2* fixed at R2S0.
%     bipolar_calibration_echoes
%                          Number of early echoes used for calibration
%                          (default min(5,Necho)).
%     bipolar_calibration_iterations
%                          Maximum iterations per calibration fit
%                          (default 30).
%     bipolar_calibration_preliminary_threshold
%                          Preliminary water fraction cutoff (default 0.85).
%     bipolar_calibration_water_threshold
%                          Final water fraction cutoff (default 0.90).
%
%     Calibration water fraction is abs(W)/(abs(W)+abs(F)).
%     The selected mask is returned in BIPOLAR.calibration.mask.
%
%     With automatic calibrated shared-slope fitting, 33 intercepts
%     are sampled over [-pi/2,pi/2]. Zero and up to four distinct
%     nonzero candidates are retained. Valid candidates undergo full
%     fitting, and the solution with the lowest signal SSE over a
%     common evaluation mask is selected.
%
%     When reliable calibration slices are available, the final shared
%     slope is held fixed while alternative slice intercepts are tested.
%     An alternative intercept is accepted only when it reduces the
%     full-slice signal SSE by more than 1%.
%
%     BIPOLAR.phase_map contains the final spatial phase in radians.
%     For per-slice fitting with a shared slope,
%     BIPOLAR.shared_slope_rad_per_voxel is scalar and
%     BIPOLAR.intercept_rad contains one value per slice.
%
%   BIPOLAR FITTING TROUBLESHOOTING
%     If bipolar calibration fails or produces an implausible phase
%     estimate, check the phase-estimation mask, signal quality and
%     spatial coverage along the readout direction.
%
%     Automatic calibration may fail when too few water-rich voxels
%     are identified, particularly in low-SNR or predominantly fatty
%     regions. Insufficient readout coverage can also make the phase
%     slope unreliable.
%
%     To bypass automatic water classification, supply a manually
%     selected mask and disable automatic calibration.
%
%         idealOpts.fit_bipolar       = true;
%         idealOpts.bipolar_calibrate = false;
%         idealOpts.bipolar_mask      = logical(Mask);
%
%     MASK SELECTION GUIDELINES
%       - Match the spatial dimensions of S, excluding the echo
%         dimension. For [Nx Ny Nz Necho] data, use [Nx Ny Nz].
%       - Select high-SNR voxels with reliable signal across echoes.
%         Prefer water-dominant tissue where available.
%       - Exclude background, signal voids, severe artifacts and
%         regions with unreliable phase.
%       - Include neighboring voxels along the readout direction.
%       - Distribute selected voxels over a broad readout range,
%         preferably on both sides of the image center. Avoid narrow
%         masks confined to a small range of readout positions.
%
%     PER-SLICE RELIABILITY REQUIREMENTS
%       For a slice of size Nx-by-Ny with Nro readout positions,
%       the minimum geometric requirements are
%
%         max(16,ceil(0.02*Nx*Ny)) selected voxels,
%         max(8,ceil(0.20*Nro)) distinct readout positions, and
%         ceil(0.25*Nro) voxels of readout span.
%
%       Readout span is the distance between the first and last
%       selected readout positions, inclusive. Adequate signal
%       quality is also required.
%
%       For example, a 256-by-256 slice requires at least 1311
%       selected voxels occupying at least 52 distinct readout
%       positions and spanning at least 64 readout voxels.
%
%       Slices with insufficient reliable voxels may borrow phase
%       estimates from neighboring slices or use a volume-wide fit.
%
%     DIAGNOSTICS
%       Inspect BIPOLAR.phase_map and BIPOLAR.mask_voxels.
%       For per-slice fitting, inspect BIPOLAR.borrowed_slices.
%       With automatic calibration, also inspect
%       BIPOLAR.calibration.mask and
%       BIPOLAR.calibration.refined_borrowed_slices.
%
%       If a reliable initial phase estimate is available, supply
%       idealOpts.bipolar_phase0 = [slope,intercept], with slope in
%       rad/voxel and intercept in radians at the readout center.
%
%       Persistent fitting errors may also indicate incorrect echo
%       times, fat spectrum, initial field map or readout dimension,
%       or phase errors beyond the linear bipolar model.
%
%   MINIMAL EXAMPLE
%     Single-peak water-fat separation with a zero initial field map
%     and R2* fixed at zero. Replace CF with the scanner center
%     frequency for the acquisition.
%
%         idealOpts = struct();
%         idealOpts.CF       = 127.7e6;
%         idealOpts.peaksPpm = -3.5;
%
%         [water,fat,freq] = fit_IDEAL(iField,TE(:),[],[],idealOpts);
%
%   ADVANCED EXAMPLE
%     Multipeak water-fat separation with joint R2* fitting, robust
%     optimization, GPU acceleration and automatic bipolar phase
%     calibration using a shared readout slope and slice-specific
%     intercepts.
%
%     Expected workspace variables
%
%       iField    Complex multi-echo data [Nx Ny Nz Necho].
%       TE        Echo times in seconds.
%       CF        Scanner center frequency in Hz, e.g., 127.7e6.
%       freq0     Initial field map in Hz, or [] for zero.
%       R2s0      Initial R2* map in 1/s, or [] for zero.
%       Mask      Spatial mask [Nx Ny Nz] for bipolar calibration.
%
%     Optional parameters are shown explicitly for convenience.
%     Omit any optional field to use its default value.
%
%         idealOpts = struct();
%
%         % Fat spectrum
%         idealOpts.CF             = CF;
%         idealOpts.peaksPpm       = [-3.5 -2.515625 -1.640625 0.390625];
%         idealOpts.fat_amplitudes = [0.70 0.12 0.14 0.04];
%
%         % Water-fat separation and R2* fitting
%         idealOpts.max_iter       = 10;
%         idealOpts.fit_r2star     = true;
%         idealOpts.robust_fit     = true;
%         idealOpts.max_r2star     = [];
%
%         % Estimate an alternative initial field map from early echoes
%         idealOpts.initial_echoes = [];
%         if numel(TE) >= 4
%             idealOpts.initial_echoes = min(6,numel(TE)-1);
%         end
%
%         % Amplitude stabilization
%         idealOpts.amplitude_ridge        = 1e-4;
%         idealOpts.max_amplitude_ratio    = 5;
%         idealOpts.amplitude_error_budget = 0.05;
%
%         % GPU processing
%         idealOpts.use_gpu         = true;
%         idealOpts.gpu_chunk_bytes = [];
%
%         % Bipolar readout correction
%         idealOpts.fit_bipolar          = true;
%         idealOpts.bipolar_readout_dim  = 1;
%         idealOpts.bipolar_mask         = logical(Mask);
%         idealOpts.bipolar_phase0       = [];
%         idealOpts.bipolar_per_slice    = true;
%         idealOpts.bipolar_shared_slope = true;
%
%         % Bipolar phase estimation
%         idealOpts.bipolar_echo_index       = 2;
%         idealOpts.bipolar_max_slope        = 0.1;
%         idealOpts.bipolar_outer_iterations = 1;
%         idealOpts.bipolar_init_voxels      = 512;
%
%         % Automatic bipolar calibration
%         idealOpts.bipolar_calibrate                         = true;
%         idealOpts.bipolar_calibration_echoes                = min(5,numel(TE));
%         idealOpts.bipolar_calibration_iterations            = 30;
%         idealOpts.bipolar_calibration_preliminary_threshold = 0.85;
%         idealOpts.bipolar_calibration_water_threshold       = 0.90;
%
%         % Progress reporting
%         idealOpts.show_progress     = false;
%         idealOpts.progress_interval = 10;
%
%         % Run IDEAL
%         [water,fat,freq,iter,model,R2s_fit,bipolar, ...
%             ill_conditioned,iField_corrected] = ...
%             fit_IDEAL(iField,TE(:),freq0,R2s0,idealOpts);
%
%     ADAPTING THE EXAMPLE
%       - Set use_gpu=false for CPU processing.
%       - Set fit_bipolar=false for monopolar acquisitions.
%       - Set bipolar_mask=[] if no spatial mask is available.
%       - Set bipolar_calibrate=false to use the supplied mask directly
%         without automatic water-rich voxel classification.
%       - Set bipolar_per_slice=false for a single phase ramp across
%         the entire volume.
%       - Set bipolar_shared_slope=false for independent slice slopes.
%       - Set fit_r2star=false to hold R2* fixed at R2S0.
%       - Set show_progress=true to display fitting progress.
%
%     Adjust the example fat spectrum and amplitudes according to
%     the spectral model appropriate for the acquisition.
%
%   NOTES
%     Option names are case-sensitive. Missing or empty optional fields
%     take their default values. Unknown options generate warning
%     fit_IDEAL:UnknownOption and are ignored.
%
%     To treat unknown options as errors, use
%
%         warning('error','fit_IDEAL:UnknownOption')
%
%     SSE denotes the sum of squared differences between the measured
%     and modeled complex signals.
%
%   See README.md for usage examples and additional algorithm details.
%
% Created by Alexey V. Dimov (avd34@cornell.edu), Dec 2026
% ─── Check required inputs ───────────────────────────────────────────────────
if nargin ~= 5
    error('fit_IDEAL:CallForm', ...
        'Use fit_IDEAL(S,TE,F0,R2S0,OPTS).');
end
if ~isstruct(opts) || ~isscalar(opts)
    error('fit_IDEAL:Options','opts must be a scalar struct.');
end
if ~isfield(opts,'CF') || isempty(opts.CF) || ...
        ~isfield(opts,'peaksPpm') || isempty(opts.peaksPpm)
    error('fit_IDEAL:PpmOptions', ...
        'opts.CF and opts.peaksPpm are required.');
end
validateattributes(opts.CF,{'numeric'}, ...
    {'scalar','real','finite','positive'},mfilename,'opts.CF');
validateattributes(opts.peaksPpm,{'numeric'}, ...
    {'vector','nonempty','real','finite'},mfilename,'opts.peaksPpm');
f_fat = double(opts.peaksPpm)*(double(opts.CF)*1e-6);

% The last dimension holds echoes. All preceding dimensions are spatial.
matrix_size  = size(s0);
spatial_size = idealSpatialSize(matrix_size);   % always >= 2 elements
numvox       = prod(spatial_size);
numte        = matrix_size(end);

if numte < 3
    error('fit_IDEAL:EchoCount', ...
        'IDEAL fitting requires at least three echoes.');
end

% Use zero maps for empty initial values.
if isempty(R2s)
    R2s = zeros([1 numvox]);
end
if isempty(f0)
    f0 = zeros([1 numvox]);
end

% ─── 1) Configuration ────────────────────────────────────────────────────────
% Set individual options in opts to override these defaults for one call.
% Missing or empty fields use the values below. CF and peaksPpm are required.

% Water and fat separation
defaults.max_iter               = 30;       % Maximum IDEAL iterations
defaults.fat_amplitudes         = [];       % Required for multiple peaks, otherwise 1
defaults.fit_r2star             = false;    % Fit R2* instead of holding R2s fixed
defaults.max_r2star             = [];       % Upper limit in 1/s, [] = no limit
defaults.robust_fit             = false;    % Check field updates and stabilize fitted R2* amplitudes
defaults.initial_echoes         = [];       % Early echoes for a second initial field map, [] = off

% Amplitude stabilization with fit_r2star and robust_fit enabled
defaults.amplitude_ridge        = 1e-4;     % Relative ridge regularization
defaults.max_amplitude_ratio    = 5;        % Refit trigger, Inf disables the refit
defaults.amplitude_error_budget = 0.05;     % Allowed SSE increase as a fraction of signal energy

% GPU processing
defaults.use_gpu                = false;    % Fit voxels in GPU chunks
defaults.gpu_chunk_bytes        = [];       % Input bytes per chunk, [] = automatic

% Progress reporting
defaults.show_progress          = true;     % Print progress in the Command Window
defaults.progress_interval      = 2;        % Seconds between routine updates

% Bipolar readout correction
defaults.fit_bipolar           = false;     % Fit alternating odd/even phase
defaults.bipolar_readout_dim   = 1;         % Readout dimension of s0
defaults.bipolar_mask          = [];        % Spatial mask, [] = automatic
defaults.bipolar_phase0        = [];        % [rad/voxel, rad], [] = automatic
defaults.bipolar_per_slice     = false;     % Fit a separate intercept per slice
defaults.bipolar_shared_slope  = true;      % Share one slope in per-slice mode

% Bipolar phase estimation
defaults.bipolar_echo_index       = 2;      % Center echo of the initial triplet
defaults.bipolar_max_slope        = 0.1;    % Slope limit in rad/voxel
defaults.bipolar_outer_iterations = 1;      % Maximum phase refinement steps
defaults.bipolar_init_voxels      = 512;    % Sample size for the profile search

% Automatic bipolar calibration
defaults.bipolar_calibrate                         = false;        % Estimate a water-rich mask
defaults.bipolar_calibration_echoes                = min(5,numte); % First echoes to use
defaults.bipolar_calibration_iterations            = 30;           % Iterations per calibration fit
defaults.bipolar_calibration_preliminary_threshold = 0.85;         % First-pass water fraction
defaults.bipolar_calibration_water_threshold       = 0.90;         % Final water fraction

% Internal progress state for recursive calls
defaults.progress_label = 'IDEAL fitting';
defaults.internal_call_ = false;

% ─── 2) Apply user options ───────────────────────────────────────────────────

known = [fieldnames(defaults); {'CF';'peaksPpm'}];
unknown = setdiff(fieldnames(opts),known);   % case-sensitive, like field access
for k = 1:numel(unknown)
    hint = idealClosestOption(unknown{k},known);
    if isempty(hint)
        warning('fit_IDEAL:UnknownOption', ...
            'Ignoring unknown option opts.%s.',unknown{k});
    else
        warning('fit_IDEAL:UnknownOption', ...
            'Ignoring unknown option opts.%s. Did you mean opts.%s?', ...
            unknown{k},hint);
    end
end
opts = rmfield(opts,unknown);   % recursive calls then get a clean struct

% Keep explicit values such as false and 0.
names = fieldnames(defaults);
for k = 1:numel(names)
    if ~isfield(opts,names{k}) || isempty(opts.(names{k}))
        opts.(names{k}) = defaults.(names{k});
    end
end

% Only the outer call prints overall progress.
progress_top_level = ~opts.internal_call_;
max_iter = opts.max_iter;
opts.internal_call_ = true;

% ─── 3) Prepare the fat spectrum ─────────────────────────────────────────────

% Keep the offsets and amplitudes in the same peak order.
validateattributes(f_fat,{'numeric'}, ...
    {'vector','nonempty','real','finite'},mfilename,'f_fat');
f_fat = double(f_fat(:).');
if isempty(opts.fat_amplitudes)
    if numel(f_fat) > 1
        error('fit_IDEAL:FatAmplitudes', ...
            'Supply opts.fat_amplitudes when specifying multiple fat peaks.');
    end
    fat_amplitudes = 1;
else
    validateattributes(opts.fat_amplitudes,{'numeric'}, ...
        {'vector','nonempty','finite'},mfilename,'opts.fat_amplitudes');
    fat_amplitudes = opts.fat_amplitudes(:).';
    if numel(fat_amplitudes) ~= numel(f_fat)
        error('fit_IDEAL:FatSpectrum', ...
            'opts.fat_amplitudes must have one value per fat peak.');
    end
    if ~any(fat_amplitudes ~= 0)
        error('fit_IDEAL:FatSpectrum', ...
            'At least one fat amplitude must be nonzero.');
    end
end
opts.fat_amplitudes = fat_amplitudes;

% ─── 4) Validate fitting options ─────────────────────────────────────────────

% GPU and progress settings
validateattributes(opts.use_gpu,{'logical','numeric'}, ...
    {'scalar','real','finite'},mfilename,'opts.use_gpu');
validateattributes(opts.show_progress,{'logical','numeric'}, ...
    {'scalar','real','finite'},mfilename,'opts.show_progress');
validateattributes(opts.progress_interval,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'},mfilename,'opts.progress_interval');

% Field and R2* initialization
validateattributes(opts.fit_r2star,{'logical','numeric'}, ...
    {'scalar','real','finite'},mfilename,'opts.fit_r2star');
validateattributes(opts.robust_fit,{'logical','numeric'}, ...
    {'scalar','real','finite'},mfilename,'opts.robust_fit');
if ~isempty(opts.initial_echoes)
    validateattributes(opts.initial_echoes,{'numeric'}, ...
        {'scalar','real','finite','integer','positive'},mfilename,'opts.initial_echoes');
    if opts.initial_echoes < 3 || opts.initial_echoes >= numte
        error('fit_IDEAL:InitialEchoes', ...
            'opts.initial_echoes must be at least 3 and less than the echo count.');
    end
    if ~opts.robust_fit
        error('fit_IDEAL:InitialEchoes', ...
            'opts.initial_echoes requires opts.robust_fit=true.');
    end
end
if ~isempty(opts.max_r2star)
    validateattributes(opts.max_r2star,{'numeric'}, ...
        {'scalar','real','finite','positive'},mfilename,'opts.max_r2star');
end

% Amplitude stabilization
validateattributes(opts.amplitude_ridge,{'numeric'}, ...
    {'scalar','real','finite','nonnegative'},mfilename,'opts.amplitude_ridge');
validateattributes(opts.max_amplitude_ratio,{'numeric'}, ...
    {'scalar','real','positive'},mfilename,'opts.max_amplitude_ratio');
validateattributes(opts.amplitude_error_budget,{'numeric'}, ...
    {'scalar','real','finite','>=',0,'<=',1},mfilename,'opts.amplitude_error_budget');

% Bipolar readout and phase initialization
validateattributes(opts.fit_bipolar,{'logical','numeric'}, ...
    {'scalar','real','finite'},mfilename,'opts.fit_bipolar');
if opts.fit_bipolar
    validateattributes(t,{'numeric'}, ...
        {'vector','real','finite','nonnegative'},mfilename,'t');
    if numte < 3 || any(diff(t(:)) <= 0)
        error('fit_IDEAL:BipolarEchoTimes', ...
            'Bipolar fitting requires at least three increasing echo times.');
    end
    validateattributes(opts.bipolar_readout_dim,{'numeric'}, ...
        {'scalar','real','finite','integer','>=',1,'<=',numel(matrix_size)-1}, ...
        mfilename,'opts.bipolar_readout_dim');
    validateattributes(opts.bipolar_echo_index,{'numeric'}, ...
        {'scalar','real','finite','integer','>=',2,'<=',numte-1}, ...
        mfilename,'opts.bipolar_echo_index');
    validateattributes(opts.bipolar_max_slope,{'numeric'}, ...
        {'scalar','real','finite','positive'},mfilename,'opts.bipolar_max_slope');
    validateattributes(opts.bipolar_outer_iterations,{'numeric'}, ...
        {'scalar','real','finite','integer','nonnegative'}, ...
        mfilename,'opts.bipolar_outer_iterations');
    validateattributes(opts.bipolar_init_voxels,{'numeric'}, ...
        {'scalar','real','finite','integer','>=',16}, ...
        mfilename,'opts.bipolar_init_voxels');
    validateattributes(opts.bipolar_per_slice,{'logical','numeric'}, ...
        {'scalar','real','finite'},mfilename,'opts.bipolar_per_slice');
    validateattributes(opts.bipolar_shared_slope,{'logical','numeric'}, ...
        {'scalar','real','finite'},mfilename,'opts.bipolar_shared_slope');
    validateattributes(opts.bipolar_calibrate,{'logical','numeric'}, ...
        {'scalar','real','finite'},mfilename,'opts.bipolar_calibrate');
    if opts.bipolar_per_slice && ...
            (numel(matrix_size) ~= 4 || opts.bipolar_readout_dim > 2)
        error('fit_IDEAL:BipolarPerSlice', ...
            ['opts.bipolar_per_slice requires [Nx Ny Nz Necho] data ', ...
             'with bipolar_readout_dim 1 or 2.']);
    end
    if ~isempty(opts.bipolar_phase0)
        validateattributes(opts.bipolar_phase0,{'numeric'}, ...
            {'vector','numel',2,'real','finite'},mfilename,'opts.bipolar_phase0');
    end
    if ~isempty(opts.bipolar_mask)
        validateattributes(opts.bipolar_mask,{'logical','numeric'}, ...
            {'real','finite'},mfilename,'opts.bipolar_mask');
        if numel(opts.bipolar_mask) ~= numvox
            error('fit_IDEAL:BipolarMaskSize', ...
                'opts.bipolar_mask must have one value per spatial voxel.');
        end
    end

    % Water-rich mask calibration
    if opts.bipolar_calibrate
        validateattributes(opts.bipolar_calibration_echoes,{'numeric'}, ...
            {'scalar','real','finite','integer','>=',3,'<=',numte}, ...
            mfilename,'opts.bipolar_calibration_echoes');
        validateattributes(opts.bipolar_calibration_iterations,{'numeric'}, ...
            {'scalar','real','finite','integer','positive'}, ...
            mfilename,'opts.bipolar_calibration_iterations');
        validateattributes(opts.bipolar_calibration_water_threshold, ...
            {'numeric'},{'scalar','real','finite','>',0,'<=',1}, ...
            mfilename,'opts.bipolar_calibration_water_threshold');
        validateattributes(opts.bipolar_calibration_preliminary_threshold, ...
            {'numeric'},{'scalar','real','finite','>',0,'<=',1}, ...
            mfilename,'opts.bipolar_calibration_preliminary_threshold');
        if opts.bipolar_calibration_preliminary_threshold > ...
                opts.bipolar_calibration_water_threshold
            error('fit_IDEAL:BipolarCalibrationThresholds', ...
                'The preliminary water threshold must not exceed the final threshold.');
        end
    end
end

% Chunk size and iteration limit
if ~isempty(opts.gpu_chunk_bytes)
    validateattributes(opts.gpu_chunk_bytes,{'numeric'}, ...
        {'scalar','real','finite','positive'},mfilename,'opts.gpu_chunk_bytes');
end
validateattributes(max_iter,{'numeric'}, ...
    {'scalar','real','finite','integer','nonnegative'},mfilename,'max_iter');

% ─── 5) Check echo times and initial maps ────────────────────────────────────

if numel(t) ~= numte
    error('fit_IDEAL:EchoTimes','t must have one value per echo.');
end

if isnumeric(t) && isreal(t) && all(isfinite(t(:))) && max(t(:)) > 0.5
    warning('fit_IDEAL:EchoTimeUnits', ...
        'Echo times exceed 0.5 seconds; check whether TE was supplied in milliseconds.');
end

% Expand scalar initial values to one value per voxel.
if isscalar(f0) && numvox>1
    f0 = repmat(f0,[1 numvox]);
end
if isscalar(R2s) && numvox>1
    R2s = repmat(R2s,[1 numvox]);
end
if numel(f0) ~= numvox || numel(R2s) ~= numvox
    error('fit_IDEAL:MapSize','f0 and R2s must be scalar or one value per voxel.');
end

validateattributes(f0,{'numeric'}, ...
    {'real','finite'},mfilename,'f0');
validateattributes(R2s,{'numeric'}, ...
    {'real','finite','nonnegative'},mfilename,'R2s');

% Check the echo order required by each fitting mode.
if opts.fit_r2star
    validateattributes(t,{'numeric'}, ...
        {'vector','real','finite','nonnegative'},mfilename,'t');
    if numte < 3 || any(diff(t(:)) <= 0)
        error('fit_IDEAL:R2EchoTimes', ...
            'R2* fitting requires at least three strictly increasing echo times.');
    end
end
if opts.robust_fit || ~isempty(opts.initial_echoes)
    validateattributes(t,{'numeric'}, ...
        {'vector','real','finite','nonnegative'},mfilename,'t');
    if any(diff(t(:)) <= 0)
        error('fit_IDEAL:RobustEchoTimes', ...
            'Robust fitting requires strictly increasing echo times.');
    end
end

% ─── 6) Initialize outputs and correct bipolar phase ─────────────────────────

bipolar = [];
if nargout >= 9 && ~opts.fit_bipolar
    iField_corrected = s0;
end
if progress_top_level
    idealProgress(opts,true,'Starting fit (%d voxels, %d echoes)',numvox,numte);
end

% The bipolar branch returns after selecting the final phase map.
if opts.fit_bipolar
    % Without calibration, run one fit with the supplied or automatic mask.
    choices = {[]};
    if opts.bipolar_calibrate
        idealProgress(opts,true,'Bipolar calibration: estimating readout phase');
        [choices,common] = bipolarCalibrateMask( ...
            s0,t,f_fat,f0,R2s,opts,matrix_size);
        opts.bipolar_calibrate = false;
    end

    bestSSE = inf;
    if numel(choices)>1
        rawFlat = reshape(gather(s0),[],numte);
    end

    % Fit each valid calibration with its own phase mask.
    for k = 1:numel(choices)
        calibration = choices{k};
        if ~isempty(calibration)
            opts.bipolar_mask = calibration.mask;
        end

        if opts.bipolar_per_slice
            if opts.bipolar_shared_slope && ~isempty(calibration) && ...
                    any(~calibration.refined_borrowed_slices)
                [water,fat,freq,iter,model,R2s_fit,bipolar,ill_conditioned] = ...
                    fitBipolarSharedCandidates(s0,t,f_fat,f0,R2s,max_iter, ...
                        opts,matrix_size,calibration);
            else
                [water,fat,freq,iter,model,R2s_fit,bipolar,ill_conditioned] = ...
                    fitBipolarPerSlice(s0,t,f_fat,f0,R2s,max_iter,opts,matrix_size);
            end
        else
            [water,fat,freq,iter,model,R2s_fit,bipolar,ill_conditioned] = ...
                fitBipolar(s0,t,f_fat,f0,R2s,max_iter,opts,matrix_size);
        end
        if ~isempty(calibration)
            bipolar.calibration = calibration;
        end

        % Compare all candidates over the same voxels and all echoes.
        if numel(choices)>1
            modelFlat = reshape(model,[],numte);
            sse = 0;
            for echo = 1:numte
                residual = double(rawFlat(common,echo)) - ...
                    double(modelFlat(common,echo));
                sse = sse + sum(abs(residual).^2);
            end
            clear modelFlat residual
            if isfinite(sse) && sse<bestSSE
                bestSSE = sse;
                winner = {water,fat,freq,iter,model,R2s_fit,bipolar,ill_conditioned};
            end
        end
    end

    % Keep the outputs from the winning candidate together.
    if numel(choices)>1
        if ~isfinite(bestSSE)
            error('fit_IDEAL:BipolarCalibrationSSE', ...
                'No calibration candidate produced a finite common-mask SSE.');
        end
        [water,fat,freq,iter,model,R2s_fit,bipolar,ill_conditioned] = winner{:};
    end

    % Remove the final estimated bipolar phase from the measured signal.
    if nargout >= 9
        phase = bipolar.phase_map(:);
        factor = cast(exp(-1i*phase),'like',s0);

        iField_corrected = reshape(s0,[numvox numte]);

        for echo = 1:numte
            if mod(echo,2)==1
                iField_corrected(:,echo) = ...
                    iField_corrected(:,echo).*factor;
            else
                iField_corrected(:,echo) = ...
                    iField_corrected(:,echo).*conj(factor);
            end
        end

        iField_corrected = reshape(iField_corrected,matrix_size);
    end
    if progress_top_level
        idealProgress(opts,true,'Bipolar fit complete');
    end
    return
end

% ─── 7) Fit voxel chunks on the GPU ──────────────────────────────────────────

if opts.use_gpu
    if exist('canUseGPU','file')~=2 || ~canUseGPU
        error('fit_IDEAL:GPUUnavailable', ...
            'opts.use_gpu requires Parallel Computing Toolbox and an available GPU.');
    end
    if isa(s0,'gpuArray')
        input_class = classUnderlying(s0);
    else
        input_class = class(s0);
    end
    if ~any(strcmp(input_class,{'single','double'}))
        error('fit_IDEAL:GPUInputType','GPU fitting requires single or double input.');
    end

    % Limit the initial chunk size using the available device memory.
    device = gpuDevice;
    chunk_bytes = min(16e6,floor(device.AvailableMemory/64));
    if ~isempty(opts.gpu_chunk_bytes)
        chunk_bytes = min(chunk_bytes,opts.gpu_chunk_bytes);
    end
    input_info = whos('s0','f0','R2s');
    bytes_per_voxel = max(1,sum([input_info.bytes])/numvox);
    vox_per_chunk = max(1,floor(chunk_bytes/bytes_per_voxel));
    idealProgress(opts,true, ...
        '%s: GPU fitting %d voxels in chunks of up to %d', ...
        opts.progress_label,numvox,vox_per_chunk);

    % Each row contains all echoes for one voxel.
    sflat  = reshape(s0,[numvox numte]);
    f0flat = reshape(f0,[1 numvox]);
    r2flat = reshape(R2s,[1 numvox]);

    % The inner call already receives GPU arrays. Skip chunking there.
    chunk_opts         = opts;
    chunk_opts.use_gpu = false;
    iter  = 0;
    first = 1;
    while first<=numvox
        last = min(first+vox_per_chunk-1,numvox);
        nchunk = last-first+1;
        if opts.show_progress
            chunk_opts.progress_label = sprintf( ...
                '%s, GPU voxels %d-%d/%d',opts.progress_label,first,last,numvox);
            idealProgress(opts,false,'%s',chunk_opts.progress_label);
        end
        try
            chunk_s0 = gpuArray(reshape(sflat(first:last,:),[nchunk 1 numte]));
            chunk_f0 = gpuArray(f0flat(first:last));
            chunk_r2 = gpuArray(r2flat(first:last));
            [chunk_water, chunk_fat, chunk_freq, chunk_iter, ...
                chunk_model, chunk_R2s, ~, chunk_ill_conditioned] = ...
                fit_IDEAL(chunk_s0,t,chunk_f0,chunk_r2,chunk_opts);

            chunk_water = gather(chunk_water(:));
            chunk_fat = gather(chunk_fat(:));
            chunk_freq = gather(chunk_freq(:));
            chunk_model = reshape(gather(chunk_model),[nchunk numte]);
            chunk_R2s = gather(chunk_R2s(:));

            % Use the first chunk to determine the output types.
            if first==1
                water = complex(zeros(spatial_size,class(chunk_water)));
                fat = complex(zeros(spatial_size,class(chunk_fat)));
                freq = zeros(spatial_size,class(chunk_freq));
                model = complex(zeros(matrix_size,class(chunk_model)));
                R2s_fit = zeros(spatial_size,class(chunk_R2s));
                ill_conditioned = false(spatial_size);
            end
            water(first:last) = chunk_water;
            fat(first:last) = chunk_fat;
            freq(first:last) = chunk_freq;
            R2s_fit(first:last) = chunk_R2s;
            ill_conditioned(first:last) = gather(chunk_ill_conditioned(:));
            for echo=1:numte
                model((echo-1)*numvox+(first:last)) = chunk_model(:,echo);
            end
            iter = max(iter,chunk_iter);
            clear chunk_s0 chunk_f0 chunk_r2 chunk_water chunk_fat
            clear chunk_freq chunk_model chunk_R2s chunk_ill_conditioned
            first = last+1;
        catch ME
            clear chunk_s0 chunk_f0 chunk_r2 chunk_water chunk_fat
            clear chunk_freq chunk_model chunk_R2s chunk_ill_conditioned
            memory_error = contains(lower(ME.message),'out of memory') || ...
                contains(lower(ME.message),'insufficient memory') || ...
                contains(upper(ME.identifier),'OOM');
            if ~memory_error || nchunk<=1
                rethrow(ME)
            end
            % Retry the same voxels with a smaller chunk.
            vox_per_chunk = max(1,floor(nchunk/2));
            warning('fit_IDEAL:GPUChunkRetry', ...
                'Memory allocation failed; retrying with %d voxels per GPU chunk.', ...
                vox_per_chunk);
        end
    end
    if progress_top_level
        idealProgress(opts,true,'%s: GPU fit complete',opts.progress_label);
    end
    return
end

% ─── 8) Estimate an alternative initial field map ────────────────────────────

% The full fit compares this estimate with F0 at each voxel using all echoes.
initial_freq_early = [];
if ~isempty(opts.initial_echoes)
    early_count = opts.initial_echoes;
    idealProgress(opts,true, ...
        '%s: estimating a seed from the first %d echoes', ...
        opts.progress_label,early_count);
    early_signal = reshape(s0,[numvox numte]);
    early_signal = reshape(early_signal(:,1:early_count), ...
        [spatial_size early_count]);
    early_opts                = opts;
    early_opts.use_gpu        = false;
    early_opts.robust_fit     = false;
    early_opts.initial_echoes = [];
    early_opts.fit_r2star     = false;
    early_opts.progress_label = sprintf( ...
        '%s / early-echo seed',opts.progress_label);
    [~,~,initial_freq_early] = fit_IDEAL(early_signal,t(1:early_count),f0,R2s,early_opts);

    initial_freq_early = reshape(initial_freq_early,[1 numvox]);
end

% ─── 9) Arrange echoes and build the fat basis ───────────────────────────────

% The solvers use one column per voxel and one row per echo.
s0  = permute(s0, [length(matrix_size) 1:length(matrix_size)-1]);
s0  = reshape(s0,[numte numvox]);
R2s = reshape(R2s,[1 numvox]);
f0  = reshape(f0,[1 numvox]);
t   = reshape(t,[numte 1]);

on_gpu = isa(s0,'gpuArray');
if on_gpu
    R2s = gpuArray(R2s);
    f0 = gpuArray(f0);
    t = gpuArray(t);
end

% Combine the weighted fat peaks at each echo time.
echo_t = t;
fat_basis = fat_amplitudes(1)*exp(1i*2*pi*f_fat(1)*echo_t);
for peak = 2:numel(f_fat)
    fat_basis = fat_basis + fat_amplitudes(peak)* ...
        exp(1i*2*pi*f_fat(peak)*echo_t);
end

% ─── 10) Fit water, fat and the field map ────────────────────────────────────

% Both solvers return the model in the original signal dimensions.
if opts.fit_r2star
    [water,fat,freq,iter,model,R2s_fit,ill_conditioned] = fitR2Star( ...
        s0,echo_t,fat_basis,f0,initial_freq_early,R2s,max_iter,matrix_size,opts);
else
    [water,fat,freq,iter,model,R2s_fit,ill_conditioned] = fitFixedR2( ...
        s0,echo_t,fat_basis,f0,initial_freq_early,R2s,max_iter,matrix_size,opts);
end

if progress_top_level
    idealProgress(opts,true,'IDEAL fit complete (%d iterations)',iter);
end


% ─── Advanced algorithm settings ──────────────────────────────────────────────

function cfg = idealAlgorithmSettings()
% Internal constants shared by the local solvers. User options live in section 1.
% Cache the settings because the linear solve runs inside the search loops.
persistent settings
if ~isempty(settings)
    cfg = settings;
    return
end

% Field and R2* updates
cfg.backtrack_trials       = 8;       % Include the full step
cfg.max_field_change_hz    = 0.1;     % Fixed R2*, default fit
cfg.rms_field_change_hz    = 0.01;    % Robust or joint R2* fit
cfg.rms_r2_change          = 0.1;     % Joint R2* fit, 1/s

% Linear solves and amplitude stabilization
cfg.single_ridge           = 1e-6;    % Default ridge for single precision
cfg.double_ridge           = 1e-12;   % Default ridge for double precision
cfg.refit_ridge_floor      = 1e-12;   % Lower bound for the amplitude search
cfg.refit_ridge_upper      = 10;
cfg.refit_iterations       = 20;

% Signal masks. Calibration uses a percentile floor, the automatic ROI a capped peak.
cfg.signal_percentile      = 90;      % Finite, positive signal magnitudes
cfg.mask_fraction          = 0.05;    % Fraction of the reference magnitude
cfg.mask_peak_cap          = 15;      % Limit the peak to this multiple of the percentile
cfg.calibration_floor      = 0.05;    % Fraction of the calibration percentile
cfg.profile_floor          = 0.02;    % Fraction of the profile-search percentile
cfg.triplet_weight_pct     = 90;      % Clip triplet weights at this percentile

% Slice reliability and coverage along the readout axis
cfg.min_mask_voxels        = 16;      % Absolute minimum for calibration and slice masks
cfg.min_slice_fraction     = 0.02;    % Fraction of the entire slice
cfg.min_positions          = 8;       % Distinct readout positions
cfg.min_position_fraction  = 0.20;    % Fraction of the readout length
cfg.min_span_fraction      = 0.25;    % Inclusive first-to-last span

% Neighbor pairs for the initial slope, counted separately from mask voxels
cfg.preferred_pairs        = 64;
cfg.preferred_pair_fraction = 0.12;
cfg.min_pairs              = 16;
cfg.min_pair_fraction      = 0.02;

% Intercept search. Use odd grid sizes to sample zero exactly.
cfg.shared_grid_points     = 33;      % Calibrated shared slope, including both endpoints
cfg.max_candidates         = 5;       % Includes the zero intercept
cfg.fallback_grid_points   = 9;       % Global and independent-slope fallback
cfg.fallback_water_fraction = 0.01;   % Trigger as a fraction of the base mask
cfg.intercept_sample_size  = 1024;    % Sampled IDEAL search
cfg.branch_sample_size     = 256;     % Resolve the two triplet branches
cfg.branch_iterations      = 6;
cfg.intercept_improvement  = 0.01;    % Require a greater fractional drop in full-slice SSE

% Phase initialization and local refinement
cfg.min_phase_samples      = 3;
cfg.min_profile_voxels     = 16;
cfg.profile_ridge          = 1e-6;
cfg.min_slope_points       = 41;
cfg.slope_sampling_factor  = 4;
cfg.profile_intercepts     = 25;      % Endpoints included
cfg.refinement_passes      = 2;
cfg.refinement_points      = 11;      % Odd, includes the current estimate

% Bipolar phase updates
cfg.seed_difference_rad    = 0.01;    % Test the alternate seed above this difference
cfg.slope_tolerance        = 1e-5;    % rad/voxel
cfg.intercept_tolerance    = 1e-3;    % rad
cfg.phase_step_fractions   = [1 0.5 0.25 0.125];
cfg.phase_slope_points     = 401;     % Odd, includes zero

settings = cfg;

% ─── Water and fat separation ────────────────────────────────────────────────

function [water,fat,freq,iter,model,R2s_fit,ill_conditioned] = fitFixedR2( ...
    signal,te,fat_basis,freq0,initial_freq_early,r2,max_iter,matrix_size,opts)
% Variable-projection frequency fit with optional signal-error backtracking.
cfg = idealAlgorithmSettings();
numvox = size(signal,2);
freq_row = freq0;
[p,pc,w,f,model_echo,residual,sse,g11,g12,g22,detG,bad_det] = ...
    r2LinearFit(signal,te,fat_basis,freq_row,r2);
if ~isempty(initial_freq_early)
    [~,~,~,~,~,~,early_sse] = r2LinearFit( ...
        signal,te,fat_basis,initial_freq_early,r2);
    use_early = isfinite(early_sse) & early_sse < sse;
    freq_row(use_early) = initial_freq_early(use_early);
    [p,pc,w,f,model_echo,residual,sse,g11,g12,g22,detG,bad_det] = ...
        r2LinearFit(signal,te,fat_basis,freq_row,r2);
end
iter = 0;
% Jacobian arrays below contain only the live columns, in index order.
live = reshape(find(true(size(sse),'like',bad_det)),1,[]);
for k = 1:max_iter
    idealProgress(opts,false,'%s: iteration %d/%d (fixed R2*)', ...
        opts.progress_label,k,max_iter);
    jac = 1i*2*pi*te.*model_echo(:,live);
    b1 = sum(conj(p).*jac,1);
    b2 = sum(conj(pc).*jac,1);
    u1 = (g22.*b1-g12.*b2)./detG;
    u2 = (g11.*b2-conj(g12).*b1)./detG;
    projected_jac = jac-p.*u1-pc.*u2;
    jac_norm = sum(abs(projected_jac).^2,1);
    delta_freq = real(sum(conj(projected_jac).*residual,1))./jac_norm;
    delta_freq(~isfinite(delta_freq)) = 0;
    old_freq = freq_row;
    if opts.robust_fit
        pending = reshape(find(delta_freq ~= 0),1,[]);
        for backtrack = 1:cfg.backtrack_trials
            if isempty(pending), break, end
            idx = live(pending);
            step = 2^(1-backtrack);
            trial_freq = freq_row(idx)+step.*delta_freq(pending);
            [~,~,~,~,~,~,trial_sse] = r2LinearFit( ...
                signal(:,idx),te,fat_basis,trial_freq,r2(idx));
            improved = isfinite(trial_sse) & trial_sse < sse(idx);
            keep = idx(improved);
            freq_row(keep) = trial_freq(improved);
            pending = pending(~improved);
        end
    else
        if k == 1
            freq_row = freq_row + delta_freq;
        else
            freq_row(live) = freq_row(live) + delta_freq;
        end
    end
    % A stationary voxel would repeat the same solve on the next pass.
    % Preserve MATLAB precision promotion on the first unconstrained update.
    if k == 1 && ~opts.robust_fit
        moved = true(size(bad_det),'like',bad_det);
    else
        moved = freq_row ~= old_freq;
    end
    live = reshape(find(moved),1,[]);
    iter = k;
    if isempty(live), break, end
    % Update only the active voxels. The others retain their last solution.
    [p,pc,active_water,active_fat,active_model,residual,active_sse, ...
        g11,g12,g22,detG,active_bad_det] = ...
        r2LinearFit(signal(:,live),te,fat_basis,freq_row(live),r2(live));
    w(live) = active_water;
    f(live) = active_fat;
    model_echo(:,live) = active_model;
    sse(live) = active_sse;
    bad_det(live) = active_bad_det;
    if opts.robust_fit
        freq_step_rms = sqrt(sum((freq_row-old_freq).^2,2)/numvox);
        converged = freq_step_rms < cfg.rms_field_change_hz;
    else
        converged = max(abs(freq_row-old_freq)) <= cfg.max_field_change_hz;
    end

    if gather(converged)
        break
    end
end
spatial_size = idealSpatialSize(matrix_size);
freq = reshape(freq_row,spatial_size);
R2s_fit = reshape(r2,spatial_size);
water = reshape(w,spatial_size);
fat = reshape(f,spatial_size);
model = reshape(model_echo.',matrix_size);
ill_conditioned = reshape(logical(bad_det),spatial_size);

function [water,fat,freq,iter,model,R2s_fit,ill_conditioned] = fitR2Star( ...
    signal,te,fat_basis,freq0,initial_freq_early,r20,max_iter,matrix_size,opts)
% Variable projection: solve complex water/fat amplitudes at each trial
% frequency and R2*, then update the shared complex exponent.
cfg = idealAlgorithmSettings();
numvox = size(signal,2);
freq_row = freq0;
r2_row = r20;
if isempty(opts.max_r2star)
    max_r2star = inf;
else
    max_r2star = opts.max_r2star;
end
r2_row = min(r2_row,max_r2star);
if opts.robust_fit
    ridge_ratio = opts.amplitude_ridge;
else
    ridge_ratio = [];
end
[p,pc,w,f,model_echo,residual,sse,g11,g12,g22,detG,bad_det] = ...
    r2LinearFit(signal,te,fat_basis,freq_row,r2_row,ridge_ratio);
if ~isempty(initial_freq_early)
    [~,~,~,~,~,~,early_sse] = r2LinearFit( ...
        signal,te,fat_basis,initial_freq_early,r2_row,ridge_ratio);
    use_early = isfinite(early_sse) & early_sse < sse;
    freq_row(use_early) = initial_freq_early(use_early);
    [p,pc,w,f,model_echo,residual,sse,g11,g12,g22,detG,bad_det] = ...
        r2LinearFit(signal,te,fat_basis,freq_row,r2_row,ridge_ratio);
end
if opts.robust_fit
    all_p = p;
    all_pc = pc;
end
iter = 0;
% Jacobian arrays below contain only the live columns, in index order.
live = reshape(find(true(size(sse),'like',bad_det)),1,[]);
for k = 1:max_iter
    idealProgress(opts,false,'%s: iteration %d/%d (fitting R2*)', ...
        opts.progress_label,k,max_iter);
    % d(model)/d(1i*2*pi*freq-R2*) = te .* model.
    jac = te.*model_echo(:,live);
    b1 = sum(conj(p).*jac,1);
    b2 = sum(conj(pc).*jac,1);
    u1 = (g22.*b1-g12.*b2)./detG;
    u2 = (g11.*b2-conj(g12).*b1)./detG;
    projected_jac = jac-p.*u1-pc.*u2;
    jac_norm = sum(abs(projected_jac).^2,1);
    delta = sum(conj(projected_jac).*residual,1)./jac_norm;
    delta(~isfinite(delta)) = 0;
    delta_freq = imag(delta)/(2*pi);
    delta_r2 = -real(delta);
    old_freq = freq_row;
    old_r2 = r2_row;
    pending = reshape(find(delta_freq ~= 0 | delta_r2 ~= 0),1,[]);
    for backtrack = 1:cfg.backtrack_trials
        if isempty(pending), break, end
        idx = live(pending);
        step = 2^(1-backtrack);
        trial_freq = freq_row(idx)+step.*delta_freq(pending);
        trial_r2 = min(max(0,r2_row(idx)+step.*delta_r2(pending)),max_r2star);
        [~,~,~,~,~,~,trial_sse] = r2LinearFit( ...
            signal(:,idx),te,fat_basis,trial_freq,trial_r2,ridge_ratio);
        improved = isfinite(trial_sse) & trial_sse < sse(idx);
        keep = idx(improved);
        freq_row(keep) = trial_freq(improved);
        r2_row(keep) = trial_r2(improved);
        pending = pending(~improved);
    end
    % A stationary voxel would repeat the same solve on the next pass.
    moved = freq_row ~= old_freq | r2_row ~= old_r2;
    live = reshape(find(moved),1,[]);
    iter = k;
    if isempty(live), break, end
    % Carry the determinant flags with the amplitudes for the active voxels.
    [p,pc,active_water,active_fat,active_model,residual,active_sse, ...
        g11,g12,g22,detG,active_bad_det] = ...
        r2LinearFit(signal(:,live),te,fat_basis,freq_row(live),r2_row(live),ridge_ratio);
    w(live) = active_water;
    f(live) = active_fat;
    model_echo(:,live) = active_model;
    sse(live) = active_sse;
    bad_det(live) = active_bad_det;
    if opts.robust_fit
        all_p(:,live) = p;
        all_pc(:,live) = pc;
    end
    freq_step_rms = sqrt(sum((freq_row-old_freq).^2,2)/numvox);
    r2_step_rms = sqrt(sum((r2_row-old_r2).^2,2)/numvox);
    if gather(freq_step_rms) < cfg.rms_field_change_hz && ...
            gather(r2_step_rms) < cfg.rms_r2_change
        break
    end
end
if opts.robust_fit
    [w,f,model_echo,bad_det] = stabilizeR2Amplitudes( ...
        signal,all_p,all_pc,w,f,sse,bad_det,opts);
end
spatial_size = idealSpatialSize(matrix_size);
freq = reshape(freq_row,spatial_size);
R2s_fit = reshape(r2_row,spatial_size);
water = reshape(w,spatial_size);
fat = reshape(f,spatial_size);
model = reshape(model_echo.',matrix_size);
ill_conditioned = reshape(logical(bad_det),spatial_size);


% ─── Linear amplitude fitting ────────────────────────────────────────────────

function [p,pc,w,f,model,residual,sse,g11,g12,g22,detG,bad_det] = ...
    r2LinearFit(signal,te,fat_basis,freq,r2,regularizer)
% Solve the two complex amplitudes at the current field and R2* estimates.
p = exp(te.*(1i*2*pi*freq-r2));
pc = p.*fat_basis;
g11 = sum(abs(p).^2,1);
g12 = sum(conj(p).*pc,1);
g22 = sum(abs(pc).^2,1);
if nargin < 6 || isempty(regularizer)
    cfg = idealAlgorithmSettings();
    if isa(signal,'gpuArray')
        precision = classUnderlying(signal);
    else
        precision = class(signal);
    end
    if strcmp(precision,'single')
        regularizer = cfg.single_ridge;
    else
        regularizer = cfg.double_ridge;
    end
end
ridge = regularizer.*max(g11,g22);
g11 = g11+ridge;
g22 = g22+ridge;
detG = real(g11.*g22-abs(g12).^2);
bad_det = detG <= 0;
detG(bad_det) = 1;
b1 = sum(conj(p).*signal,1);
b2 = sum(conj(pc).*signal,1);
w = (g22.*b1-g12.*b2)./detG;
f = (g11.*b2-conj(g12).*b1)./detG;
model = p.*w+pc.*f;
residual = signal-model;
sse = sum(abs(residual).^2,1);

function [w,f,model,bad_det] = stabilizeR2Amplitudes( ...
    signal,p,pc,w,f,sse,bad_det,opts)
% For unusually large TE=0 maps, shrink the water/fat amplitudes toward
% the requested ratio while limiting the measured-echo SSE increase.
% This step leaves the fitted R2* values unchanged.
cfg = idealAlgorithmSettings();
signal_max = max(abs(signal),[],1);
ratio = (abs(w)+abs(f))./max(signal_max,eps);
hot = ratio > opts.max_amplitude_ratio;
model = p.*w+pc.*f;
if ~gather(any(hot)) || opts.amplitude_error_budget == 0
    return
end
idx = reshape(find(hot),1,[]);
% Keep GPU vector arithmetic when a multi-voxel chunk has one hot voxel.
duplicate = isa(signal,'gpuArray') && numel(idx)==1 && numel(w)>1;
if duplicate
    idx = [idx idx];
end
signal = signal(:,idx);
p = p(:,idx);
pc = pc(:,idx);
signal_max = signal_max(idx);
sse = sse(idx);
energy = sum(abs(signal).^2,1);
limit = sse+opts.amplitude_error_budget.*energy;
g11 = sum(abs(p).^2,1);
g12 = sum(conj(p).*pc,1);
g22 = sum(abs(pc).^2,1);
b1 = sum(conj(p).*signal,1);
b2 = sum(conj(pc).*signal,1);
scale = max(g11,g22);
low = max(opts.amplitude_ridge,cfg.refit_ridge_floor).*ones(size(sse),'like',sse);
high = cfg.refit_ridge_upper.*ones(size(sse),'like',sse);
for k = 1:cfg.refit_iterations
    ridge_ratio = sqrt(low.*high);
    [trial_w,trial_f,~,trial_sse] = ridgeSolve( ...
        signal,p,pc,g11,g12,g22,b1,b2,scale,ridge_ratio);
    trial_ratio = (abs(trial_w)+abs(trial_f))./max(signal_max,eps);
    keep_increasing = isfinite(trial_sse) & ...
        trial_sse <= limit & trial_ratio > opts.max_amplitude_ratio;
    low(keep_increasing) = ridge_ratio(keep_increasing);
    high(~keep_increasing) = ridge_ratio(~keep_increasing);
end
[trial_w,trial_f,~,trial_sse,trial_bad] = ridgeSolve( ...
    signal,p,pc,g11,g12,g22,b1,b2,scale,low);
[high_w,high_f,~,high_sse,high_bad] = ridgeSolve( ...
    signal,p,pc,g11,g12,g22,b1,b2,scale,high);
high_ratio = (abs(high_w)+abs(high_f))./max(signal_max,eps);
use_high = isfinite(high_sse) & high_sse <= limit & ...
    high_ratio <= opts.max_amplitude_ratio;
trial_w(use_high) = high_w(use_high);
trial_f(use_high) = high_f(use_high);
trial_sse(use_high) = high_sse(use_high);
trial_bad(use_high) = high_bad(use_high);
use_trial = isfinite(trial_sse) & trial_sse <= limit & ...
    (abs(trial_w)+abs(trial_f) < abs(w(idx))+abs(f(idx)));
if duplicate
    use_trial(end) = false;
end
keep = idx(use_trial);
w(keep) = trial_w(use_trial);
f(keep) = trial_f(use_trial);
bad_det(keep) = trial_bad(use_trial);
model(:,keep) = p(:,use_trial).*w(keep)+pc(:,use_trial).*f(keep);

function [w,f,model,sse,bad_det] = ridgeSolve( ...
    signal,p,pc,g11,g12,g22,b1,b2,scale,ridge_ratio)
% Try one ridge strength and measure its effect on the echo residuals.
ridge = ridge_ratio.*scale;
h11 = g11+ridge;
h22 = g22+ridge;
detG = real(h11.*h22-abs(g12).^2);
bad_det = detG <= 0;
detG(bad_det) = 1;
w = (h22.*b1-g12.*b2)./detG;
f = (h11.*b2-conj(g12).*b1)./detG;
model = p.*w+pc.*f;
sse = sum(abs(signal-model).^2,1);


% ─── Bipolar calibration ─────────────────────────────────────────────────────

function [choices,common] = bipolarCalibrateMask(raw,te,f_fat,f0,r20,opts,matrix_size)
% Build a water-rich mask for each viable intercept. Keep one common mask for scoring.
% A direct water/fat fit to raw bipolar echoes mistakes the alternating
% phase for fat. Use local spatial differences of the echo-triplet phase
% for a rough slope; these largely cancel the constant phase of fat.
cfg = idealAlgorithmSettings();
raw = gather(raw);
f0 = gather(f0);
r20 = gather(r20);
spatial_size = idealSpatialSize(matrix_size);
numvox = prod(spatial_size);
numte = matrix_size(end);
cal_echoes = opts.bipolar_calibration_echoes;
flat = reshape(raw,[numvox numte]);
frequency = f0(:);
decay = r20(:);
strength = zeros(numvox,1,class(raw));
finite_echoes = true(numvox,1);
for echo = 1:numte
    strength = max(strength,abs(flat(:,echo)));
    if echo<=cal_echoes
        finite_echoes = finite_echoes & isfinite(flat(:,echo));
    end
end
if isempty(opts.bipolar_mask)
    base_mask = true(numvox,1);
else
    base_mask = logical(gather(opts.bipolar_mask(:)));
end
base_mask = base_mask & isfinite(strength) & strength>0 & ...
    isfinite(frequency) & isfinite(decay) & decay>=0 & ...
    finite_echoes;
clear finite_echoes
% Use a slice-relative floor so weak background noise cannot become a
% water-rich calibration voxel, without excluding lower-signal slices.
if numel(spatial_size)==3 && opts.bipolar_readout_dim<=2
    slice_voxels = prod(spatial_size(1:2));
    for slice = 1:spatial_size(3)
        range = (slice-1)*slice_voxels+(1:slice_voxels);
        values = strength(range);
        local_mask = base_mask(range);
        if any(local_mask)
            floor_value = cfg.calibration_floor*prctile(values(local_mask),cfg.signal_percentile);
            base_mask(range) = local_mask & values>=floor_value;
        end
    end
else
    if any(base_mask)
        base_mask = base_mask & ...
            strength>=cfg.calibration_floor*prctile(strength(base_mask),cfg.signal_percentile);
    end
end
if nnz(base_mask) < cfg.min_mask_voxels
    error('fit_IDEAL:BipolarCalibrationMask', ...
        'Bipolar calibration needs at least %d finite, nonzero input voxels.',cfg.min_mask_voxels);
end
index = bipolarReadoutIndex(spatial_size,opts.bipolar_readout_dim);
if isempty(opts.bipolar_phase0)
    if numel(spatial_size)==3 && opts.bipolar_readout_dim<=2
        slice_voxels = prod(spatial_size(1:2));
        slice_slopes = nan(spatial_size(3),1);
        slice_pairs = zeros(spatial_size(3),1);
        for slice = 1:spatial_size(3)
            range = (slice-1)*slice_voxels+(1:slice_voxels);
            [slice_slopes(slice),slice_pairs(slice)] = bipolarLocalSlope( ...
                flat(range,:),te,frequency(range),base_mask(range), ...
                spatial_size(1:2),opts);
        end
        enough_pairs = slice_pairs >= max(cfg.preferred_pairs, ...
            ceil(cfg.preferred_pair_fraction*slice_voxels));
        if ~any(enough_pairs)
            enough_pairs = slice_pairs>=max(cfg.min_pairs,ceil(cfg.min_pair_fraction*slice_voxels));
        end
        if any(enough_pairs)
            initial_slope = median(slice_slopes(enough_pairs),'omitnan');
        else
            initial_slope = nan;
        end
    else
        [initial_slope,slice_pairs] = bipolarLocalSlope( ...
            flat,te,frequency,base_mask,spatial_size,opts);
        [second_lag,~] = bipolarLocalSlope( ...
            flat,te,frequency,base_mask,spatial_size,opts,2);
        if isfinite(second_lag)
            initial_slope = mean([initial_slope,second_lag],'omitnan');
        end
        slice_slopes = initial_slope;
    end
    if ~isfinite(initial_slope)
        error('fit_IDEAL:BipolarCalibrationSlope', ...
            'The input mask has too few neighboring readout voxels for calibration.');
    end
    initial_coeff = [initial_slope 0];
else
    initial_coeff = double(opts.bipolar_phase0(:).');
    slice_slopes = [];
    slice_pairs = [];
end
cal_opts = opts;
cal_opts.max_iter = opts.bipolar_calibration_iterations;
cal_opts.fit_bipolar = false;
cal_opts.bipolar_calibrate = false;
cal_opts.bipolar_mask = [];
cal_opts.fit_r2star = false;
cal_opts.robust_fit = false;
cal_opts.initial_echoes = [];
common = base_mask;
choices = {};
use_multiple_intercepts = opts.bipolar_per_slice && opts.bipolar_shared_slope && ...
    isempty(opts.bipolar_phase0);
candidates = initial_coeff(2);
if use_multiple_intercepts
    ranked = bipolarCalibrationIntercept( ...
        flat,te,f_fat,f0,r20,index,base_mask,initial_coeff(1), ...
        cal_echoes,opts.bipolar_calibration_iterations,cal_opts,true);
    ranked = ranked(ranked~=0);
    candidates = [0 ranked(1:min(cfg.max_candidates-1,numel(ranked)))];
end

for k = 1:numel(candidates)
    initial_coeff(2) = candidates(k);
    cal_opts.progress_label = 'Bipolar calibration / first IDEAL pass';
    idealProgress(opts,true, ...
        'Bipolar calibration: first IDEAL pass (%d echoes)',cal_echoes);
    first_signal = bipolarCalibrationCorrect( ...
        flat,spatial_size,cal_echoes,index,initial_coeff);
    [first_water,first_fat] = fit_IDEAL(first_signal,te(1:cal_echoes),f0,r20,cal_opts);


    clear first_signal
    first_fraction = abs(first_water)./(abs(first_water)+abs(first_fat)+eps);
    preliminary = base_mask & isfinite(first_fraction(:)) & ...
        first_fraction(:)>=opts.bipolar_calibration_preliminary_threshold;
    intercept_search_used = use_multiple_intercepts;
    minimum_water = max(cfg.min_mask_voxels, ...
        ceil(cfg.fallback_water_fraction*nnz(base_mask)));
    if ~use_multiple_intercepts && nnz(preliminary)<minimum_water && ...
            isempty(opts.bipolar_phase0)
        % A large true intercept can leave almost no apparent water under the
        % zero-intercept bootstrap. Score a few intercepts with a short IDEAL
        % fit on a spatially spread sample, then repeat the first pass.
        idealProgress(opts,true,'Bipolar calibration: searching phase intercept');
        initial_coeff(2) = bipolarCalibrationIntercept( ...
            flat,te,f_fat,f0,r20,index,base_mask,initial_coeff(1), ...
            cal_echoes,opts.bipolar_calibration_iterations,cal_opts,false);
        intercept_search_used = true;
        idealProgress(opts,true,'Bipolar calibration: repeating the first IDEAL pass');
        cal_opts.progress_label = 'Bipolar calibration / repeated first pass';
        first_signal = bipolarCalibrationCorrect( ...
            flat,spatial_size,cal_echoes,index,initial_coeff);
        [first_water,first_fat] = fit_IDEAL(first_signal,te(1:cal_echoes),f0,r20,cal_opts);


        clear first_signal
        first_fraction = abs(first_water)./(abs(first_water)+abs(first_fat)+eps);
        preliminary = base_mask & isfinite(first_fraction(:)) & ...
            first_fraction(:)>=opts.bipolar_calibration_preliminary_threshold;
    end
    if nnz(preliminary) < cfg.min_mask_voxels
        if use_multiple_intercepts
            continue
        end
        error('fit_IDEAL:BipolarCalibrationWater', ...
            ['The first calibration fit found fewer than %d water-rich voxels. ', ...
             'Check the field seed, fat spectrum, or opts.bipolar_phase0.'],cfg.min_mask_voxels);
    end
    readout_positions = unique(index(preliminary));
    enough_coverage = bipolarReadoutCoverage(readout_positions, ...
        spatial_size(opts.bipolar_readout_dim),cfg);
    if enough_coverage
        idealProgress(opts,true,'Bipolar calibration: refining the readout phase');
        shared_refined = bipolarInitialPhase( ...
            flat,te,frequency,preliminary,index,opts);
    else
        shared_refined = initial_coeff;
    end
    if ~all(isfinite(shared_refined))
        shared_refined = initial_coeff;
    end
    refined_coeff = shared_refined;
    borrowed = false;
    if opts.bipolar_per_slice
        nx = spatial_size(1);
        ny = spatial_size(2);
        nz = spatial_size(3);
        slice_voxels = nx*ny;
        local_index = bipolarReadoutIndex([nx ny],opts.bipolar_readout_dim);
        local_coeff = nan(nz,2);
        reliable = false(nz,1);
        for slice = 1:nz
            range = (slice-1)*slice_voxels+(1:slice_voxels);
            local_mask = reshape(preliminary(range),[nx ny]);
            reliable(slice) = bipolarSliceReliable(local_mask,opts.bipolar_readout_dim,cfg);
            if reliable(slice)
                local_coeff(slice,:) = bipolarInitialPhase( ...
                    flat(range,:),te,frequency(range), ...
                    preliminary(range),local_index,opts);

                if opts.bipolar_shared_slope && all(isfinite(local_coeff(slice,:)))
                    local_coeff(slice,2) = bipolarChooseIntercept( ...
                        flat(range,:),te,frequency(range),decay(range), ...
                        local_index,preliminary(range),local_coeff(slice,:), ...
                        cal_echoes,cal_opts);
                end
            end
        end
        anchors = find(reliable & all(isfinite(local_coeff),2));
        borrowed = true(nz,1);
        if ~isempty(anchors)
            borrowed(anchors) = false;
            if numel(anchors)==1
                refined_coeff = repmat(local_coeff(anchors,:),nz,1);
            else
                target = (1:nz).';
                refined_coeff = zeros(nz,2);
                refined_coeff(:,1) = interp1(anchors,local_coeff(anchors,1), ...
                    target,'linear','extrap');
                if opts.bipolar_shared_slope
                    unwrapped_intercept = unwrap(2*local_coeff(anchors,2))/2;
                else
                    unwrapped_intercept = unwrap(4*local_coeff(anchors,2))/4;
                end
                refined_coeff(:,2) = interp1(anchors,unwrapped_intercept, ...
                    target,'linear','extrap');
                refined_coeff(target<anchors(1),:) = ...
                    repmat([local_coeff(anchors(1),1), ...
                    unwrapped_intercept(1)],nnz(target<anchors(1)),1);
                refined_coeff(target>anchors(end),:) = ...
                    repmat([local_coeff(anchors(end),1), ...
                    unwrapped_intercept(end)],nnz(target>anchors(end)),1);
            end
        else
            refined_coeff = repmat(shared_refined,nz,1);
        end
    end
    clear first_signal first_water first_fat first_fraction
    idealProgress(opts,true, ...
        'Bipolar calibration: second IDEAL pass (%d echoes)',cal_echoes);
    cal_opts.progress_label = 'Bipolar calibration / second IDEAL pass';
    second_signal = bipolarCalibrationCorrect( ...
        flat,spatial_size,cal_echoes,index,refined_coeff);
    [second_water,second_fat] = fit_IDEAL(second_signal,te(1:cal_echoes),f0,r20,cal_opts);


    clear second_signal
    second_fraction = abs(second_water)./(abs(second_water)+abs(second_fat)+eps);
    mask = base_mask & isfinite(second_fraction(:)) & ...
        second_fraction(:)>=opts.bipolar_calibration_water_threshold;
    if nnz(mask) < cfg.min_mask_voxels
        if use_multiple_intercepts
            continue
        end
        error('fit_IDEAL:BipolarCalibrationWater', ...
            ['The refined calibration fit found fewer than %d water-rich voxels. ', ...
             'Check the field seed, fat spectrum, or water threshold.'],cfg.min_mask_voxels);
    end
    mask = reshape(mask,spatial_size);
    idealProgress(opts,true, ...
        'Bipolar calibration: selected %d water-rich voxels',nnz(mask));
    info = struct('mask',mask,'mask_voxels',nnz(mask), ...
        'initial_slope_rad_per_voxel',initial_coeff(1), ...
        'initial_intercept_rad',initial_coeff(2), ...
        'intercept_search_used',intercept_search_used, ...
        'refined_slope_rad_per_voxel',refined_coeff(:,1), ...
        'refined_intercept_rad',refined_coeff(:,2), ...
        'shared_refined_slope_rad_per_voxel',shared_refined(1), ...
        'shared_refined_intercept_rad',shared_refined(2), ...
        'refined_borrowed_slices',borrowed, ...
        'preliminary_mask_voxels',nnz(preliminary), ...
        'initial_slice_slopes',slice_slopes, ...
        'initial_slice_pairs',slice_pairs, ...
        'echoes',cal_echoes, ...
        'preliminary_water_threshold', ...
            opts.bipolar_calibration_preliminary_threshold, ...
        'water_threshold',opts.bipolar_calibration_water_threshold);
    choices{end+1} = info;
end
if isempty(choices)
    error('fit_IDEAL:BipolarCalibrationWater', ...
        'No intercept candidate passed both calibration water thresholds.');
end

function corrected = bipolarCalibrationCorrect(flat,spatial_size,numte,index,coeff)
% Remove the alternating phase using one ramp for the volume or one per slice.
numvox = prod(spatial_size);
readout = double(index)-(max(index)+1)/2;
if size(coeff,1)==1
    phase = coeff(1)*readout+coeff(2);
else
    slice_voxels = prod(spatial_size(1:2));
    phase = zeros(numvox,1);
    for slice = 1:spatial_size(3)
        range = (slice-1)*slice_voxels+(1:slice_voxels);
        phase(range) = coeff(slice,1)*readout(range)+coeff(slice,2);
    end
end
unit = cast(exp(-1i*phase),'like',flat);
corrected = flat(:,1:numte);
for echo = 1:numte
    if mod(echo,2)==1
        corrected(:,echo) = flat(:,echo).*unit;
    else
        corrected(:,echo) = flat(:,echo).*conj(unit);
    end
end
corrected = reshape(corrected,[spatial_size numte]);

function ranked = bipolarCalibrationIntercept( ...
    flat,te,f_fat,f0,r20,index,mask,slope,numte,max_iter,opts,return_ranked)
% The shared-slope fit needs a ranked list. The fallback needs one winner.
% The fixed-field linear profile can choose a fat-biased intercept.
% A sampled nonlinear IDEAL fit accounts for field adjustment instead.
cfg = idealAlgorithmSettings();
all_index = find(mask);
if return_ranked
    nGrid = cfg.shared_grid_points;
else
    nGrid = cfg.fallback_grid_points;
end
count = min(numel(all_index),cfg.intercept_sample_size);
sample = all_index(round(linspace(1,numel(all_index),count)));
signal = flat(sample,1:numte);
frequency = f0(sample);
decay = r20(sample);
readout = double(index(sample))-(max(index)+1)/2;
parity = (-1).^(0:numte-1);
energy = sum(abs(double(signal)).^2,2);
search_opts = opts;
search_opts.max_iter = max_iter;
search_opts.use_gpu = false;
search_opts.show_progress = false;
grid = linspace(-pi/2,pi/2,nGrid);
scores = inf(size(grid));
for j = 1:numel(grid)
    phase = slope*readout+grid(j);
    corrected = double(signal).*exp(-1i*phase*parity);
    [~,~,~,~,model] = fit_IDEAL(reshape(corrected,[count 1 numte]), ...
        te(1:numte),frequency,decay,search_opts);
    residual = corrected-reshape(model,[count numte]);
    scores(j) = mean(sum(abs(residual).^2,2)./max(energy,eps));
end

[~,order] = sort(scores);
ranked = grid(order(isfinite(scores(order))));
if ~return_ranked
    if isempty(ranked)
        ranked = 0;
    end
    ranked = ranked(1);
    return
end
% The two endpoints represent the same intercept modulo pi.
ranked(ranked==pi/2) = -pi/2;
ranked = unique(ranked,'stable');

function [slope,pairs] = bipolarLocalSlope( ...
    signal,te,f0,mask,spatial_size,opts,lag)
% Adjacent readout differences cancel tissue-dependent constant phase.
cfg = idealAlgorithmSettings();
if nargin<7
    lag = 1;
end
numvox = prod(spatial_size);
index = bipolarReadoutIndex(spatial_size,opts.bipolar_readout_dim);
stride = lag*prod(spatial_size(1:opts.bipolar_readout_dim-1));
j = opts.bipolar_echo_index;
parity = (-1)^(j-1);
delta_te = 2*te(j)-te(j-1)-te(j+1);
ratio = double(signal(:,j)).^2 .* ...
    conj(double(signal(:,j-1)).*double(signal(:,j+1)));
ratio = ratio.*exp(-1i*2*pi*double(f0(:))*delta_te);
weight = double(min(abs(signal(:,[j-1 j j+1])),[],2));
valid = mask(:) & isfinite(ratio) & abs(ratio)>0 & ...
    isfinite(weight) & weight>0;
unit = ratio./max(abs(ratio),eps);
left = (1:numvox-stride).';
right = left+stride;
good = index(left)<=spatial_size(opts.bipolar_readout_dim)-lag & ...
    valid(left) & valid(right);
pairs = nnz(good);
slope = nan;
if pairs < cfg.min_pairs
    return
end
left = left(good); right = right(good);
delta = angle(unit(right).*conj(unit(left)))/(4*parity*lag);
delta = delta(isfinite(delta));
if numel(delta) < cfg.min_pairs
    return
end
slope = min(max(median(delta),-opts.bipolar_max_slope), ...
    opts.bipolar_max_slope);

function intercept = bipolarChooseIntercept(flat,te,f0,r2,index,mask,coeff,numte,opts)
% Resolve the two triplet branches modulo pi using short fixed-R2* fits.
pool = find(mask);
cfg = idealAlgorithmSettings();
sample_count = min(cfg.branch_sample_size,numel(pool));
sample = pool(round(linspace(1,numel(pool),sample_count)));
x = double(index(sample))-(max(index)+1)/2;
sampled_signal = double(flat(sample,1:numte));
energy = max(sum(abs(sampled_signal).^2,2),eps);
opts.use_gpu = false;
opts.show_progress = false;
opts.max_iter = min(opts.max_iter,cfg.branch_iterations);
intercept = coeff(2);
best_score = inf;
for candidate = [coeff(2), coeff(2)+pi/2]
    corrected_signal = sampled_signal.*exp(-1i*(coeff(1)*x+candidate)*((-1).^(0:numte-1)));
    [~,~,~,~,model] = fit_IDEAL(reshape(corrected_signal,[sample_count 1 numte]), ...
        te(1:numte),f0(sample),r2(sample),opts);
    score = mean(sum(abs(corrected_signal-reshape(model,sample_count,numte)).^2,2)./energy);
    if isfinite(score) && score < best_score
        best_score = score;
        intercept = candidate;
    end
end
intercept = angle(exp(2i*intercept))/2;


% ─── Bipolar fitting ─────────────────────────────────────────────────────────

function [water,fat,freq,iter,model,R2s_fit,info,ill_conditioned] = fitBipolar( ...
    raw,te,f_fat,f0,r20,max_iter,opts,matrix_size)
% A single spatial ramp is shared by all voxels. Estimate it before the
% GPU wrapper divides voxels into chunks, then alternate with IDEAL fits.
cfg = idealAlgorithmSettings();
raw = gather(raw);
f0 = gather(f0);
r20 = gather(r20);
spatial_size = idealSpatialSize(matrix_size);
numte = matrix_size(end);
numvox = prod(spatial_size);
dim = opts.bipolar_readout_dim;
readout_index = bipolarReadoutIndex(spatial_size,dim);
signal_flat = reshape(raw,[numvox numte]);
strength = zeros(numvox,1,class(raw));
for echo = 1:numte
    strength = max(strength,abs(signal_flat(:,echo)));
end
if isempty(opts.bipolar_mask)
    fit_mask = bipolarSignalMask(strength);
else
    fit_mask = logical(gather(opts.bipolar_mask(:)));
end
fit_mask = fit_mask & isfinite(strength) & strength > 0;
inner_opts = opts;
inner_opts.fit_bipolar = false;
inner_opts.bipolar_mask = [];
plain_available = false;
compare_input_seed = false;
if ~isempty(opts.bipolar_phase0)
    idealProgress(opts,true,'Bipolar correction: using supplied phase seed');
    coeff = double(opts.bipolar_phase0(:).');
    fit_seed = f0;
else
    idealProgress(opts,true,'Bipolar correction: plain IDEAL seed fit');
    inner_opts.progress_label = 'Bipolar correction / plain IDEAL seed';
    [plain_w,plain_f,plain_freq,plain_iter,plain_model,plain_r2,~,plain_bad] = ...
        fit_IDEAL(raw,te,f0,r20,inner_opts);
    plain_available = true;
    profile_f0 = plain_freq;
    invalid_seed = ~isfinite(profile_f0);
    profile_f0(invalid_seed) = f0(invalid_seed);
    input_triplet = bipolarInitialPhase( ...
        signal_flat,te,f0,fit_mask,readout_index,opts);
    idealProgress(opts,true,'Bipolar correction: phase-profile search');
    input_coeff = bipolarProfileInitial( ...
        signal_flat,te,f0,r20,f_fat,opts.fat_amplitudes, ...
        fit_mask,readout_index,opts,input_triplet);
    triplet_seed = bipolarInitialPhase( ...
        signal_flat,te,profile_f0,fit_mask,readout_index,opts);
    coeff = bipolarProfileInitial( ...
        signal_flat,te,profile_f0,r20,f_fat,opts.fat_amplitudes, ...
        fit_mask,readout_index,opts,triplet_seed);
    fit_seed = profile_f0;
    compare_input_seed = true;
    ill_conditioned = plain_bad;
end
coeff(1) = min(max(coeff(1),-opts.bipolar_max_slope),opts.bipolar_max_slope);
if plain_available && all(coeff == 0)
    water = plain_w; fat = plain_f; freq = plain_freq;
    iter = plain_iter; model_corrected = plain_model; R2s_fit = plain_r2;
    fit_seed = f0;
else
    idealProgress(opts,true,'Bipolar correction: fitting corrected echoes');
    inner_opts.progress_label = 'Bipolar correction / corrected IDEAL fit';
    [corrected,~] = bipolarPhaseApply(raw,coeff,readout_index,dim,-1);
    [water,fat,freq,iter,model_corrected,R2s_fit,~,ill_conditioned] = fit_IDEAL(corrected,te,fit_seed,r20,inner_opts);

    clear corrected
end
[model,phase_vector] = bipolarPhaseApply( ...
    model_corrected,coeff,readout_index,dim,+1);
best_sse = bipolarMaskedSSE(raw,model,fit_mask);
if any(coeff ~= 0)
    if ~plain_available
        idealProgress(opts,true,'Bipolar correction: plain IDEAL comparison fit');
        inner_opts.progress_label = 'Bipolar correction / comparison fit';
        [plain_w,plain_f,plain_freq,plain_iter,plain_model,plain_r2,~,plain_bad] = ...
            fit_IDEAL(raw,te,f0,r20,inner_opts);
    end
    plain_sse = bipolarMaskedSSE(raw,plain_model,fit_mask);
    if isfinite(plain_sse) && plain_sse <= best_sse
        coeff = [0 0];
        water = plain_w; fat = plain_f; freq = plain_freq;
        iter = plain_iter; model = plain_model;
        model_corrected = plain_model; R2s_fit = plain_r2;
        phase_vector = zeros(numvox,1);
        fit_seed = f0;
        best_sse = plain_sse;
        ill_conditioned = plain_bad;
    end
end
clear plain_w plain_f plain_freq plain_iter plain_model plain_r2 plain_bad
if compare_input_seed && any(input_coeff ~= 0)
    input_coeff(1) = min(max(input_coeff(1), ...
        -opts.bipolar_max_slope),opts.bipolar_max_slope);
    slope_difference = abs(input_coeff(1)-coeff(1)) * ...
        (max(readout_index)-min(readout_index));
    intercept_difference = abs(angle(exp(2i*(input_coeff(2)-coeff(2)))))/2;
    if slope_difference+intercept_difference > cfg.seed_difference_rad
        idealProgress(opts,true, ...
            'Bipolar correction: testing alternate phase seed');
        inner_opts.progress_label = 'Bipolar correction / alternate-seed fit';
        [input_signal,~] = bipolarPhaseApply( ...
            raw,input_coeff,readout_index,dim,-1);
        [input_water, input_fat, input_freq, input_iter, ...
            input_corrected_model, input_R2s, ~, input_ill_conditioned] = ...
            fit_IDEAL(input_signal,te,f0,r20,inner_opts);

        clear input_signal
        [input_model,input_phase] = bipolarPhaseApply( ...
            input_corrected_model,input_coeff,readout_index,dim,+1);
        input_sse = bipolarMaskedSSE(raw,input_model,fit_mask);
        if isfinite(input_sse) && input_sse < best_sse
            coeff = input_coeff;
            water = input_water;
            fat = input_fat;
            freq = input_freq;
            iter = input_iter;
            model = input_model;
            model_corrected = input_corrected_model;
            R2s_fit = input_R2s;
            phase_vector = input_phase;
            fit_seed = f0;
            best_sse = input_sse;
            ill_conditioned = input_ill_conditioned;
        end
        clear input_water input_fat input_freq input_iter input_corrected_model
        clear input_R2s input_model input_phase input_ill_conditioned
    end
end
accepted_updates = 0;
for outer = 1:opts.bipolar_outer_iterations
    idealProgress(opts,true,'Bipolar correction: phase update %d/%d', ...
        outer,opts.bipolar_outer_iterations);
    proposal = bipolarPhaseUpdate( ...
        raw,model_corrected,readout_index,fit_mask,dim,opts.bipolar_max_slope,coeff);
    delta = proposal-coeff;
    delta(2) = angle(exp(1i*delta(2)));
    if abs(delta(1)) < cfg.slope_tolerance && abs(delta(2)) < cfg.intercept_tolerance
        break
    end
    improved = false;
    for fraction = cfg.phase_step_fractions
        idealProgress(opts,true, ...
            'Bipolar correction: testing phase step %.3g',fraction);
        inner_opts.progress_label = sprintf( ...
            'Bipolar correction / phase step %.3g',fraction);
        trial = coeff+fraction*delta;
        trial(1) = min(max(trial(1),-opts.bipolar_max_slope),opts.bipolar_max_slope);
        [trial_signal,~] = bipolarPhaseApply(raw,trial,readout_index,dim,-1);
        % Score the proposed phase update in the original echo domain.
        [trial_water, trial_fat, trial_freq, trial_iter, ...
            trial_corrected_model, trial_R2s, ~, trial_ill_conditioned] = ...
            fit_IDEAL(trial_signal,te,fit_seed,r20,inner_opts);

        clear trial_signal
        [trial_model,trial_phase] = bipolarPhaseApply( ...
            trial_corrected_model,trial,readout_index,dim,+1);
        trial_sse = bipolarMaskedSSE(raw,trial_model,fit_mask);
        if isfinite(trial_sse) && trial_sse < best_sse
            coeff = trial;
            water = trial_water;
            fat = trial_fat;
            freq = trial_freq;
            iter = trial_iter;
            model = trial_model;
            model_corrected = trial_corrected_model;
            R2s_fit = trial_R2s;
            phase_vector = trial_phase;
            best_sse = trial_sse;
            accepted_updates = accepted_updates+1;
            improved = true;
            ill_conditioned = trial_ill_conditioned;
            clear trial_water trial_fat trial_freq trial_iter trial_corrected_model
            clear trial_R2s trial_model trial_phase trial_ill_conditioned
            break
        end
        clear trial_water trial_fat trial_freq trial_iter trial_corrected_model
        clear trial_R2s trial_model trial_phase trial_ill_conditioned
    end
    if ~improved
        break
    end
end
info = struct('slope_rad_per_voxel',coeff(1), ...
    'intercept_rad',coeff(2), ...
    'readout_dim',dim, ...
    'phase_map',reshape(phase_vector,spatial_size), ...
    'accepted_updates',accepted_updates, ...
    'masked_signal_sse',best_sse, ...
    'mask_voxels',nnz(fit_mask));

function [water,fat,freq,iter,model,R2s_fit,info,ill_conditioned] = fitBipolarPerSlice( ...
    raw,te,f_fat,f0,r20,max_iter,opts,matrix_size)
% The 3D readout uses one gradient waveform. Fit one readout slope for the
% volume; only the residual odd/even phase offset may vary by slice.
cfg = idealAlgorithmSettings();
if ~opts.bipolar_shared_slope
    [water,fat,freq,iter,model,R2s_fit,info,ill_conditioned] = ...
        fitBipolarIndependentSlices( ...
        raw,te,f_fat,f0,r20,max_iter,opts,matrix_size);
    return
end
raw = gather(raw);
f0 = gather(f0);
r20 = gather(r20);
nx = matrix_size(1); ny = matrix_size(2);
nz = matrix_size(3); numte = matrix_size(4);
[water,fat,freq,iter,model,R2s_fit,shared,ill_conditioned] = fitBipolar( ...
    raw,te,f_fat,f0,r20,max_iter,opts,matrix_size);
if isempty(opts.bipolar_mask)
    mask = false(nx,ny,nz);
    for slice = 1:nz
        strength = max(abs(raw(:,:,slice,:)),[],4);
        mask(:,:,slice) = bipolarSignalMask(strength);
    end
else
    mask = logical(reshape(gather(opts.bipolar_mask),[nx ny nz]));
end
reliable = false(nz,1);
mask_voxels = zeros(nz,1);
masked_signal_sse = zeros(nz,1);
for slice = 1:nz
    local_mask = mask(:,:,slice);
    [reliable(slice),mask_voxels(slice)] = ...
        bipolarSliceReliable(local_mask,opts.bipolar_readout_dim,cfg);
    masked_signal_sse(slice) = bipolarMaskedSSE( ...
        raw(:,:,slice,:),model(:,:,slice,:),local_mask);
end
slope = shared.slope_rad_per_voxel;
intercept = repmat(shared.intercept_rad,nz,1);
phase_map = shared.phase_map;
accepted_updates = zeros(nz,1);
inner_opts = opts;
inner_opts.fit_bipolar = false;
inner_opts.bipolar_per_slice = false;
inner_opts.bipolar_mask = [];
for outer = 1:opts.bipolar_outer_iterations
    idealProgress(opts,true, ...
        'Bipolar correction: slice-offset update %d/%d', ...
        outer,opts.bipolar_outer_iterations);
    delta = nan(nz,1);
    for slice = find(reliable).'
        cross = raw(:,:,slice,:).*conj(model(:,:,slice,:));
        odd = sum(cross(:,:,:,1:2:end),4);
        even = sum(cross(:,:,:,2:2:end),4);
        correlation = double(odd+conj(even));
        local_mask = mask(:,:,slice) & isfinite(correlation);
        value = sum(correlation(local_mask));
        if nnz(local_mask) >= cfg.min_mask_voxels && isfinite(value) && abs(value)>0
            delta(slice) = angle(value);
        else
            reliable(slice) = false;
        end
    end
    anchors = find(reliable & isfinite(delta));
    if isempty(anchors)
        break
    end
    if numel(anchors)==1
        delta_fill = repmat(delta(anchors),nz,1);
    else
        target = (1:nz).';
        unwrapped = unwrap(delta(anchors));
        delta_fill = interp1(anchors,unwrapped,target,'linear','extrap');
        delta_fill(target<anchors(1)) = unwrapped(1);
        delta_fill(target>anchors(end)) = unwrapped(end);
    end
    if max(abs(delta_fill)) < cfg.intercept_tolerance
        break
    end
    trial_phase = phase_map+reshape(delta_fill,[1 1 nz]);
    phase_factor = cast(exp(1i*trial_phase),'like',raw);
    corrected = raw;
    for echo = 1:numte
        if mod(echo,2)==1
            corrected(:,:,:,echo) = raw(:,:,:,echo).*conj(phase_factor);
        else
            corrected(:,:,:,echo) = raw(:,:,:,echo).*phase_factor;
        end
    end
    inner_opts.progress_label = sprintf( ...
        'Bipolar correction / slice-offset fit %d/%d', ...
        outer,opts.bipolar_outer_iterations);
    % Fit the corrected echoes, then restore their phase before scoring each slice.
    [trial_water, trial_fat, trial_freq, trial_iter, ...
        trial_corrected_model, trial_R2s, ~, trial_ill_conditioned] = ...
        fit_IDEAL(corrected,te,f0,r20,inner_opts);

    clear corrected
    trial_model = trial_corrected_model;
    for echo = 1:numte
        if mod(echo,2)==1
            trial_model(:,:,:,echo) = trial_corrected_model(:,:,:,echo).*phase_factor;
        else
            trial_model(:,:,:,echo) = trial_corrected_model(:,:,:,echo).*conj(phase_factor);
        end
    end
    clear trial_corrected_model phase_factor
    any_accepted = false;
    for slice = 1:nz
        trial_sse = bipolarMaskedSSE( ...
            raw(:,:,slice,:),trial_model(:,:,slice,:),mask(:,:,slice));
        if isfinite(trial_sse) && trial_sse<masked_signal_sse(slice)
            water(:,:,slice) = trial_water(:,:,slice);
            fat(:,:,slice) = trial_fat(:,:,slice);
            freq(:,:,slice) = trial_freq(:,:,slice);
            R2s_fit(:,:,slice) = trial_R2s(:,:,slice);
            model(:,:,slice,:) = trial_model(:,:,slice,:);
            phase_map(:,:,slice) = trial_phase(:,:,slice);
            intercept(slice) = intercept(slice)+delta_fill(slice);
            masked_signal_sse(slice) = trial_sse;
            accepted_updates(slice) = accepted_updates(slice)+1;
            ill_conditioned(:,:,slice) = trial_ill_conditioned(:,:,slice);
            any_accepted = true;
        end
    end
    iter = max(iter,trial_iter);
    clear trial_water trial_fat trial_freq trial_R2s trial_model
    clear trial_phase trial_ill_conditioned
    if ~any_accepted
        break
    end
end
info = struct('slope_rad_per_voxel',repmat(slope,nz,1), ...
    'shared_slope_rad_per_voxel',slope, ...
    'intercept_rad',intercept, ...
    'readout_dim',opts.bipolar_readout_dim,'slice_dim',3, ...
    'phase_map',phase_map,'accepted_updates',accepted_updates, ...
    'masked_signal_sse',masked_signal_sse, ...
    'mask_voxels',mask_voxels, ...
    'borrowed_slices',~reliable);

function [water,fat,freq,iter,model,R2s_fit,info,ill_conditioned] = fitBipolarIndependentSlices( ...
    raw,te,f_fat,f0,r20,max_iter,opts,matrix_size)
% Independent slice ramps account for the small through-plane drift seen
% in bipolar acquisitions while keeping each ramp linear in readout.
cfg = idealAlgorithmSettings();
raw = gather(raw);
f0 = gather(f0);
r20 = gather(r20);
spatial_size = matrix_size(1:3);
nx = spatial_size(1); ny = spatial_size(2); nz = spatial_size(3);
numte = matrix_size(4);
f0 = reshape(f0,spatial_size);
r20 = reshape(r20,spatial_size);
if ~isempty(opts.bipolar_mask)
    mask = reshape(gather(opts.bipolar_mask),spatial_size);
end
reliable = true(nz,1);
calibration_counts = zeros(nz,1);
for slice = 1:nz
    if ~isempty(opts.bipolar_mask)
        slice_mask = mask(:,:,slice);
    else
        slice_strength = max(abs(raw(:,:,slice,:)),[],4);
        slice_mask = bipolarSignalMask(slice_strength);
    end
    [reliable(slice),calibration_counts(slice)] = ...
        bipolarSliceReliable(slice_mask,opts.bipolar_readout_dim,cfg);
end
if ~any(reliable)
    [water,fat,freq,iter,model,R2s_fit,shared,ill_conditioned] = fitBipolar( ...
        raw,te,f_fat,f0,r20,max_iter,opts,matrix_size);
    slice_sse = zeros(nz,1);
    for slice = 1:nz
        slice_signal = reshape(raw(:,:,slice,:),[nx ny 1 numte]);
        slice_model = reshape(model(:,:,slice,:),[nx ny 1 numte]);
        if ~isempty(opts.bipolar_mask)
            slice_mask = mask(:,:,slice);
        else
            slice_strength = max(abs(slice_signal),[],4);
            slice_mask = bipolarSignalMask(slice_strength);
        end
        slice_sse(slice) = bipolarMaskedSSE( ...
            slice_signal,slice_model,slice_mask);
    end
    info = struct('slope_rad_per_voxel', ...
        repmat(shared.slope_rad_per_voxel,nz,1), ...
        'intercept_rad',repmat(shared.intercept_rad,nz,1), ...
        'readout_dim',opts.bipolar_readout_dim,'slice_dim',3, ...
        'phase_map',shared.phase_map, ...
        'accepted_updates',repmat(shared.accepted_updates,nz,1), ...
        'masked_signal_sse',slice_sse, ...
        'mask_voxels',calibration_counts, ...
        'borrowed_slices',true(nz,1));
    return
end
precision = class(raw);
water = complex(zeros(spatial_size,precision));
fat = complex(zeros(spatial_size,precision));
freq = zeros(spatial_size,precision);
R2s_fit = zeros(spatial_size,precision);
model = complex(zeros(matrix_size,precision));
phase_map = zeros(spatial_size);
slope = zeros(nz,1); intercept = zeros(nz,1);
accepted_updates = zeros(nz,1);
masked_signal_sse = zeros(nz,1);
mask_voxels = zeros(nz,1);
ill_conditioned = false(spatial_size);
iter = 0;
slice_opts = opts;
slice_opts.bipolar_per_slice = false;
for slice = 1:nz
    if ~reliable(slice)
        continue
    end
    if ~isempty(opts.bipolar_mask)
        slice_opts.bipolar_mask = mask(:,:,slice);
    end
    slice_opts.progress_label = sprintf( ...
        'Bipolar correction / slice %d/%d',slice,nz);
    idealProgress(opts,true,'%s',slice_opts.progress_label);
    slice_signal = reshape(raw(:,:,slice,:),[nx ny 1 numte]);
    % Estimate a separate ramp for each reliable slice.
    [slice_water, slice_fat, slice_freq, slice_iter, ...
        slice_fit_model, slice_R2s, slice_info, slice_ill_conditioned] = ...
        fit_IDEAL(slice_signal,te,f0(:,:,slice),r20(:,:,slice),slice_opts);


    water(:,:,slice) = reshape(slice_water,[nx ny]);
    fat(:,:,slice) = reshape(slice_fat,[nx ny]);
    freq(:,:,slice) = reshape(slice_freq,[nx ny]);
    R2s_fit(:,:,slice) = reshape(slice_R2s,[nx ny]);
    model(:,:,slice,:) = reshape(slice_fit_model,[nx ny 1 numte]);
    phase_map(:,:,slice) = reshape(slice_info.phase_map,[nx ny]);
    slope(slice) = slice_info.slope_rad_per_voxel;
    intercept(slice) = slice_info.intercept_rad;
    accepted_updates(slice) = slice_info.accepted_updates;
    masked_signal_sse(slice) = slice_info.masked_signal_sse;
    mask_voxels(slice) = slice_info.mask_voxels;
    ill_conditioned(:,:,slice) = reshape(slice_ill_conditioned,[nx ny]);
    iter = max(iter,slice_iter);
end
if any(~reliable)
    anchors = find(reliable);
    if numel(anchors) == 1
        slope_fill = repmat(slope(anchors),nz,1);
        intercept_fill = repmat(intercept(anchors),nz,1);
    else
        target = (1:nz).';
        slope_fill = interp1(anchors,slope(anchors),target,'linear','extrap');
        unwrapped_intercept = unwrap(2*intercept(anchors))/2;
        intercept_fill = interp1(anchors,unwrapped_intercept, ...
            target,'linear','extrap');
        slope_fill(target < anchors(1)) = slope(anchors(1));
        slope_fill(target > anchors(end)) = slope(anchors(end));
        intercept_fill(target < anchors(1)) = unwrapped_intercept(1);
        intercept_fill(target > anchors(end)) = unwrapped_intercept(end);
    end
    index = bipolarReadoutIndex([nx ny],opts.bipolar_readout_dim);
    inner_opts = opts;
    inner_opts.fit_bipolar = false;
    inner_opts.bipolar_per_slice = false;
    inner_opts.bipolar_mask = [];
    for slice = find(~reliable).'
        inner_opts.progress_label = sprintf( ...
            'Bipolar correction / borrowed slice %d/%d',slice,nz);
        idealProgress(opts,true,'%s',inner_opts.progress_label);
        coeff = [slope_fill(slice),intercept_fill(slice)];
        slice_signal = reshape(raw(:,:,slice,:),[nx ny 1 numte]);
        [corrected,~] = bipolarPhaseApply( ...
            slice_signal,coeff,index,opts.bipolar_readout_dim,-1);
        % Refit the slice using the borrowed phase ramp.
        [slice_water, slice_fat, slice_freq, slice_iter, ...
            slice_fit_model, slice_R2s, ~, slice_ill_conditioned] = ...
            fit_IDEAL(corrected,te,f0(:,:,slice),r20(:,:,slice),inner_opts);


        [raw_model,phase] = bipolarPhaseApply( ...
            slice_fit_model,coeff,index,opts.bipolar_readout_dim,+1);
        water(:,:,slice) = reshape(slice_water,[nx ny]);
        fat(:,:,slice) = reshape(slice_fat,[nx ny]);
        freq(:,:,slice) = reshape(slice_freq,[nx ny]);
        R2s_fit(:,:,slice) = reshape(slice_R2s,[nx ny]);
        model(:,:,slice,:) = reshape(raw_model,[nx ny 1 numte]);
        phase_map(:,:,slice) = reshape(phase,[nx ny]);
        slope(slice) = coeff(1); intercept(slice) = coeff(2);
        ill_conditioned(:,:,slice) = reshape(slice_ill_conditioned,[nx ny]);
        if ~isempty(opts.bipolar_mask)
            slice_mask = mask(:,:,slice);
        else
            slice_strength = max(abs(slice_signal),[],4);
            % Borrowed slices report SSE using the uncapped peak as the reference.
            slice_mask = slice_strength > cfg.mask_fraction*max(slice_strength(:));
        end
        masked_signal_sse(slice) = bipolarMaskedSSE( ...
            slice_signal,raw_model,slice_mask);
        mask_voxels(slice) = calibration_counts(slice);
        iter = max(iter,slice_iter);
    end
end
info = struct('slope_rad_per_voxel',slope, ...
    'intercept_rad',intercept,'readout_dim',opts.bipolar_readout_dim, ...
    'slice_dim',3,'phase_map',phase_map, ...
    'accepted_updates',accepted_updates, ...
    'masked_signal_sse',masked_signal_sse, ...
    'mask_voxels',mask_voxels, ...
    'borrowed_slices',~reliable);

function [water,fat,freq,iter,model,R2s_fit,info,ill_conditioned] = ...
    fitBipolarSharedCandidates(raw,te,f_fat,f0,r20,max_iter,opts,matrix_size,cal)
% Keep one shared slope and test an alternative intercept on each slice.

cfg = idealAlgorithmSettings();
raw = gather(raw);
f0 = gather(f0);
r20 = gather(r20);
spatial = matrix_size(1:3);
nz = spatial(3);
numte = matrix_size(4);
index = bipolarReadoutIndex(spatial,opts.bipolar_readout_dim);
flat = reshape(raw,[],numte);

% Fit the original echoes with the calibration mask to get alternative intercepts.
[~,~,~,direct_iter,~,~,direct_info] = fitBipolarPerSlice( ...
    raw,te,f_fat,f0,r20,max_iter,opts,matrix_size);
direct_intercept = direct_info.intercept_rad(:);
clear direct_info

% Remove the calibration ramp first, then fit the remaining phase.
initial_slope = median(cal.refined_slope_rad_per_voxel( ...
    ~cal.refined_borrowed_slices));
seed = [repmat(initial_slope,nz,1), cal.refined_intercept_rad(:)];
corrected = bipolarCalibrationCorrect(flat,spatial,numte,index,seed);
opts.bipolar_phase0 = [0 0];

[water,fat,freq,iter,model,R2s_fit,info,ill_conditioned] = ...
    fitBipolarPerSlice(corrected,te,f_fat,f0,r20,max_iter,opts,matrix_size);
clear corrected

% Negating the coefficients restores the original echo phases.
model = bipolarCalibrationCorrect( ...
    reshape(model,[],numte),spatial,numte,index,-seed);
x = reshape(double(index)-(max(index)+1)/2,spatial);
info.phase_map = info.phase_map + ...
    (initial_slope.*x + reshape(seed(:,2),1,1,[]));

slope = info.shared_slope_rad_per_voxel + initial_slope;
info.shared_slope_rad_per_voxel = slope;
info.slope_rad_per_voxel = repmat(slope,nz,1);
info.intercept_rad = info.intercept_rad(:) + seed(:,2);

% Hold the shared slope fixed and refit with the direct-fit intercepts.
trial = [repmat(slope,nz,1), direct_intercept];
corrected = bipolarCalibrationCorrect(flat,spatial,numte,index,trial);

inner_opts = opts;
inner_opts.fit_bipolar = false;
inner_opts.bipolar_per_slice = false;
inner_opts.bipolar_calibrate = false;
inner_opts.bipolar_phase0 = [];
inner_opts.bipolar_mask = [];

[trial_water, trial_fat, trial_freq, trial_iter, ...
    trial_model, trial_R2s, ~, trial_ill_conditioned] = ...
    fit_IDEAL(corrected,te,f0,r20,inner_opts);
clear corrected

trial_model = bipolarCalibrationCorrect( ...
    reshape(trial_model,[],numte),spatial,numte,index,-trial);

iter = max([direct_iter,iter,trial_iter]);
info.used_f1a_intercept = false(nz,1);
info.f1a_sse_improvement_pct = nan(nz,1);
% Apply the improvement threshold to each slice independently.
sse_ratio_limit = 1 - cfg.intercept_improvement;
for k = 1:nz
    signal = double(raw(:,:,k,:));
    trial_sse = sum(abs(signal-double(trial_model(:,:,k,:))).^2,'all');
    current_sse = sum(abs(signal-double(model(:,:,k,:))).^2,'all');
    if isfinite(trial_sse) && isfinite(current_sse) && current_sse > 0
        info.f1a_sse_improvement_pct(k) = 100*(current_sse-trial_sse)/current_sse;
    end
    if isfinite(trial_sse) && isfinite(current_sse) && trial_sse < sse_ratio_limit*current_sse
        water(:,:,k) = trial_water(:,:,k);
        fat(:,:,k) = trial_fat(:,:,k);
        freq(:,:,k) = trial_freq(:,:,k);
        R2s_fit(:,:,k) = trial_R2s(:,:,k);
        ill_conditioned(:,:,k) = trial_ill_conditioned(:,:,k);
        model(:,:,k,:) = trial_model(:,:,k,:);
        info.intercept_rad(k) = direct_intercept(k);
        info.phase_map(:,:,k) = slope*x(:,:,k) + direct_intercept(k);
        info.used_f1a_intercept(k) = true;
    end

    info.masked_signal_sse(k) = bipolarMaskedSSE( ...
        raw(:,:,k,:),model(:,:,k,:),cal.mask(:,:,k));
end


% ─── Phase estimation ────────────────────────────────────────────────────────

function coeff = bipolarInitialPhase(signal,te,f0,mask,index,opts)
% The echo-neighbor ratio supplies a ramp seed. Remove the field phase
% curvature when TE is uneven; the subsequent joint fit uses all echoes.
cfg = idealAlgorithmSettings();
numte = size(signal,2);
j = opts.bipolar_echo_index;
parity = (-1)^(j-1);
delta_te = 2*te(j)-te(j-1)-te(j+1);
ratio = signal(:,j).^2.*conj(signal(:,j-1).*signal(:,j+1));
ratio = double(ratio).*exp(-1i*2*pi*double(f0(:))*delta_te);
weight = double(min(abs(signal(:,[j-1 j j+1])),[],2));
valid = mask & isfinite(weight) & weight>0 & isfinite(ratio);
count = max(index);
coeff = [0 0];
if nnz(valid) < cfg.min_phase_samples
    return
end
weight = min(weight,prctile(weight(valid),cfg.triplet_weight_pct));
unit = ratio./max(abs(ratio),eps);
sub = index(valid);
weighted_unit = double(weight(valid).*unit(valid));
line = complex( ...
    accumarray(sub,real(weighted_unit),[count 1],@sum,0), ...
    accumarray(sub,imag(weighted_unit),[count 1],@sum,0));
line_weight = accumarray(sub,weight(valid),[count 1],@sum,0);
good = line_weight>0 & abs(line)>0;
if nnz(good) < cfg.min_phase_samples
    return
end
readout = find(good)-(count+1)/2;
phase = unwrap(angle(line(good)))/(4*parity);
w = line_weight(good);
x_mean = sum(w.*readout)/sum(w);
phase_mean = sum(w.*phase)/sum(w);
denom = sum(w.*(readout-x_mean).^2);
if denom <= 0
    return
end
slope = sum(w.*(readout-x_mean).*(phase-phase_mean))/denom;
slope = min(max(slope,-opts.bipolar_max_slope),opts.bipolar_max_slope);
intercept = sum(w.*(phase-slope*readout))/sum(w);
coeff = [slope, angle(exp(1i*4*intercept))/4];

function coeff = bipolarProfileInitial( ...
    signal,te,f0,r20,f_fat,fat_amplitudes,mask,index,opts,triplet_seed)
% Score candidate ramps with the complete water/fat spectrum. The linear
% amplitude solve profiles out water and fat at each candidate, accounting
% for fat phase curvature under the supplied spectrum and frequency seed.
cfg = idealAlgorithmSettings();
strength = max(abs(signal),[],2);
valid = mask & isfinite(strength) & strength>0 & ...
    isfinite(f0(:)) & isfinite(r20(:)) & r20(:)>=0 & ...
    all(isfinite(signal),2);
coeff = triplet_seed;
if nnz(valid) < cfg.min_profile_voxels
    return
end
floor_strength = cfg.profile_floor*prctile(strength(valid),cfg.signal_percentile);
valid = valid & strength>=floor_strength;
all_index = find(valid);
if numel(all_index) < cfg.min_profile_voxels
    return
end
count = min(numel(all_index),opts.bipolar_init_voxels);
sample = all_index(round(linspace(1,numel(all_index),count)));
echoes = double(signal(sample,:));
freq = double(f0(sample));
r2 = double(r20(sample));
readout = double(index(sample))-(max(index)+1)/2;
energy = sum(abs(echoes).^2,2);

fat_basis = sum(fat_amplitudes(:).* ...
    exp(1i*2*pi*f_fat(:).*te(:).'),1).';
parity = (-1).^(0:numel(te)-1);
best_score = bipolarProfileScore( ...
    coeff,echoes,te,readout,parity,fat_basis,freq,r2,energy);
readout_span = max(readout)-min(readout);
slope_points = max(cfg.min_slope_points, ...
    ceil(cfg.slope_sampling_factor*opts.bipolar_max_slope*readout_span/pi)+1);
slopes = linspace(-opts.bipolar_max_slope,opts.bipolar_max_slope,slope_points);
intercepts = linspace(-pi/2,pi/2,cfg.profile_intercepts);
for a = slopes
    for b = intercepts
        trial_score = bipolarProfileScore( ...
            [a b],echoes,te,readout,parity,fat_basis,freq,r2,energy);
        if trial_score < best_score
            coeff = [a b];
            best_score = trial_score;
        end
    end
end
slope_step = 2*opts.bipolar_max_slope/(slope_points-1);
intercept_step = pi/(cfg.profile_intercepts-1);
half_intervals = (cfg.refinement_points-1)/2;
for refinement = 1:cfg.refinement_passes
    slopes = linspace(max(-opts.bipolar_max_slope,coeff(1)-slope_step), ...
        min(opts.bipolar_max_slope,coeff(1)+slope_step),cfg.refinement_points);
    intercepts = coeff(2)+linspace(-intercept_step,intercept_step,cfg.refinement_points);
    for a = slopes
        for b = intercepts
            trial_score = bipolarProfileScore( ...
                [a b],echoes,te,readout,parity,fat_basis,freq,r2,energy);
            if trial_score < best_score
                coeff = [a b];
                best_score = trial_score;
            end
        end
    end
    slope_step = slope_step/half_intervals;
    intercept_step = intercept_step/half_intervals;
end

function score = bipolarProfileScore( ...
    coeff,signal,te,readout,parity,fat_basis,freq,r2,energy)
% Compare ramps by the residual after fitting water and fat on the sampled voxels.
cfg = idealAlgorithmSettings();
phase = coeff(1)*readout+coeff(2);
corrected = (signal.*exp(-1i*phase*parity)).';
[~,~,~,~,~,~,sse] = r2LinearFit( ...
    corrected,te(:),fat_basis,freq(:).',r2(:).',cfg.profile_ridge);
score = mean(double(sse(:))./max(energy,eps));
if ~isfinite(score)
    score = inf;
end

function coeff = bipolarPhaseUpdate(raw,model,index,mask,dim,max_slope,current)
% Combine odd and even echoes with opposite polarity, then search for the best slope.
cfg = idealAlgorithmSettings();
numvox = numel(index);
numte = numel(raw)/numvox;
signal = reshape(raw,[numvox numte]);
model = reshape(model,[numvox numte]);
cross = signal.*conj(model);
correlation = sum(cross(:,1:2:end),2)+ ...
    conj(sum(cross(:,2:2:end),2));
correlation = double(correlation);
valid = mask & isfinite(correlation);
coeff = current;
if nnz(valid) < cfg.min_phase_samples
    return
end
count = max(index);
sub = index(valid);
value = double(correlation(valid));
by_readout = complex( ...
    accumarray(sub,real(value),[count 1],@sum,0), ...
    accumarray(sub,imag(value),[count 1],@sum,0));
readout = (1:count).'-(count+1)/2;
slopes = linspace(-max_slope,max_slope,cfg.phase_slope_points);
correlation_sum = by_readout.'*exp(-1i*readout*slopes);
[peak,j] = max(abs(correlation_sum));
if ~isfinite(peak) || peak == 0
    return
end
coeff = [slopes(j), angle(correlation_sum(j))];


% ─── Bipolar utilities ───────────────────────────────────────────────────────

function index = bipolarReadoutIndex(spatial_size,dim)
% Map each flattened voxel to its position along the readout axis.
count = prod(spatial_size);
stride = prod(spatial_size(1:dim-1));
index = mod(floor((0:count-1).'./stride),spatial_size(dim))+1;

function [output,phase] = bipolarPhaseApply(signal,coeff,index,dim,direction)
% Remove the phase for fitting or restore it to compare the model with measured echoes.
matrix_size = size(signal);
numte = matrix_size(end);
numvox = numel(index);
center = (max(index)+1)/2;
phase = coeff(1)*(double(index)-center)+coeff(2);
factor = cast(exp(1i*phase),'like',signal);
flat = reshape(signal,[numvox numte]);
result = flat;
for echo = 1:numte
    if mod(echo,2) == 1
        if direction > 0, multiplier = factor;
        else, multiplier = conj(factor); end
    else
        if direction > 0, multiplier = conj(factor);
        else, multiplier = factor; end
    end
    result(:,echo) = flat(:,echo).*multiplier;
end
output = reshape(result,matrix_size);

function sse = bipolarMaskedSSE(signal,model,mask)
% Sum squared residuals over the selected voxels and all echoes.
numvox = numel(mask);
numte = numel(signal)/numvox;
signal = reshape(signal,[numvox numte]);
model = reshape(model,[numvox numte]);
mask = logical(mask(:));
sse = 0;
for echo = 1:numte
    residual = signal(mask,echo)-model(mask,echo);
    sse = sse+double(sum(abs(residual).^2));
end

function [reliable,count] = bipolarSliceReliable(mask,dim,cfg)
% A dense but narrow mask can still leave the slope poorly constrained.
count = nnz(mask);
minimum = max(cfg.min_mask_voxels,ceil(cfg.min_slice_fraction*numel(mask)));
positions = find(any(mask,3-dim));  % For a 2-D slice, collapse the other axis.
reliable = count>=minimum && ...
    bipolarReadoutCoverage(positions,size(mask,dim),cfg);

function covered = bipolarReadoutCoverage(positions,readout_length,cfg)
% Positions are sorted, distinct readout indices from find or unique.
minimum = max(cfg.min_positions,ceil(cfg.min_position_fraction*readout_length));
span = ceil(cfg.min_span_fraction*readout_length);
covered = ~isempty(positions) && numel(positions)>=minimum && ...
    positions(end)-positions(1)+1>=span;

function mask = bipolarSignalMask(strength)
% Limit the influence of bright outliers on the automatic mask.
cfg = idealAlgorithmSettings();
mask = isfinite(strength) & strength > 0;
values = strength(mask);
if isempty(values)
    return
end
reference = min(max(values),cfg.mask_peak_cap*prctile(values,cfg.signal_percentile));
mask = mask & strength > cfg.mask_fraction*reference;


% ─── General utilities ───────────────────────────────────────────────────────

function idealProgress(opts,force,format,varargin)
% Throttle routine iteration updates while preserving stage transitions.
if ~opts.show_progress
    return
end
persistent last_print
if ~force && ~isempty(last_print) && ...
        toc(last_print) < opts.progress_interval
    return
end
fprintf('[fit_IDEAL] %s\n',sprintf(format,varargin{:}));
last_print = tic;

function spatial_size = idealSpatialSize(matrix_size)
    % Spatial dimensions of [spatial... Necho] data, padded to at least two
    % elements so the result can be passed to reshape/zeros for [Nvox Necho] input.
    spatial_size = matrix_size(1:end-1);
    if isscalar(spatial_size)
        spatial_size = [spatial_size 1];
    end

function hint = idealClosestOption(name,known)
    % Case-only differences first (fit_r2Star), then small spelling errors
    % (bipolar_calibration_echos).
    hint = '';
    same_case = known(strcmpi(name,known));
    if ~isempty(same_case)
        hint = same_case{1};
        return
    end
    best = inf;
    for k = 1:numel(known)
        d = idealEditDistance(lower(name),lower(known{k}));
        if d < best
            best = d;
            hint = known{k};
        end
    end
    if best > max(2,round(0.25*numel(name)))
        hint = '';   % nothing close enough to suggest
    end

function d = idealEditDistance(a,b)
% Levenshtein distance.
previous = 0:numel(b);
for i = 1:numel(a)
    current = [i zeros(1,numel(b))];
    for j = 1:numel(b)
        current(j+1) = min([previous(j+1)+1, current(j)+1, ...
            previous(j)+(a(i)~=b(j))]);
    end
    previous = current;
end
d = previous(end);