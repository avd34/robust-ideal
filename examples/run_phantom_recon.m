%% 1. Fit settings
% Run generate_phantom first. The spectrum and mask come from that script.
% Results stay in idealRecon. No experimental workspace variables are used.
assert(exist('idealPhantom','var')==1,'Run generate_phantom first.');
phantomOpts = struct();
phantomOpts.CF = idealPhantom.CF;
phantomOpts.peaksPpm = idealPhantom.peaksPpm;
phantomOpts.fat_amplitudes = idealPhantom.fat_amplitudes;
phantomOpts.max_iter = 10;
phantomOpts.fit_r2star = true;
phantomOpts.robust_fit = true;
phantomOpts.initial_echoes = [];
if numel(idealPhantom.TE)>=4
    phantomOpts.initial_echoes = min(6,numel(idealPhantom.TE)-1);
end
phantomOpts.max_r2star = [];
phantomOpts.amplitude_ridge = 1e-4;
phantomOpts.max_amplitude_ratio = 5;
phantomOpts.amplitude_error_budget = 0.05;
phantomOpts.use_gpu = true;           % Uses CPU if no supported GPU is available
phantomOpts.gpu_chunk_bytes = [];
phantomOpts.fit_bipolar = true;
phantomOpts.bipolar_readout_dim = 1;
phantomOpts.bipolar_mask = logical(idealPhantom.Mask);
phantomOpts.bipolar_phase0 = [];
phantomOpts.bipolar_echo_index = 2;
phantomOpts.bipolar_max_slope = 0.1;
phantomOpts.bipolar_outer_iterations = 1;
phantomOpts.bipolar_init_voxels = 512;
phantomOpts.bipolar_per_slice = true;
phantomOpts.bipolar_shared_slope = true;
phantomOpts.bipolar_calibrate = true;
phantomOpts.bipolar_calibration_echoes = min(5,numel(idealPhantom.TE));
phantomOpts.bipolar_calibration_iterations = 30;
phantomOpts.bipolar_calibration_preliminary_threshold = 0.85;
phantomOpts.bipolar_calibration_water_threshold = 0.90;
phantomOpts.show_progress = false;
phantomOpts.progress_interval = 10;

%% 2. Fit both versions once so plotting never runs another reconstruction
idealRecon = fitPhantom(idealPhantom,phantomOpts,fileparts(mfilename('fullpath')));

function r = fitPhantom(p,o,folder)
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
root = fileparts(folder);
addpath(root,'-begin');
assert(strcmpi(which('fit_IDEAL'),fullfile(root,'fit_IDEAL.m')), ...
    'Another fit_IDEAL shadows the repository copy. Change the current folder.');
if o.use_gpu && ~(exist('gpuDeviceCount','file') && license('test','Distrib_Computing_Toolbox') && gpuDeviceCount('available')>0)
    warning('No supported GPU detected. Using CPU for both fits.');
    o.use_gpu = false;
end
fprintf('Running fit_IDEAL with use_gpu = %d\n',o.use_gpu);
r.options = o;
r.input = p;  % Keep the exact inputs paired with these maps.
[r.water,r.fat,r.freq,r.iter,r.model,r.R2s_fit,r.bipolar,r.ill_conditioned,r.iField_corrected] = ...
    fit_IDEAL(p.iField,p.TE(:),p.freq0,p.R2s0,o);
o.fit_bipolar = false;
[b.water,b.fat,b.freq,~,~,b.R2s_fit] = fit_IDEAL(p.iField,p.TE(:),p.freq0,p.R2s0,o);
r.uncorrected = b;

% Compare every masked voxel to truth, including any flagged voxels.
r.rmse = array2table([errors(b,p); errors(r,p)], ...
    'VariableNames',{'Water','Fat','Field_Hz','R2s_per_s'}, ...
    'RowNames',{'Uncorrected','Corrected'});
disp(r.rmse)
dphi = angle(exp(1i*(r.bipolar.phase_map-p.truth.phase)));
r.phaseRMSE = sqrt(mean(dphi(p.Mask).^2));
fprintf('Bipolar phase RMSE %.5f rad. Flagged voxels %d of %d.\n', ...
    r.phaseRMSE,nnz(r.ill_conditioned(p.Mask)),nnz(p.Mask));
end

function out = errors(r,p)
g = p.truth;
rmsMasked = @(x) sqrt(mean(abs(x(p.Mask)).^2));
out = [rmsMasked(abs(r.water)-abs(g.water)),rmsMasked(abs(r.fat)-abs(g.fat)), ...
    rmsMasked(r.freq-g.freq),rmsMasked(r.R2s_fit-g.R2s)];
end

