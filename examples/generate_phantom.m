%% 1. Synthetic acquisition settings
% Run this script, run_phantom_recon, then generate_phantom_figures.
% Only idealPhantom is added to the workspace. No input files are needed.
idealPhantom = struct();
idealPhantom.matrixSize = [160 132 7];       % Readout, phase encode, slices
idealPhantom.TE = (1.75 + (0:5)*2.30)'*1e-3; % Seconds, equally spaced
idealPhantom.CF = 63.86e6;                    % Hz, approximately 1.5 T
idealPhantom.peaksPpm = [-3.5 -2.515625 -1.640625 0.390625];
idealPhantom.fat_amplitudes = [0.70 0.12 0.14 0.04];
idealPhantom.seed = 1427;
idealPhantom.noiseSD = 0.009;                % Per real/imaginary channel
idealPhantom.slope = 0.009;                  % rad per readout voxel
idealPhantom.intercept = 0.10;               % rad at the center slice
idealPhantom.sliceVariation = 0.075;         % rad from center to outer slice

%% 2. Build a volume and estimate starting maps from its noisy echoes
idealPhantom = simulateVolume(idealPhantom);

function p = simulateVolume(p)
sz = p.matrixSize;
validateattributes(sz,{'numeric'},{'vector','numel',3,'integer','>=',3});
t = p.TE(:);
dt = t(2)-t(1);
assert(numel(t)>=4 && dt>0 && all(abs(diff(t)-dt)<1e-10), ...
    'Use at least four uniformly spaced echoes for the starting maps.');
[x,y,z] = ndgrid(linspace(-1,1,sz(1)),linspace(-1,1,sz(2)),linspace(-1,1,sz(3)));
x = x./(1-0.10*z.^2);
y = (y-0.035*z)./(1-0.10*z.^2);
rho = hypot(x/0.92,y/0.90);
p.Mask = rho<=1;

% A water-rich core, a fat-rich shell and two rows of calibration inserts.
ff = 0.015 + 0.008*cos(4*x).*sin(3*y);
density = 0.9 + 0.07*cos(4*x+2*y) + 0.06*z;
r2 = 31 + 9*sin(3*y) + 4*z;
shell = rho>0.86;
ff(shell) = 0.88;
r2(shell) = 48;
density(shell) = 1.05;
% Each row gives x, y, radius, fat fraction, R2* (1/s), proton density.
inserts = [-.48 -.28 .156  .00   20  1.16
           -.16 -.28 .130  .10   35  1.00
            .16 -.28 .130  .25   50  1.00
            .48 -.28 .156  .50   65  1.00
           -.45  .22 .175  .75   42  1.00
             0   .22 .210  .03  105  1.10
            .45  .22 .175  .01   25  1.15];
for k=1:size(inserts,1)
    a = inserts(k,:);
    region = hypot(x-a(1),y-a(2))<=a(3);
    ff(region) = a(4);
    r2(region) = a(5);
    density(region) = a(6);
end
density(~p.Mask) = 0;
base = density.*exp(1i*(0.4*x-0.6*y+0.2*z));
g.water = base.*(1-ff);
g.fat = base.*ff;
g.freq = 45*x - 24*y + 12*x.*y + 7*z + 25*exp(-12*((x+.22).^2+(y-.25).^2));
g.R2s = r2;
readout = (1:sz(1))'-(sz(1)+1)/2;
g.phase = p.slope*readout + p.intercept + p.sliceVariation*z;
p.truth = g;

% Complex signal at each TE. The first echo carries positive bipolar phase.
stream = RandStream('mt19937ar','Seed',p.seed);
fatHz = p.peaksPpm(:)*p.CF*1e-6;
fatBasis = exp(1i*2*pi*t*fatHz.')*p.fat_amplitudes(:);
p.iField = complex(zeros([sz numel(t)]));
for k=1:numel(t)
    decay = exp((1i*2*pi*g.freq-r2)*t(k));
    phase = exp(1i*(-1)^(k-1)*g.phase);
    noise = p.noiseSD*complex(randn(stream,sz),randn(stream,sz));
    p.iField(:,:,:,k) = (g.water+g.fat*fatBasis(k)).*decay.*phase + noise;
end
[p.freq0,p.R2s0] = startingMaps(p.iField,p.Mask,dt);
end

function [freq0,R2s0] = startingMaps(s,mask,dt)
% Echo pairs two steps apart have the same readout polarity. This cancels
% the alternating phase. The unaliased frequency range is +/-1/(4*dt).
pairs = conj(s(:,:,:,1:end-2)).*s(:,:,:,3:end);
freq0 = angle(sum(pairs,4))/(4*pi*dt);
% Uniform-TE ARLO using Simpson integrals over consecutive echo triplets.
m = abs(s);
a = m(:,:,:,1:end-2);
b = m(:,:,:,2:end-1);
c = m(:,:,:,3:end);
integral = (dt/3)*(a+4*b+c);
drop = a-c;
weight = integral+(dt/3)*drop;
R2s0 = sum(weight.*drop,4)./sum(weight.*integral,4);
R2s0(~isfinite(R2s0) | R2s0<=0) = eps;
freq0(~mask) = 0;
R2s0(~mask) = eps;
end

