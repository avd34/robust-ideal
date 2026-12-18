%% 1. Display and export settings
% Run generate_phantom and run_phantom_recon first in this MATLAB session.
% This script uses only idealRecon, including its original synthetic inputs.
% Re-run after changing display settings. Neither fit is recomputed.
assert(exist('idealRecon','var')==1 && isfield(idealRecon,'input'), ...
    'Run generate_phantom and run_phantom_recon first.');
phantomPlot = struct();
phantomPlot.root = fileparts(fileparts(mfilename('fullpath')));
% Paths and export
phantomPlot.includeComparison = true; % false = skip Figure 2
phantomPlot.outputDir   = fullfile(phantomPlot.root,'docs','phantom_figures');
phantomPlot.savePNG     = true;
phantomPlot.overwrite   = true;      % Set true to replace existing figures on a later run
phantomPlot.showFigures = true;       % Set false for batch processing
phantomPlot.dpi         = 160;        % Increase for larger PNGs
phantomPlot.font        = 'Arial';

% Display geometry. All indices refer to the original array, before rotation.
phantomPlot.slice       = [];         % [] = middle slice, or a 1-based slice number
phantomPlot.echoes      = [];         % [] = all echoes in acquisition order, or select e.g. [1 2 5 6]
phantomPlot.cropToMask  = true;       % Trim to the slice mask within the bounds below
phantomPlot.cropRows    = [];         % [] = all rows, or [first last], dimension 1
phantomPlot.cropCols    = [];         % [] = all columns, or [first last], dimension 2
phantomPlot.pixelSize   = [1 1];      % [spacing along dim 1, spacing along dim 2] in mm
phantomPlot.rotate90    = -1;          % Counterclockwise quarter turns, e.g. 1 or -1
phantomPlot.flipLR      = true;      % Applied after rotation
phantomPlot.flipUD      = false;
phantomPlot.fieldSign   = -1;         % Display -freq in Hz. Use +1 for the fitted sign.
phantomPlot.maskDisplay = true;       % Hide pixels outside the supplied tissue Mask

% Figure 4 uses every acquired echo, independent of phantomPlot.echoes.
phantomPlot.includeVoxel = true;
phantomPlot.voxel = [];              % [] = automatic, or [row col] before rotation on phantomPlot.slice
phantomPlot.maxFF = 0.05;            % Fraction, not percent
phantomPlot.signalPercentile = 90;   % Rank by the weakest echo magnitude (SNR proxy)
phantomPlot.maskMargin = 3;          % Require this many tissue pixels on every side
phantomPlot.minPhaseRad = 0.30;      % Minimum absolute fitted bipolar phase
% Manual selection bypasses the thresholds, but still requires valid tissue.

% Color limits. [] uses robust limits from the displayed tissue on this slice.
% Magnitudes are in arbitrary units. Each comparison column shares one scale
% for both fits. Error limits are symmetric and independent by column.
phantomPlot.percentile  = 99.5;
phantomPlot.magnitude   = [];         % Example [0 1000], first measured echo
phantomPlot.water       = [];         % Example [0 1000]
phantomPlot.fat         = [];         % Example [0 400]
phantomPlot.fieldHz     = [];         % Example [-150 150]
phantomPlot.r2star      = [];         % Example [0 200]
phantomPlot.phaseRad    = [];         % Example [-3 3], fitted ramp in Figure 1
phantomPlot.diffMax     = [];         % Example [100 100 30 40], |limit| for water, fat, Hz, 1/s
% Figure 3 uses a shared grayscale range of [-pi pi] for all echoes.


%% 2. Render the four figures
[phantomFigures,phantomVoxel] = plotPhantom(idealRecon,phantomPlot);

function [figs,v] = plotPhantom(r,c)
p = r.input;
d.te = p.TE(:);
d.gt = p.truth;
% Reference signal without noise or bipolar phase. Keep all four fat peaks.
fatHz = p.peaksPpm(:)*p.CF*1e-6;
basis = exp(1i*2*pi*d.te*fatHz.')*p.fat_amplitudes(:);
d.clean = complex(zeros(size(p.iField)));
for k=1:numel(d.te)
    d.clean(:,:,:,k) = (p.truth.water+p.truth.fat*basis(k)).* ...
        exp((1i*2*pi*p.truth.freq-p.truth.R2s)*d.te(k));
end
d.raw = p.iField;
d.mask = p.Mask;
d.corrected = r.iField_corrected;
d.bipolar = r.bipolar;
d.bad = r.ill_conditioned;
d.w1 = r.water;
d.f1 = r.fat;
d.freq1 = r.freq;
d.r21 = r.R2s_fit;
d.w0 = r.uncorrected.water;
d.f0 = r.uncorrected.fat;
d.freq0 = r.uncorrected.freq;
d.r20 = r.uncorrected.R2s_fit;
[figs,v] = renderReadmeFigures(d,c);
end
function x = onCPU(x)
if isa(x,'gpuArray'), x = gather(x); end
end

function [handles,v] = renderReadmeFigures(d,c)
ne = numel(d.te); nz = size(d.raw,3);
z = c.slice;
if isempty(z), z = ceil(nz/2); end
validateattributes(z,{'numeric'},{'scalar','integer','>=',1,'<=',nz});
e = c.echoes;
if isempty(e), e = 1:ne; end
validateattributes(e,{'numeric'},{'vector','integer','>=',1,'<=',ne});
nEcho = numel(e);
validateattributes(c.pixelSize,{'numeric'},{'vector','numel',2,'positive','finite'});
validateattributes(c.percentile,{'numeric'},{'scalar','>',0,'<=',100});
validateattributes(c.rotate90,{'numeric'},{'scalar','integer','finite'});
rows = cropRange(c.cropRows,size(d.raw,1));
cols = cropRange(c.cropCols,size(d.raw,2));
if c.cropToMask
    % Use one bounding box for every map and echo on this slice.
    [r,k] = find(d.mask(rows,cols,z));
    if isempty(r)
        error('Empty mask on slice %d. Check Mask, phantomPlot.slice and the crop bounds.',z);
    end
    rows = rows(min(r):max(r));
    cols = cols(min(k):max(k));
end
viewMap = @(a) orientMap(double(onCPU(a(rows,cols,z))),c);
peak = max(abs(d.raw(:,:,z,:)),[],4);
peak = orientMap(double(onCPU(peak(rows,cols))),c);
valid = isfinite(peak) & peak>0;
tissue = viewMap(d.mask)>0 & valid;
if ~any(tissue(:)), error('No tissue in this slice and crop. Check Mask, phantomPlot.slice and the crop.'); end
visible = tissue;
if ~c.maskDisplay, visible = true(size(tissue)); end
spacing = c.pixelSize;
if mod(c.rotate90,2)~=0, spacing = flip(spacing); end
aspect = size(peak,2)*spacing(2)/(size(peak,1)*spacing(1));
first = abs(orientMap(double(onCPU(d.raw(rows,cols,z,1))),c));
phi = viewMap(d.bipolar.phase_map);
after = {abs(viewMap(d.w1)),abs(viewMap(d.f1)),c.fieldSign*viewMap(d.freq1),viewMap(d.r21)};
gt = {abs(viewMap(d.gt.water)),abs(viewMap(d.gt.fat)),c.fieldSign*viewMap(d.gt.freq),viewMap(d.gt.R2s)};
truePhi = viewMap(d.gt.phase);
manual = {c.water,c.fat,c.fieldHz,c.r2star};
overview = cell(1,4);
for j=1:4
    % Outliers in the uncorrected fit must not set Figure 1's display range.
    overview{j} = limitsFor([gt{j}(tissue);after{j}(tissue)],manual{j},j==3,c.percentile);
end
if c.includeComparison
    before = {abs(viewMap(d.w0)),abs(viewMap(d.f0)),c.fieldSign*viewMap(d.freq0),viewMap(d.r20)};
    if ~isempty(c.diffMax), validateattributes(c.diffMax,{'numeric'},{'numel',4,'positive','finite'}); end
    ranges = cell(1,4); err0 = cell(1,4); err1 = cell(1,4); dr = cell(1,4);
    for j=1:4
        err0{j} = before{j}-gt{j};
        err1{j} = after{j}-gt{j};
        pooled = [gt{j}(tissue);before{j}(tissue);after{j}(tissue)];
        ranges{j} = limitsFor(pooled,manual{j},j==3,c.percentile);
        dr{j} = limitsFor([err0{j}(tissue);err1{j}(tissue)],[],true,c.percentile);
        if ~isempty(c.diffMax), dr{j} = [-1 1]*c.diffMax(j); end
    end
end
magLim = limitsFor(first(tissue),c.magnitude,false,c.percentile);
phiLim = limitsFor([truePhi(tissue);phi(tissue)],c.phaseRad,true,c.percentile);
paths = figurePaths(c);

% Magnitudes and R2* use sequential scales. Signed quantities use blue-white-red.
div = interp1(linspace(0,1,7),[23 48 103;36 105 170;135 190 222; ...
    247 247 244;247 170 125;200 63 52;110 17 37]/255,linspace(0,1,257));
maps = {gray(256),gray(256),div,parula(256)};
labels = {'Water (a.u.)','Fat (a.u.)','Field (Hz)','R2* (1/s)'};
if c.fieldSign == -1, labels{3} = 'Field (-freq, Hz)'; end
handles = gobjects(1,4);
v = [];

% Figure 1. The phase ramp is continuous here, without wrapping for display.
panels = [gt,{truePhi},after,{phi}];
scales = [overview,{phiLim}];
colors = [maps,{div}];
titles = [labels,{'Bipolar phase (rad)'}];
handles(1) = drawGrid(c,'Digital phantom reconstruction', ...
    panels,[scales scales],[colors colors],titles,{'Ground truth','Corrected'},2,5,visible,aspect,false);
saveFigure(handles(1),paths{1},c);

% Figure 2. Subtract magnitudes for water and fat, signed values for field and R2*.
if c.includeComparison
    handles(2) = drawGrid(c,'Effect of bipolar correction in the phantom', ...
    [gt before after err0 err1],[ranges ranges ranges dr dr],[maps maps maps repmat({div},1,8)], ...
    labels,{'Ground truth','Uncorrected','Corrected','Uncorr. minus GT','Corr. minus GT'}, ...
    5,4,visible,aspect,false);
    saveFigure(handles(2),paths{2},c);
end

% Figure 3. Show the fitted phase contribution, not the inverse correction.
% Odd echoes have +phi, even echoes have -phi. Wrap only for this display.
phasePanels = cell(1,5*nEcho);
titles = cell(1,nEcho);
for j=1:nEcho
    titles{j} = sprintf('Echo %d  /  %.3g ms',e(j),1000*d.te(e(j)));
    measured = orientMap(double(onCPU(d.raw(rows,cols,z,e(j)))),c);
    corrected = orientMap(double(onCPU(d.corrected(rows,cols,z,e(j)))),c);
    phaseTerm = (-1)^(e(j)-1)*phi;
    phasePanels{j}   = angle(measured);
    phasePanels{j+nEcho} = angle(exp(1i*(-1)^(e(j)-1)*truePhi));
    phasePanels{j+2*nEcho} = angle(exp(1i*phaseTerm));
    phasePanels{j+3*nEcho} = angle(corrected);
    phasePanels{j+4*nEcho} = angle(orientMap(d.clean(rows,cols,z,e(j)),c));
    err = abs(corrected-measured.*exp(-1i*phaseTerm));
    check = tissue & isfinite(err);
    if ~any(check(:)), error('No finite corrected samples in echo %d.',e(j)); end
    rel = max(err(check))/max(max(abs(measured(check))),eps);
    fprintf('Echo %d  Maximum phase-correction discrepancy / peak magnitude: %.3g\n',e(j),rel);
    if rel>1e-5, warning('Check phase polarity and echo ordering.'); end
end
handles(3) = drawGrid(c,'Phantom bipolar phase by echo', ...
    phasePanels, ...
    repmat({[-pi pi]},1,5*nEcho),repmat({gray(256)},1,5*nEcho),titles, ...
    {'Measured','True bipolar','Fitted bipolar','Corrected','Clean truth'},5,nEcho,visible,aspect,true);
saveFigure(handles(3),paths{3},c);
if c.includeVoxel
    v = selectVoxel(d,c,rows,cols,z);
    if ~isempty(v)
        handles(4) = plotVoxel(c,v,first,visible,magLim,aspect);
        saveFigure(handles(4),paths{4},c);
    end
end
handles = handles(isgraphics(handles));
if c.showFigures
    for j=1:numel(handles)
        set(handles(j),'Visible','on','Resize','on');
        movegui(handles(j),'center');
    end
else
    close(handles);
    handles = gobjects(0);
end
end

function paths = figurePaths(c)
names = {'01_reconstruction_overview.png','02_bipolar_comparison.png','03_bipolar_phase.png','04_voxel_phase.png'};
paths = fullfile(c.outputDir,names);
if c.savePNG
    if ~isfolder(c.outputDir), mkdir(c.outputDir); end
    for j=1:numel(names)
        if j==4 && ~c.includeVoxel, continue,end
        if j==2 && ~c.includeComparison, continue,end
        if isfile(paths{j}) && ~c.overwrite
            error('File already exists: %s. Change phantomPlot.outputDir or set phantomPlot.overwrite=true.',paths{j});
        end
    end
end
end

function idx = cropRange(bounds,n)
if isempty(bounds), idx=1:n; return,end
validateattributes(bounds,{'numeric'},{'vector','integer','numel',2,'>=',1,'<=',n});
if bounds(1)>bounds(2), error('Crop must be [first last] in ascending order.'); end
idx = bounds(1):bounds(2);
end

function a = orientMap(a,c)
a = rot90(a,c.rotate90);
if c.flipLR, a = fliplr(a); end
if c.flipUD, a = flipud(a); end
end

function lim = limitsFor(v,manual,signed,pct)
if ~isempty(manual)
    validateattributes(manual,{'numeric'},{'vector','real','finite','numel',2});
    if manual(1)>=manual(2), error('Limits must increase from minimum to maximum.'); end
    lim = double(manual(:).');
    return
end
v = abs(v(isfinite(v)));
if isempty(v), error('Found a panel with no finite tissue values. Check the fit.'); end
hi = prctile(v,pct);
if hi<=0, hi=max(v); end
if hi<=0, hi=1; end
if signed, lim=[-hi hi]; else, lim=[0 hi]; end
end

function fig = drawGrid(c,heading,images,limits,cmap,titles,rowNames,nr,nc,mask,aspect,phaseOnly)
% Fixed panel boxes and scale bars keep the columns aligned in the exported PNG.
ink = [0 0 0];
left = 24; if ~isempty(rowNames), left=52; end
gap = 16; top = 82; pad = 24;
pw = round(1020/nc);
if nc==4, pw=218; end
if phaseOnly, pw = max(208,min(366,pw)); end
ph = round(max(0.50*pw,min(1.24*pw,pw/aspect)));
rowGap = 65;

if phaseOnly, rowGap=14; end
W = left+nc*pw+(nc-1)*gap+pad;
H = top+nr*ph+(nr-1)*rowGap+67;
fig = figure('Name',heading,'NumberTitle','off','Color','w','Visible','off', ...
    'Units','pixels','Position',[40 40 W H],'InvertHardcopy','off', ...
    'MenuBar','none','ToolBar','none','Resize','off');
% Draw text on a transparent full-page axes. All layout units are pixels.
base = axes(fig,'Position',[0 0 1 1],'XLim',[0 W],'YLim',[0 H], ...
    'Visible','off','Color','none','YDir','reverse');
writeLabel(base,W/2,28,heading,23,'bold',ink,'center',c.font);
for r=1:nr
    y = top+(r-1)*(ph+rowGap);
    if ~isempty(rowNames)
        rowLabel = writeLabel(base,left/2,y+ph/2,rowNames{r},14,'bold',ink,'center',c.font);
        rowLabel.Rotation = 90;
    end
    for j=1:nc
        k = (r-1)*nc+j;
        x = left+(j-1)*(pw+gap);
        if isempty(rowNames) || r==1
            writeLabel(base,x+pw/2,y-18,titles{k},15,'bold',ink,'center',c.font);
        end
        a = images{k};
        rgb = imageRGB(a,limits{k},cmap{k},mask);
        % Preserve the physical pixel aspect even after rotating or cropping.
        iw = min(pw,ph*aspect); ih = iw/aspect;
        pos = [x+(pw-iw)/2 H-y-(ph+ih)/2 iw ih];
        ax = axes(fig,'Units','normalized','Position',pos./[W H W H]);
        image(ax,rgb);
        set(ax,'Visible','off','YDir','reverse','XLim',[.5 size(a,2)+.5], ...
            'YLim',[.5 size(a,1)+.5],'DataAspectRatioMode','auto');
        if phaseOnly, continue,end
        % A compact scale under every panel keeps the units and limits local.
        scaleBar(fig,base,x+14,y+ph+8,pw-28,W,H,cmap{k},limits{k},c.font,ink,false);
    end
end
if phaseOnly
    scaleBar(fig,base,left+16,H-50,W-left-pad-32,W,H,cmap{1},[-pi pi],c.font,ink,true);
end
drawnow
end

function rgb = imageRGB(a,lim,map,mask)
valid = mask & isfinite(a);
a(~valid)=lim(1);
idx = 1+round((size(map,1)-1)*max(0,min(1,(a-lim(1))/diff(lim))));
rgb = reshape(map(idx(:),:),[size(a,1) size(a,2) 3]);
rgb(repmat(~valid,[1 1 3]))=0;
end

function scaleBar(fig,base,x,y,w,W,H,map,lim,font,ink,phaseOnly)
ax = axes(fig,'Units','normalized','Position',[x/W (H-y-9)/H w/W 9/H]);
image(ax,reshape(map,[1 size(map,1) 3]));
set(ax,'Visible','off');
if phaseOnly
    labels={'-pi','-pi/2','0','pi/2','pi'};
else
    vals=linspace(lim(1),lim(2),3);
    labels=arrayfun(@(v) sprintf('%.3g',v),vals,'UniformOutput',false);
end
for j=1:numel(labels)
    align='center';
    if j==1, align='left'; elseif j==numel(labels), align='right'; end
    writeLabel(base,x+w*(j-1)/(numel(labels)-1),y+23,labels{j},12,'normal',ink,align,font);
end
end

function label = writeLabel(ax,x,y,str,sz,weight,color,alignment,font)
label = text(ax,x,y,str,'FontName',font,'FontUnits','pixels','FontSize',sz, ...
    'FontWeight',weight,'Color',color,'HorizontalAlignment',alignment, ...
    'VerticalAlignment','middle','Interpreter','none','Clipping','off');
end

function saveFigure(fig,pathName,c)
if ~c.savePNG, return,end
set(fig,'PaperPositionMode','auto');
print(fig,pathName,'-dpng',sprintf('-r%d',c.dpi));
fprintf('Saved %s\n',pathName);
end

function v = selectVoxel(d,c,rows,cols,z)
v = [];
if isempty(d.bad) || ~isequal(size(d.bad),size(d.mask))
    warning('Skipping Figure 4. Supply ill_conditioned from the same fit with the size of Mask.');
    return
end
slice = @(a) double(onCPU(a(rows,cols,z)));
w = abs(slice(d.w1));
f = abs(slice(d.f1));
ff = f./(w+f);
phi = slice(d.bipolar.phase_map);
hz = slice(d.freq1);
ok = d.mask(rows,cols,z) & ~slice(d.bad) & isfinite(ff) & ...
    isfinite(phi) & isfinite(hz) & isfinite(w+f);
strength = inf(size(ok));
for k=1:numel(d.te)
    raw = double(onCPU(d.raw(rows,cols,z,k)));
    corrected = double(onCPU(d.corrected(rows,cols,z,k)));
    ok = ok & isfinite(raw) & isfinite(corrected) & abs(raw)>0 & abs(corrected)>0;
    strength = min(strength,abs(raw));
end

if isempty(c.voxel)
    validateattributes(c.maskMargin,{'numeric'},{'scalar','integer','nonnegative','finite'});
    validateattributes(c.maxFF,{'numeric'},{'scalar','>',0,'<=',1});
    validateattributes(c.signalPercentile,{'numeric'},{'scalar','>=',0,'<=',100});
    validateattributes(c.minPhaseRad,{'numeric'},{'scalar','nonnegative','finite'});
    % Evaluate the margin on the original slice, independent of the display crop.
    side = 2*c.maskMargin+1;
    count = conv2(double(d.mask(:,:,z)),ones(side),'same');
    ok = ok & count(rows,cols)==side^2 & ff<c.maxFF & abs(phi)>=c.minPhaseRad;
    if ~any(ok(:))
        warning(['Skipping Figure 4. No eligible voxel on slice %d. Check phantomPlot.maxFF, ' ...
            'phantomPlot.minPhaseRad and phantomPlot.maskMargin, or specify phantomPlot.voxel.'],z);
        return
    end
    candidates = find(ok & strength>=prctile(strength(ok),c.signalPercentile));
    % Prefer low fat fraction, then stronger signal. Never rank by improvement.
    fractions = ff(candidates); signals = strength(candidates);
    [~,order] = sortrows([fractions(:),-signals(:)],[1 2]);
    idx = candidates(order(1));
else
    validateattributes(c.voxel,{'numeric'},{'vector','numel',2,'integer','positive','finite'});
    r = find(rows==c.voxel(1),1);
    col = find(cols==c.voxel(2),1);
    if isempty(r) || isempty(col) || ~ok(r,col)
        warning('Skipping Figure 4. Choose a valid, well-conditioned tissue voxel within the crop.');
        return
    end
    idx = sub2ind(size(ok),r,col);
end

[r,col] = ind2sub(size(ok),idx);
i = rows(r); j = cols(col);
marker = false(size(ok));
marker(idx) = true;
[y,x] = find(orientMap(marker,c));
v.index = [i j z];
v.displayXY = [x y];
v.fatFraction = ff(idx);
v.bipolarRad = phi(idx);
v.minMagnitude = strength(idx);

% Use the fitted frequency to resolve wraps even for large phase advances.
% Map both observations onto the same branch using the known echo polarity.
a = reshape(double(onCPU(d.raw(i,j,z,:))),[],1);
b = reshape(double(onCPU(d.corrected(i,j,z,:))),[],1);
trend = 2*pi*hz(idx)*(d.te-d.te(1));
corrected = trend + unwrap(angle(b.*exp(-1i*trend)));
reference = corrected + (-1).^(0:numel(a)-1)'*v.bipolarRad;
measured = reference + angle(a.*exp(-1i*reference));
ms = d.te*1000;
lineFit = polyval(polyfit(ms,corrected,1),ms);
v.phase = table(ms,measured,corrected,lineFit,measured-lineFit,corrected-lineFit, ...
    'VariableNames',{'TE_ms','Measured_rad','Corrected_rad','Fit_rad', ...
    'MeasuredResidual_rad','CorrectedResidual_rad'});
% Align the clean reference by one whole-cycle offset at the first echo.
clean = reshape(d.clean(i,j,z,:),[],1);
gtTrend = 2*pi*d.gt.freq(i,j,z)*(d.te-d.te(1));
gtPhase = gtTrend + unwrap(angle(clean.*exp(-1i*gtTrend)));
gtPhase = gtPhase + 2*pi*round((corrected(1)-gtPhase(1))/(2*pi));
v.phase.GroundTruth_rad = gtPhase;
v.phase.GroundTruthResidual_rad = gtPhase-lineFit;
fprintf('Figure 4 voxel [%d %d %d], FF %.2f%%, bipolar phase %+.3f rad\n', ...
    i,j,z,100*v.fatFraction,v.bipolarRad);
end

function fig = plotVoxel(c,v,first,visible,magLim,aspect)
fig = figure('Name','Voxel phase','NumberTitle','off','Color','w','Visible','off', ...
    'Units','pixels','Position',[40 40 1150 590],'InvertHardcopy','off', ...
    'MenuBar','none','ToolBar','none','Resize','off');
base = axes(fig,'Position',[0 0 1 1],'XLim',[0 1150],'YLim',[0 590], ...
    'Visible','off','Color','none','YDir','reverse');
ink = [0 0 0];
writeLabel(base,1150/2,28,'Bipolar correction in one phantom voxel',23,'bold',ink,'center',c.font);
w = min(410,410*aspect); h = w/aspect;
writeLabel(base,230,290-h/2-20,'First echo magnitude',15,'bold',ink,'center',c.font);
ax = axes(fig,'Units','pixels','Position',[230-w/2 300-h/2 w h]);
image(ax,imageRGB(first,magLim,gray(256),visible));
set(ax,'Visible','off','YDir','reverse','XLim',[.5 size(first,2)+.5], ...
    'YLim',[.5 size(first,1)+.5]);
hold(ax,'on');
plot(ax,v.displayXY(1),v.displayXY(2),'ko','MarkerSize',7,'LineWidth',4);
plot(ax,v.displayXY(1),v.displayXY(2),'o','Color',[1 .85 0],'MarkerSize',7,'LineWidth',2);

p = v.phase;
t = p.TE_ms;
for k=1:2
    if k==1
        pos = [528 310 590 205];
        a = p.Measured_rad; b = p.Corrected_rad; ref = p.Fit_rad; truth = p.GroundTruth_rad;
    else
        pos = [528 70 590 170];
        a = p.MeasuredResidual_rad; b = p.CorrectedResidual_rad; ref = zeros(size(t));
        truth = p.GroundTruthResidual_rad;
    end
    ax = axes(fig,'Units','pixels','Position',pos,'FontName',c.font, ...
        'FontSize',10,'XColor',ink,'YColor',ink,'Color','w','Box','off');
    hold(ax,'on'); grid(ax,'on');
    rawLine = plot(ax,t,a,'-o','Color',[.78 .16 .10],'LineWidth',1.7,'MarkerFaceColor','w');
    corrLine = plot(ax,t,b,'-o','Color',[.02 .34 .75],'LineWidth',1.7,'MarkerFaceColor','w');
    fitLine = plot(ax,t,ref,'k--','LineWidth',1.2);
    gtLine = plot(ax,t,truth,'x','Color',[0 .43 .22],'MarkerSize',9,'LineWidth',1.8);
    margin = .04*(t(end)-t(1));
    xlim(ax,[t(1)-margin t(end)+margin]);
    if numel(t)<=10, xticks(ax,t); end
    if k==1
        ylabel(ax,'Phase (rad)');
        key = legend(ax,[rawLine corrLine gtLine fitLine],{'Measured','Corrected','Ground truth','Linear fit'}, ...
            'Orientation','horizontal','Location','northoutside','Box','off', ...
            'TextColor',ink,'FontName',c.font);
        ax.Position = pos;
        key.Units = 'pixels';
        key.Position(2) = 525;
    else
        ylabel(ax,'Residual (rad)');
        xlabel(ax,'Echo time (ms)');
        title(ax,'Residuals relative to the same linear fit','Color',ink,'FontName',c.font);
    end
end
drawnow
end




