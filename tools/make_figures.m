function make_figures(resDir, outDir)
if nargin < 1
    resDir = 'Results_v3';
    if strcmp(getenv('UNIMIMO_QUICK'), '1'), resDir = 'Results_v3_QUICKTEST'; end
end
if nargin < 2, outDir = fullfile(resDir, 'figures'); end
if ~exist(outDir, 'dir'), mkdir(outDir); end

W = 5.15;
S = styles();

try
    T = readT(resDir, 'T02_main_perConfig.csv');
    models = {'LS','UNet','UNet_Res','Channelformer','HELENA','UniMIMO_v1','UniMIMO_Lite'};
    cfgs = {'2x2','2x4','2x8','4x2','4x4','4x8','8x2','8x4','8x8'};
    [f, tl, ax] = newFig(W, 3.0, 1, 1);
    h = dotplot(ax, T, strcat('cfg_', cfgs), strrep(cfgs, 'x', '\times'), models, S);
    xlabel(ax, 'Antenna configuration N_t \times N_r', 'FontSize', 9);
    addLegend(tl, h, models, S, 4, 'south');
    saveFig(f, fullfile(outDir, 'fig2_nmse_per_config.pdf'));
catch err
    fprintf(2, 'Figure 2 skipped: %s\n', err.message);
end

try
    T = readT(resDir, 'T04_main_perProfile.csv');
    models = {'LS','UNet','UNet_Res','Channelformer','HELENA','UniMIMO_v1','UniMIMO_Lite'};
    tdl = {'TDLmA','TDLmB','TDLmC','TDLmD','TDLmE'};
    lab = {{'TDL-A','(NLOS)'}, {'TDL-B','(NLOS)'}, {'TDL-C','(NLOS)'}, {'TDL-D','(LOS)'}, {'TDL-E','(LOS)'}};
    lab = cellfun(@(c) sprintf('%s\\newline%s', c{1}, c{2}), lab, 'UniformOutput', false);
    [f, tl, ax] = newFig(0.9 * W, 3.0, 1, 1);
    h = dotplot(ax, T, strcat('tdl_', tdl), lab, models, S);
    xlabel(ax, 'Delay profile', 'FontSize', 9);
    addLegend(tl, h, models, S, 3, 'south');
    saveFig(f, fullfile(outDir, 'fig3_nmse_per_profile.pdf'));
catch err
    fprintf(2, 'Figure 3 skipped: %s\n', err.message);
end

try
    T = readT(resDir, 'T09_dopplerSweep.csv');
    fd = [10 60 110 160 210 260 310 500 800 1000 1200];
    models = {'LS','LMMSE','LMMSE_train','LMMSE_robust','UNet_Res','Channelformer','LiteOversample','UniMIMO_Lite'};
    snr = [0 10];
    [f, tl] = newFig(W, 3.3, 1, 2);
    for p = 1:2
        ax = nexttile(tl);  styleAxes(ax);
        cols = arrayfun(@(x) sprintf('cond_SNR%s%d_fd%04d', snrTag(snr(p)), abs(snr(p)), x), fd, 'UniformOutput', false);
        [Y, E] = collect(T, models, cols);
        h = gobjects(numel(models), 1);
        for i = 1:numel(models)
            h(i) = curve(ax, fd, Y(:, i), E(:, i), S.(models{i}), models{i});
        end
        xlim(ax, [0 1250]);  xticks(ax, [0 400 800 1200]);
        setYLim(ax, [Y(:) - E(:); Y(:) + E(:)]);
        shade(ax, 310, 1250);
        text(ax, 1230, ax.YLim(1) + 0.03 * diff(ax.YLim), {'outside', 'training range'}, 'FontSize', 7, ...
             'Color', [0.42 0.42 0.42], 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom');
        xlabel(ax, 'Max. Doppler shift f_d (Hz)', 'FontSize', 9);  ylabel(ax, 'NMSE (dB)', 'FontSize', 9);
        title(ax, sprintf('SNR %d dB', snr(p)), 'FontWeight', 'normal', 'FontSize', 9);
        panelLetter(ax, char('a' + p - 1));
    end
    addLegend(tl, h, models, S, 3, 'south');
    saveFig(f, fullfile(outDir, 'fig4_doppler_sweep.pdf'));
catch err
    fprintf(2, 'Figure 4 skipped: %s\n', err.message);
end

try
    T1 = readT(resDir, 'T01_main_overall.csv');
    T14 = readT(resDir, 'T14_complexity_all.csv');
    models = {'UNet','UNet_Res','Channelformer','HELENA','UniMIMO_v1','UniMIMO_Lite'};
    n = numel(models);  x = zeros(n, 1);  y = x;  e = x;  P = x;
    for i = 1:n
        r = T14(T14.Model == models{i}, :);  x(i) = r.GFLOPs_conv;  P(i) = r.Params;
        r = T1(T1.Model == models{i}, :);    y(i) = r.Pooled_dB;    e(i) = r.Pooled_std;
    end
    [xs, o] = sort(x);  ys = y(o);  keep = false(n, 1);  best = inf;
    for i = 1:n
        if ys(i) < best, keep(i) = true;  best = ys(i); end
    end
    pos = struct('UNet', {{3.30, -4.41, 'right', 'middle'}}, 'UNet_Res', {{3.30, -6.55, 'right', 'top'}}, ...
                 'UniMIMO_v1', {{3.30, -5.90, 'right', 'bottom'}}, 'Channelformer', {{0.42, -4.05, 'left', 'middle'}}, ...
                 'HELENA', {{0.62, -3.50, 'left', 'middle'}}, 'UniMIMO_Lite', {{0.75, -7.30, 'left', 'middle'}});
    [f, tl, ax] = newFig(0.85 * W, 3.1, 1, 1);
    hF = plot(ax, xs(keep), ys(keep), '--', 'Color', hex('#1F4E9E'), 'LineWidth', 0.9);
    hL = yline(ax, T1.Pooled_dB(T1.Model == "LS"), ':', 'Color', hex('#6B6B6B'), 'LineWidth', 0.9);
    for i = 1:n
        st = S.(models{i});
        errorbar(ax, x(i), y(i), e(i), 'LineStyle', 'none', 'Color', st.color, 'CapSize', 0, 'LineWidth', 0.8);
        scatter(ax, x(i), y(i), 20 + P(i) / 1000 * 0.6, st.color, st.marker, 'filled', ...
                'MarkerEdgeColor', 'w', 'LineWidth', 0.5);
        q = pos.(models{i});
        text(ax, q{1}, q{2}, sprintf('%s (%dk)', strrep(st.label, ' (adapted)', ''), round(P(i) / 1000)), ...
             'FontSize', 7, 'HorizontalAlignment', q{3}, 'VerticalAlignment', q{4}, 'Color', [0.2 0.2 0.2]);
    end
    xlim(ax, [0 4.0]);  ylim(ax, [-8.0 -2.3]);
    xlabel(ax, 'GFLOPs per inference', 'FontSize', 9);  ylabel(ax, 'Pooled NMSE (dB)', 'FontSize', 9);
    lg = legend(ax, [hF hL], {'Pareto frontier', 'LS'}, 'Location', 'southeast', 'FontSize', 8);  lg.Box = 'off';
    saveFig(f, fullfile(outDir, 'fig5_pareto.pdf'));
catch err
    fprintf(2, 'Figure 5 skipped: %s\n', err.message);
end

try
    T = readT(resDir, 'T06_2x8_perSNR.csv');
    snr = -20:5:20;
    models = {'LS','LMMSE','LMMSE_train','LMMSE_robust','UNet','UNet_Res','Channelformer','HELENA','UniMIMO_v1','UniMIMO_Lite'};
    cols = arrayfun(@(s) sprintf('snr_SNR%s%d', snrTag(s), abs(s)), snr, 'UniformOutput', false);
    [Y, ~] = collect(T, models, cols);
    [f, tl, ax] = newFig(W, 3.5, 1, 1);
    h = gobjects(numel(models), 1);
    for i = 1:numel(models)
        h(i) = curve(ax, snr, Y(:, i), [], S.(models{i}), models{i});
    end
    xlim(ax, [-21 21]);  xticks(ax, snr);
    setYLim(ax, Y(:));
    shade(ax, -21, -10);
    text(ax, -20.5, ax.YLim(1) + 0.03 * diff(ax.YLim), {'below training', 'range'}, 'FontSize', 7, ...
         'Color', [0.42 0.42 0.42], 'VerticalAlignment', 'bottom');
    xlabel(ax, 'SNR (dB)', 'FontSize', 9);  ylabel(ax, 'NMSE (dB)', 'FontSize', 9);
    addLegend(tl, h, models, S, 1, 'east');
    saveFig(f, fullfile(outDir, 'fig6_nmse_vs_snr.pdf'));
catch err
    fprintf(2, 'Figure 6 skipped: %s\n', err.message);
end

try
    T = readT(resDir, 'T17_dsMismatch.csv');
    ds = [100 300 1000];  snr = [-10 0 10 20];
    models = {'LS','LMMSE','LMMSE_train','LMMSE_robust','UNet_Res','UniMIMO_Lite'};
    ttl = {{'100 ns'}, {'300 ns', '(as in training)'}, {'1,000 ns'}};
    [f, tl] = newFig(W, 3.0, 1, 3);
    allY = [];  axs = gobjects(3, 1);
    for p = 1:3
        ax = nexttile(tl);  styleAxes(ax);  axs(p) = ax;
        cols = arrayfun(@(s) sprintf('cond_ds%04d_SNR%s%d', ds(p), snrTag(s), abs(s)), snr, 'UniformOutput', false);
        [Y, ~] = collect(T, models, cols);  allY = [allY; Y(:)];
        h = gobjects(numel(models), 1);
        for i = 1:numel(models)
            h(i) = curve(ax, snr, Y(:, i), [], S.(models{i}), models{i});
        end
        xticks(ax, snr);  xlim(ax, [-12.5 22.5]);
        xlabel(ax, 'SNR (dB)', 'FontSize', 9);
        title(ax, ttl{p}, 'FontWeight', 'normal', 'FontSize', 9);
        panelLetter(ax, char('a' + p - 1));
    end
    linkaxes(axs, 'y');  setYLim(axs(1), allY);
    ylabel(axs(1), 'NMSE (dB)', 'FontSize', 9);
    axs(2).YTickLabel = [];  axs(3).YTickLabel = [];
    addLegend(tl, h, models, S, 3, 'south');
    saveFig(f, fullfile(outDir, 'fig7_ds_mismatch.pdf'));
catch err
    fprintf(2, 'Figure 7 skipped: %s\n', err.message);
end

fprintf('Figures written to %s\n', outDir);
end

function T = readT(d, name)
T = readtable(fullfile(d, name), 'TextType', 'string');
T.Model = string(T.Model);
end

function [Y, E] = collect(T, models, cols)
Y = nan(numel(cols), numel(models));  E = zeros(size(Y));
for i = 1:numel(models)
    r = T(T.Model == models{i}, :);
    if isempty(r), continue; end
    for j = 1:numel(cols)
        Y(j, i) = r.(cols{j});
        sc = [cols{j} '_std'];
        if ismember(sc, T.Properties.VariableNames), E(j, i) = r.(sc); end
    end
end
end

function t = snrTag(s)
if s < 0, t = 'm'; else, t = 'p'; end
end

function [f, tl, ax] = newFig(w, h, r, c)
f = figure('Units', 'inches', 'Position', [1 1 w h], 'Color', 'w', 'PaperPositionMode', 'auto');
tl = tiledlayout(f, r, c, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = [];
if r * c == 1
    ax = nexttile(tl);  styleAxes(ax);
end
end

function styleAxes(ax)
hold(ax, 'on');  box(ax, 'off');  grid(ax, 'on');
set(ax, 'FontName', 'Helvetica', 'FontSize', 7, 'TickDir', 'out', 'GridColor', [0.9 0.9 0.9], ...
    'GridAlpha', 1, 'LineWidth', 0.6, 'Layer', 'bottom');
end

function h = dotplot(ax, T, cols, xlabels, models, S)
n = numel(models);  w = 0.78;
[Y, E] = collect(T, models, cols);
h = gobjects(n, 1);
for i = 1:n
    st = S.(models{i});  off = (i - (n + 1) / 2) * w / n;
    xx = (1:numel(cols)) + off;
    ms = 4;  if strcmp(models{i}, 'UniMIMO_Lite'), ms = 5; end
    if any(E(:, i) > 0)
        h(i) = errorbar(ax, xx, Y(:, i), E(:, i), 'LineStyle', 'none', 'Marker', st.marker, 'Color', st.color, ...
                        'MarkerFaceColor', st.face, 'MarkerSize', ms, 'CapSize', 0, 'LineWidth', 0.8);
    else
        h(i) = plot(ax, xx, Y(:, i), 'LineStyle', 'none', 'Marker', st.marker, 'Color', st.color, ...
                    'MarkerFaceColor', st.face, 'MarkerSize', ms);
    end
end
xticks(ax, 1:numel(cols));  xticklabels(ax, xlabels);  xlim(ax, [0.5 numel(cols) + 0.5]);
ax.XGrid = 'off';
ylabel(ax, 'NMSE (dB)', 'FontSize', 9);
text(ax, 0.01, 0.02, '\downarrow lower = better', 'Units', 'normalized', 'FontSize', 7, ...
     'Color', [0.42 0.42 0.42], 'VerticalAlignment', 'bottom');
end

function h = curve(ax, x, y, e, st, name)
lw = 1.0;  ms = 3;
if strcmp(name, 'UniMIMO_Lite'), lw = 1.6;  ms = 3.5; end
if ~isempty(e) && any(e > 0)
    fill(ax, [x(:); flipud(x(:))], [y(:) - e(:); flipud(y(:) + e(:))], st.color, 'FaceAlpha', 0.2, ...
         'EdgeColor', 'none', 'HandleVisibility', 'off');
end
h = plot(ax, x, y, 'LineStyle', st.line, 'Color', st.color, 'LineWidth', lw);
if ~strcmp(st.marker, 'none')
    set(h, 'Marker', st.marker, 'MarkerSize', ms, 'MarkerFaceColor', st.face);
end
end

function setYLim(ax, v)
v = v(isfinite(v));
pad = 0.06 * (max(v) - min(v));
ylim(ax, [min(v) - pad, max(v) + pad]);
end

function shade(ax, x0, x1)
yl = ax.YLim;
p = patch(ax, [x0 x1 x1 x0], [yl(1) yl(1) yl(2) yl(2)], [0.93 0.93 0.93], 'EdgeColor', 'none', ...
          'HandleVisibility', 'off');
uistack(p, 'bottom');
ax.YLim = yl;
end

function panelLetter(ax, c)
text(ax, -0.16, 1.04, c, 'Units', 'normalized', 'FontWeight', 'bold', 'FontSize', 10, ...
     'VerticalAlignment', 'bottom');
end

function addLegend(tl, h, models, S, ncol, where)
lab = cellfun(@(m) S.(m).label, models, 'UniformOutput', false);
lg = legend(h, lab, 'NumColumns', ncol, 'FontSize', 8, 'Box', 'off');
lg.Layout.Tile = where;
end

function saveFig(f, file)
exportgraphics(f, file, 'ContentType', 'vector', 'BackgroundColor', 'white');
close(f);
end

function c = hex(s)
c = sscanf(s(2:end), '%2x%2x%2x', [1 3]) / 255;
end

function S = styles()
c = {
    'LS',             '#6B6B6B', 'LS',                      's',    '--'
    'UNet',           '#8DA0CB', 'UNet',                    'v',    '-'
    'UNet_Res',       '#66A3A3', 'UNet-Res',                '^',    '-'
    'Channelformer',  '#C9A227', 'Channelformer (adapted)', 'd',    '-'
    'HELENA',         '#B07AA1', 'HELENA (adapted)',        'p',    '-'
    'UniMIMO_v1',     '#9C755F', 'Initial Uni-MIMO',        'x',    '-'
    'UniMIMO_Lite',   '#1F4E9E', 'Uni-MIMO',                'o',    '-'
    'LiteOversample', '#5B8BD9', 'Uni-MIMO, balanced',      'o',    ':'
    'LMMSE',          '#111111', 'LMMSE, oracle',           'none', '-.'
    'LMMSE_train',    '#111111', 'LMMSE, training stats.',  'none', '--'
    'LMMSE_robust',   '#555555', 'LMMSE, robust',           'none', ':'
    };
S = struct();
for k = 1:size(c, 1)
    col = hex(c{k, 2});
    face = col;  if strcmp(c{k, 1}, 'LS'), face = [1 1 1]; end
    S.(c{k, 1}) = struct('color', col, 'face', face, 'label', c{k, 3}, 'marker', c{k, 4}, 'line', c{k, 5});
end
end
