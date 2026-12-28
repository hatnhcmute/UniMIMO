clear; close all; clc;

resultDir = 'Results_v2';
if strcmp(getenv('UNIMIMO_QUICK'), '1'), resultDir = 'Results_v2_QUICKTEST'; end
mainModel = 'UniMIMO_Lite';
plotModels = {'LS','UNet','UNet_Res','Channelformer_L','HELENA_L','UniMIMO_v1','UniMIMO_Lite'};
miniBatch = 16;

R = load(fullfile(resultDir, 'trainedNets.mat'));
names    = R.names;
trained  = R.trained;
cfgList  = R.cfgList;
nPer     = R.nPer;
fileNames = R.fileNames;
dataDir  = R.dataDir;
inputShape = R.inputShape;
USE_NORM = isfield(R, 'USE_NORM') && R.USE_NORM;
numCh    = inputShape(3);
nCfg     = numel(fileNames);

evalDir = getenv('UNIMIMO_EVALDIR');
FRESH = ~isempty(evalDir);
if FRESH
    dataDir   = evalDir;
    resultDir = [resultDir '_fresh'];
    if ~exist(resultDir, 'dir'), mkdir(resultDir); end
end
modelNames = [names; {'LS'}];
nM = numel(modelNames);
fprintf('Danh gia %d mang tren du lieu %s\n', numel(names), dataDir);

nParams = zeros(nM, 1);  gflops = zeros(nM, 1);  latCPU = zeros(nM, 1);  latGPU = nan(nM, 1);
hasGPU = canUseGPU();
x1 = zeros([inputShape 1], 'single');
for i = 1:numel(names)
    lg = toLayerGraph(trained.(names{i}));
    [nParams(i), f] = netComplexity(lg, inputShape);
    gflops(i) = f / 1e9;
    latCPU(i) = measureLatency(trained.(names{i}), x1, 'cpu');
    if hasGPU, latGPU(i) = measureLatency(trained.(names{i}), x1, 'gpu'); end
end
TA = table(modelNames, nParams, gflops, latCPU, latGPU, ...
    'VariableNames', {'Model','Params','GFLOPs','LatencyCPU_ms','LatencyGPU_ms'});
disp(TA);
writetable(TA, fullfile(resultDir, 'Table_A_Complexity.csv'));

offsets = [0; cumsum(nPer(:))];
tdlList = {'TDL-A','TDL-B','TDL-C','TDL-D','TDL-E'};

accCfg = zeros(nM, nCfg, 2);
accTot = zeros(nM, 3);
accTdl = containers.Map();  accDop = containers.Map();  accSnr = containers.Map();

for k = 1:nCfg
    nTx = cfgList(k,1);  nRx = cfgList(k,2);  nc = 2*nTx*nRx;
    S = load(fullfile(dataDir, fileNames{k}), 'trainData', 'trainLabels', 'metaData');
    if FRESH
        loc = 1:size(S.trainData, 5);
    else
        loc = R.idTe(R.idTe > offsets(k) & R.idTe <= offsets(k+1)) - offsets(k);
    end
    fprintf('Cau hinh %dx%d: %d mau test\n', nTx, nRx, numel(loc));
    Xt = padMIMO(S.trainData(:,:,:,:,loc),   nTx, nRx, numCh);
    Yt = padMIMO(S.trainLabels(:,:,:,:,loc), nTx, nRx, numCh);
    meta.snr = S.metaData.snr(loc);  meta.tdl = S.metaData.tdl(loc);  meta.doppler = S.metaData.doppler(loc);
    clear S

    for i = 1:nM
        if i <= numel(names)
            P = predictNorm(trained.(names{i}), Xt, USE_NORM, miniBatch);
        else
            P = Xt;
        end
        e2 = squeeze(sum(sum(sum((P(:,:,1:nc,:) - Yt(:,:,1:nc,:)).^2, 1), 2), 3));
        s2 = squeeze(sum(sum(sum(Yt(:,:,1:nc,:).^2, 1), 2), 3));
        nEl = 612 * 14 * nc;

        accCfg(i,k,:) = [sum(e2), sum(s2)];
        accTot(i,:) = accTot(i,:) + [sum(e2), sum(s2), nEl*numel(loc)];
        accTdl  = addGroup(accTdl,  i, nM, cellstr(meta.tdl), e2, s2);
        accDop  = addGroup(accDop,  i, nM, cellstr(num2str(meta.doppler)), e2, s2);
        accSnr  = addGroup(accSnr,  i, nM, cellstr(num2str(meta.snr)), e2, s2);
    end
end

nmseCfg = 10*log10(accCfg(:,:,1) ./ accCfg(:,:,2));
cfgNames = arrayfun(@(k) sprintf('C%dx%d', cfgList(k,1), cfgList(k,2)), 1:nCfg, 'UniformOutput', false);
TB = [table(modelNames, 'VariableNames', {'Model'}), array2table(nmseCfg, 'VariableNames', cfgNames), ...
      table(accTot(:,1)./accTot(:,3), 10*log10(accTot(:,1)./accTot(:,2)), 'VariableNames', {'MSE_all','NMSE_all_dB'})];
fprintf('\n--- NMSE (dB) theo cau hinh anten ---\n');  disp(TB);
writetable(TB, fullfile(resultDir, 'Table_B_PerConfig.csv'));

TC = groupTable(accTdl, modelNames, 'TDL');      writetable(TC, fullfile(resultDir, 'Table_C_PerProfile.csv'));
TD = groupTable(accDop, modelNames, 'Dop');      writetable(TD, fullfile(resultDir, 'Table_D_PerDoppler.csv'));
TE = groupTable(accSnr, modelNames, 'SNR');      writetable(TE, fullfile(resultDir, 'Table_E_PerSNR_testsplit.csv'));
fprintf('\n--- NMSE (dB) theo profile TDL ---\n');  disp(TC);
fprintf('\n--- NMSE (dB) theo Doppler (Hz) ---\n');  disp(TD);

testFiles = dir(fullfile(dataDir, 'TEST_*x*_SNR*.mat'));
if ~isempty(testFiles)
    tok = regexp(testFiles(1).name, 'TEST_(\d+)x(\d+)_SNR', 'tokens');
    tTx = str2double(tok{1}{1});  tRx = str2double(tok{1}{2});  nc = 2*tTx*tRx;
    snrVals = zeros(numel(testFiles), 1);
    for j = 1:numel(testFiles)
        snrVals(j) = str2double(regexp(testFiles(j).name, 'SNR([+-]?\d+)', 'tokens', 'once'));
    end
    [snrVals, ord] = sort(snrVals);  testFiles = testFiles(ord);

    mseSNR = zeros(nM, numel(snrVals));  nmseSNR = mseSNR;
    for j = 1:numel(testFiles)
        S = load(fullfile(dataDir, testFiles(j).name), 'testData', 'testLabels');
        Xs = padMIMO(S.testData, tTx, tRx, numCh);  Ys = padMIMO(S.testLabels, tTx, tRx, numCh);
        for i = 1:nM
            if i <= numel(names), P = predictNorm(trained.(names{i}), Xs, USE_NORM, miniBatch); else, P = Xs; end
            e = P(:,:,1:nc,:) - Ys(:,:,1:nc,:);  s = Ys(:,:,1:nc,:);
            mseSNR(i,j)  = mean(e(:).^2);
            nmseSNR(i,j) = 10*log10(sum(e(:).^2) / sum(s(:).^2));
        end
    end
    snrNames = matlab.lang.makeValidName(arrayfun(@(v) sprintf('SNR_%d', v), snrVals, 'UniformOutput', false));
    snrNames = strrep(snrNames, 'SNR__', 'SNR_m');
    TF1 = [table(modelNames, 'VariableNames', {'Model'}), array2table(mseSNR,  'VariableNames', snrNames)];
    TF2 = [table(modelNames, 'VariableNames', {'Model'}), array2table(nmseSNR, 'VariableNames', snrNames)];
    writetable(TF1, fullfile(resultDir, sprintf('Table_F_MSE_vs_SNR_%dx%d.csv',  tTx, tRx)));
    writetable(TF2, fullfile(resultDir, sprintf('Table_F_NMSE_vs_SNR_%dx%d.csv', tTx, tRx)));
    fprintf('\n--- NMSE (dB) theo SNR, %dx%d, kenh moi ---\n', tTx, tRx);  disp(TF2);

    markers = {'o','s','d','^','v','>','<','p','h','x'};
    figure('Color','w','Position',[100 100 720 520]); hold on; grid on; box on;
    for i = 1:nM
        if ~ismember(modelNames{i}, plotModels), continue; end
        lw = 1.8;  if strcmp(modelNames{i}, mainModel), lw = 3; end
        ls = '-';  if strcmp(modelNames{i}, 'LS'), ls = '--'; end
        plot(snrVals, nmseSNR(i,:), [ls markers{mod(i-1,numel(markers))+1}], 'LineWidth', lw, ...
             'MarkerSize', 8, 'DisplayName', strrep(modelNames{i}, '_', '-'));
    end
    set(gca, 'FontSize', 13, 'LineWidth', 1);
    xlabel('SNR (dB)', 'FontSize', 14);  ylabel('NMSE (dB)', 'FontSize', 14);
    title(sprintf('%d\\times%d MIMO, TDL-C, unseen test channels', tTx, tRx), 'FontSize', 13);
    legend('Location', 'southwest', 'FontSize', 12);
    exportgraphics(gcf, fullfile(resultDir, 'Fig_NMSE_vs_SNR.pdf'), 'ContentType', 'vector');
end

isNet = ~strcmp(modelNames, 'LS');
xF = gflops(isNet);  yN = TB.NMSE_all_dB(isNet);  pM = nParams(isNet);  mN = modelNames(isNet);
onP = true(size(xF));
for i = 1:numel(xF)
    for j = 1:numel(xF)
        if j ~= i && xF(j) <= xF(i) && yN(j) <= yN(i) && (xF(j) < xF(i) || yN(j) < yN(i))
            onP(i) = false; break;
        end
    end
end
[px, o] = sort(xF(onP));  py = yN(onP);  py = py(o);
figure('Color','w','Position',[100 100 760 520]); hold on; grid on; box on;
plot(px, py, '--', 'LineWidth', 2, 'Color', [0.85 0.33 0.10]);
isMain = strcmp(mN, mainModel);
sz = 40 + 400 * (pM - min(pM)) / max(1, max(pM) - min(pM));
scatter(xF(~isMain), yN(~isMain), sz(~isMain), [0.30 0.45 0.70], 'filled', 'MarkerEdgeColor', 'k', 'MarkerFaceAlpha', 0.75);
scatter(xF(isMain),  yN(isMain),  sz(isMain),  [0.80 0.15 0.15], 'filled', 'MarkerEdgeColor', 'k');
for i = 1:numel(xF)
    text(xF(i)*1.06, yN(i), sprintf('%s (%.0fK)', strrep(mN{i},'_','-'), pM(i)/1e3), 'FontSize', 11, 'FontWeight', 'bold');
end
set(gca, 'XScale', 'log', 'FontSize', 13, 'LineWidth', 1);
xlabel('GFLOPs per inference', 'FontSize', 14);
ylabel('NMSE (dB), all configurations', 'FontSize', 14);
legend({'Pareto frontier','Baselines',strrep(mainModel,'_','-')}, 'Location', 'northeast', 'FontSize', 12);
text(0.02, 0.04, 'Bubble size \propto number of parameters (value in brackets)', 'Units', 'normalized', 'FontSize', 10, 'Color', [0.3 0.3 0.3]);
exportgraphics(gcf, fullfile(resultDir, 'Fig_Pareto.pdf'), 'ContentType', 'vector');

sel = ismember(modelNames, plotModels);
figure('Color','w','Position',[100 100 900 450]);
bar(nmseCfg(sel,:).');  grid on;
set(gca, 'XTickLabel', strrep(cfgNames, 'C', ''), 'FontSize', 13);
xlabel('Antenna configuration (N_t \times N_r)', 'FontSize', 14);  ylabel('NMSE (dB)', 'FontSize', 14);
legend(strrep(modelNames(sel), '_', '-'), 'Location', 'southoutside', 'Orientation', 'horizontal', 'FontSize', 11);
exportgraphics(gcf, fullfile(resultDir, 'Fig_PerConfig.pdf'), 'ContentType', 'vector');

save(fullfile(resultDir, 'eval_results.mat'), 'TA', 'TB', 'TC', 'TD', 'TE', 'modelNames', 'nmseCfg');
fprintf('\n--- XONG. Bang va hinh trong thu muc %s ---\n', resultDir);

function s = normScale(X)
    s = sqrt(mean(X.^2, [1 2 3])) + 1e-8;
end

function P = predictNorm(net, X, useNorm, miniBatch)
    if useNorm
        s = normScale(X);
        P = predict(net, X ./ s, 'MiniBatchSize', miniBatch) .* s;
    else
        P = predict(net, X, 'MiniBatchSize', miniBatch);
    end
end

function Xp = padMIMO(H, nTx, nRx, numCh)
    [K, T, ~, ~, N] = size(H);
    Hc = reshape(H, K, T, nRx*nTx, N);
    Xp = zeros(K, T, numCh, N, 'single');
    Xp(:,:,1:2:2*nRx*nTx,:) = real(Hc);
    Xp(:,:,2:2:2*nRx*nTx,:) = imag(Hc);
end

function acc = addGroup(acc, i, nM, keys, e2, s2)
    keys = strtrim(keys);
    u = unique(keys);
    for q = 1:numel(u)
        m = strcmp(keys, u{q});
        if ~isKey(acc, u{q}), acc(u{q}) = zeros(nM, 2); end
        v = acc(u{q});  v(i,:) = v(i,:) + [sum(e2(m)), sum(s2(m))];  acc(u{q}) = v;
    end
end

function T = groupTable(acc, modelNames, prefix)
    k = keys(acc);
    num = str2double(k);
    if all(~isnan(num)), [~, o] = sort(num); else, [~, o] = sort(k); end
    k = k(o);
    vals = zeros(numel(modelNames), numel(k));
    for q = 1:numel(k)
        v = acc(k{q});  vals(:,q) = 10*log10(v(:,1) ./ v(:,2));
    end
    colNames = matlab.lang.makeValidName(strcat(prefix, '_', strrep(k, '-', 'm')));
    T = [table(modelNames, 'VariableNames', {'Model'}), array2table(vals, 'VariableNames', colNames)];
end

function lg = toLayerGraph(net)
    if isa(net, 'SeriesNetwork'), lg = layerGraph(net.Layers); else, lg = layerGraph(net); end
end

function [nParams, flops] = netComplexity(lgraph, inputShape)
    isReg = arrayfun(@(l) isa(l, 'nnet.cnn.layer.RegressionOutputLayer'), lgraph.Layers);
    lg = removeLayers(lgraph, {lgraph.Layers(isReg).Name});
    net = dlnetwork(lg);
    nParams = sum(cellfun(@numel, net.Learnables.Value));
    L = net.Layers;
    isConv2 = arrayfun(@(l) isa(l,'nnet.cnn.layer.Convolution2DLayer') || ...
                            isa(l,'nnet.cnn.layer.GroupedConvolution2DLayer'), L);
    isTr    = arrayfun(@(l) isa(l,'nnet.cnn.layer.TransposedConvolution2DLayer'), L);
    isConv1 = arrayfun(@(l) isa(l,'nnet.cnn.layer.Convolution1DLayer'), L);
    isAtt   = arrayfun(@(l) isa(l,'nnet.cnn.layer.SelfAttentionLayer'), L);
    sel = find(isConv2 | isTr | isConv1 | isAtt);
    names = {L(sel).Name};
    x = dlarray(zeros([inputShape 1], 'single'), 'SSCB');
    outs = cell(1, numel(names));
    [outs{:}] = forward(net, x, 'Outputs', names);
    macs = 0;
    for j = 1:numel(sel)
        l = L(sel(j));  o = size(outs{j});
        if isConv2(sel(j))
            macs = macs + o(1) * o(2) * numel(l.Weights);
        elseif isTr(sel(j))
            macs = macs + o(1) * o(2) * numel(l.Weights) / prod(l.Stride);
        elseif isConv1(sel(j))
            macs = macs + o(1) * numel(l.Weights);
        else
            len = o(1);  w = 0;
            for pn = {'QueryWeights','KeyWeights','ValueWeights','OutputWeights'}
                if isprop(l, pn{1}), w = w + numel(l.(pn{1})); end
            end
            if isprop(l, 'NumKeyChannels'), dk = l.NumKeyChannels;
            elseif isprop(l, 'NumQueryChannels'), dk = l.NumQueryChannels;
            else, dk = size(l.QueryWeights, 1); end
            macs = macs + len * w + 2 * len^2 * dk;
        end
    end
    flops = 2 * macs;
end
function ms = measureLatency(net, x1, env)
    for k = 1:10, predict(net, x1, 'ExecutionEnvironment', env); end
    t = tic;
    for k = 1:100, predict(net, x1, 'ExecutionEnvironment', env); end
    ms = toc(t) / 100 * 1000;
end
