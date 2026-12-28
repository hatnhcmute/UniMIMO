clear; close all; clc;

QUICK_TEST = true;
if ~isempty(getenv('UNIMIMO_QUICK'))
    QUICK_TEST = strcmp(getenv('UNIMIMO_QUICK'), '1');
end
RUN_PER_CONFIG_ABLATION = false;
if ~isempty(getenv('UNIMIMO_PERCFG'))
    RUN_PER_CONFIG_ABLATION = strcmp(getenv('UNIMIMO_PERCFG'), '1');
end

if QUICK_TEST
    dataDir = 'Dataset_v2_QUICKTEST';  maxEpochs = 2;
else
    dataDir = 'Dataset_v2';            maxEpochs = 50;
end
resultDir = 'Results_v2';
if QUICK_TEST, resultDir = 'Results_v2_QUICKTEST'; end

MIN_TRAIN_SNR = -10;
if QUICK_TEST, MIN_TRAIN_SNR = -Inf; end
USE_NORM = true;

MODELS_TO_TRAIN = {};
RESUME = true;
if ~exist(resultDir, 'dir'), mkdir(resultDir); end

rng(42);
maxTx = 8;  maxRx = 8;
numCh = maxTx * maxRx * 2;
inputShape = [612, 14, numCh];
miniBatch = 16;

files = dir(fullfile(dataDir, 'MIMO_*x*.mat'));
if isempty(files), error('Khong tim thay du lieu trong %s', dataDir); end

nPer = zeros(numel(files), 1);  cfgList = zeros(numel(files), 2);
for k = 1:numel(files)
    tok = regexp(files(k).name, 'MIMO_(\d+)x(\d+)', 'tokens');
    cfgList(k,:) = [str2double(tok{1}{1}), str2double(tok{1}{2})];
    m = matfile(fullfile(dataDir, files(k).name));
    sz = size(m, 'trainData');  nPer(k) = sz(end);
end
Ntot = sum(nPer);
fprintf('Tong so mau: %d (%d cau hinh)\n', Ntot, numel(files));

X = zeros([inputShape Ntot], 'single');
Y = zeros([inputShape Ntot], 'single');
cfgIdx = zeros(Ntot, 1);  snrAll = zeros(Ntot, 1);
pos = 0;
for k = 1:numel(files)
    nTx = cfgList(k,1);  nRx = cfgList(k,2);
    fprintf('Doc %s ...\n', files(k).name);
    S = load(fullfile(dataDir, files(k).name), 'trainData', 'trainLabels', 'metaData');
    ii = pos + (1:nPer(k));
    X(:,:,:,ii) = padMIMO(S.trainData,   nTx, nRx, numCh);
    Y(:,:,:,ii) = padMIMO(S.trainLabels, nTx, nRx, numCh);
    cfgIdx(ii) = k;  snrAll(ii) = S.metaData.snr;
    pos = pos + nPer(k);
    clear S
end

idTr = [];  idVa = [];  idTe = [];
for k = 1:numel(files)
    ii = find(cfgIdx == k & snrAll >= MIN_TRAIN_SNR);  ii = ii(randperm(numel(ii)));
    nTr = round(0.8 * numel(ii));  nVa = round(0.1 * numel(ii));
    idTr = [idTr; ii(1:nTr)];
    idVa = [idVa; ii(nTr+1:nTr+nVa)];
    idTe = [idTe; ii(nTr+nVa+1:end)];
end
XTr = X(:,:,:,idTr);  YTr = Y(:,:,:,idTr);
XVa = X(:,:,:,idVa);  YVa = Y(:,:,:,idVa);
XTe = X(:,:,:,idTe);  YTe = Y(:,:,:,idTe);  cfgTe = cfgIdx(idTe);
clear X Y
if USE_NORM
    sTr = normScale(XTr);  XTr = XTr ./ sTr;  YTr = YTr ./ sTr;
    sVa = normScale(XVa);  XVa = XVa ./ sVa;  YVa = YVa ./ sVa;
end
fprintf('Train/Val/Test = %d / %d / %d mau\n', numel(idTr), numel(idVa), numel(idTe));

networks = struct();
networks.ResNet        = getResNetMIMO(inputShape);
networks.MobileNet     = getMobileNetMIMO(inputShape);
networks.DeepLabV3     = getDeepLabV3MIMO(inputShape);
networks.UNet          = getStandardUNetMIMO(inputShape, false);
networks.UNet_Res      = getStandardUNetMIMO(inputShape, true);
if exist('selfAttentionLayer', 'file')
    networks.Channelformer   = getChannelformer(inputShape);
    networks.HELENA          = getHELENA(inputShape);
    networks.Channelformer_L = getChannelformer(inputShape, 32, 32);
    networks.HELENA_L        = getHELENA(inputShape, 32);
else
    warning('MATLAB nay chua co selfAttentionLayer (can R2023a+): bo qua Channelformer va HELENA.');
end
networks.UniMIMO_v1    = getUniMIMO_v1(inputShape);
networks.UniMIMO_Lite  = getUniMIMO_Lite(inputShape, struct('aspp',1,'attn',1,'res',1));
networks.Lite_noASPP   = getUniMIMO_Lite(inputShape, struct('aspp',0,'attn',1,'res',1));
networks.Lite_noAttn   = getUniMIMO_Lite(inputShape, struct('aspp',1,'attn',0,'res',1));
networks.Lite_noRes    = getUniMIMO_Lite(inputShape, struct('aspp',1,'attn',1,'res',0));
if ~isempty(MODELS_TO_TRAIN)
    networks = rmfield(networks, setdiff(fieldnames(networks), MODELS_TO_TRAIN));
end
names = fieldnames(networks);

itersPerEpoch = floor(numel(idTr) / miniBatch);
options = makeOptions(XVa, YVa, maxEpochs, miniBatch, itersPerEpoch);

ckDir = fullfile(resultDir, 'checkpoints');
if ~exist(ckDir, 'dir'), mkdir(ckDir); end
trained = struct();  trainTime = zeros(numel(names), 1);  trainInfo = struct();
for i = 1:numel(names)
    ckFile = fullfile(ckDir, ['net_' names{i} '.mat']);
    if RESUME && exist(ckFile, 'file')
        C = load(ckFile);
        trained.(names{i}) = C.net;  trainTime(i) = C.tmin;  trainInfo.(names{i}) = C.info;
        fprintf('\n=== %s: da co checkpoint, bo qua huan luyen ===\n', names{i});
        continue;
    end
    fprintf('\n=== Huan luyen %s (%s) ===\n', names{i}, datestr(now));
    rng(42);
    t0 = tic;
    [net, info] = trainNetwork(XTr, YTr, networks.(names{i}), options);
    tmin = toc(t0) / 60;
    trained.(names{i}) = net;  trainTime(i) = tmin;  trainInfo.(names{i}) = info;
    save(ckFile, 'net', 'info', 'tmin', '-v7.3');
    vr = info.ValidationRMSE(~isnan(info.ValidationRMSE));
    fprintf('==> %s: %.1f phut, %d vong lap, Val RMSE dau/cuoi/tot nhat = %.4f / %.4f / %.4f\n', ...
        names{i}, tmin, numel(info.TrainingLoss), vr(1), vr(end), min(vr));
end
clear XTr YTr

fileNames = {files.name};
save(fullfile(resultDir, 'trainedNets.mat'), 'trained', 'networks', 'names', 'trainTime', ...
     'idTr', 'idVa', 'idTe', 'cfgIdx', 'cfgList', 'nPer', 'fileNames', 'dataDir', 'inputShape', ...
     'USE_NORM', 'MIN_TRAIN_SNR', 'trainInfo', 'maxEpochs', '-v7.3');
fprintf('Da luu cac mang vao %s\n', fullfile(resultDir, 'trainedNets.mat'));

nParams = zeros(numel(names), 1);  gflops = zeros(numel(names), 1);  latMs = zeros(numel(names), 1);
for i = 1:numel(names)
    [nParams(i), f] = netComplexity(networks.(names{i}), inputShape);
    gflops(i) = f / 1e9;
    latMs(i) = measureLatency(trained.(names{i}), XTe(:,:,:,1));
end

nCfg = numel(files);
nmseCfg = zeros(numel(names) + 1, nCfg);
mseAll  = zeros(numel(names) + 1, 1);  nmseAll = zeros(numel(names) + 1, 1);
preds = cell(numel(names), 1);
for i = 1:numel(names)
    preds{i} = predictNorm(trained.(names{i}), XTe, USE_NORM, miniBatch);
end
for i = 1:numel(names) + 1
    if i <= numel(names), P = preds{i}; else, P = XTe; end
    errSum = 0;  sigSum = 0;  nElem = 0;
    for k = 1:nCfg
        ii = (cfgTe == k);
        nc = 2 * cfgList(k,1) * cfgList(k,2);
        e = P(:,:,1:nc,ii) - YTe(:,:,1:nc,ii);
        s = YTe(:,:,1:nc,ii);
        nmseCfg(i,k) = 10*log10(sum(e(:).^2) / sum(s(:).^2));
        errSum = errSum + sum(e(:).^2);  sigSum = sigSum + sum(s(:).^2);  nElem = nElem + numel(e);
    end
    mseAll(i)  = errSum / nElem;
    nmseAll(i) = 10*log10(errSum / sigSum);
end

modelNames = [names; {'LS'}];
cfgNames = arrayfun(@(k) sprintf('NMSE_%dx%d_dB', cfgList(k,1), cfgList(k,2)), 1:nCfg, 'UniformOutput', false);
T = table(modelNames, [nParams; 0], [gflops; 0], [latMs; 0], [trainTime; 0], mseAll, nmseAll, ...
    'VariableNames', {'Model','Params','GFLOPs','Latency_ms','TrainTime_min','MSE','NMSE_dB'});
T = [T, array2table(nmseCfg, 'VariableNames', cfgNames)];
disp(T);
writetable(T, fullfile(resultDir, 'Table_Complexity_Accuracy.csv'));

testFiles = dir(fullfile(dataDir, 'TEST_*x*_SNR*.mat'));
if ~isempty(testFiles)
    tok = regexp(testFiles(1).name, 'TEST_(\d+)x(\d+)_SNR', 'tokens');
    tTx = str2double(tok{1}{1});  tRx = str2double(tok{1}{2});  nc = 2*tTx*tRx;
    snrVals = zeros(numel(testFiles), 1);
    for j = 1:numel(testFiles)
        snrVals(j) = str2double(regexp(testFiles(j).name, 'SNR([+-]?\d+)', 'tokens', 'once'));
    end
    [snrVals, ord] = sort(snrVals);  testFiles = testFiles(ord);

    mseSNR = zeros(numel(names) + 1, numel(snrVals));  nmseSNR = mseSNR;
    for j = 1:numel(testFiles)
        S = load(fullfile(dataDir, testFiles(j).name), 'testData', 'testLabels');
        Xs = padMIMO(S.testData, tTx, tRx, numCh);  Ys = padMIMO(S.testLabels, tTx, tRx, numCh);
        for i = 1:numel(names) + 1
            if i <= numel(names), P = predictNorm(trained.(names{i}), Xs, USE_NORM, miniBatch); else, P = Xs; end
            e = P(:,:,1:nc,:) - Ys(:,:,1:nc,:);  s = Ys(:,:,1:nc,:);
            mseSNR(i,j)  = mean(e(:).^2);
            nmseSNR(i,j) = 10*log10(sum(e(:).^2) / sum(s(:).^2));
        end
    end
    snrNames = arrayfun(@(v) sprintf('SNR_%+d', v), snrVals, 'UniformOutput', false);
    snrNames = strrep(strrep(snrNames, '+', 'p'), '-', 'm');
    T_snr_mse  = [table(modelNames, 'VariableNames', {'Model'}), array2table(mseSNR,  'VariableNames', snrNames)];
    T_snr_nmse = [table(modelNames, 'VariableNames', {'Model'}), array2table(nmseSNR, 'VariableNames', snrNames)];
    disp(T_snr_nmse);
    writetable(T_snr_mse,  fullfile(resultDir, sprintf('Table_MSE_vs_SNR_%dx%d.csv', tTx, tRx)));
    writetable(T_snr_nmse, fullfile(resultDir, sprintf('Table_NMSE_vs_SNR_%dx%d.csv', tTx, tRx)));

    showModels = {'LS','UNet','DeepLabV3','UniMIMO_v1','UniMIMO_Lite'};
    markers = {'o','s','d','^','v','>','<','p','h','x'};
    figure('Color','w','Position',[100 100 720 520]); hold on; grid on; box on;
    for i = 1:numel(modelNames)
        if ~ismember(modelNames{i}, showModels), continue; end
        lw = 1.8;  if strcmp(modelNames{i}, 'UniMIMO_Lite'), lw = 2.8; end
        plot(snrVals, nmseSNR(i,:), ['-' markers{mod(i-1,numel(markers))+1}], 'LineWidth', lw, ...
            'MarkerSize', 8, 'DisplayName', strrep(modelNames{i}, '_', '-'));
    end
    set(gca, 'FontSize', 13, 'LineWidth', 1);
    xlabel('SNR (dB)', 'FontSize', 14);
    ylabel('NMSE (dB)', 'FontSize', 14);
    title(sprintf('%dx%d MIMO, TDL-C, test set with unseen channels', tTx, tRx), 'FontSize', 13);
    legend('Location', 'southwest', 'FontSize', 12);
    exportgraphics(gcf, fullfile(resultDir, 'Fig_NMSE_vs_SNR.pdf'), 'ContentType', 'vector');
end

if RUN_PER_CONFIG_ABLATION
    fprintf('\n=== Ablation: 9 mo hinh rieng (khong Universal Padding) ===\n');
    nmseSep = zeros(1, nCfg);  paramsSep = zeros(1, nCfg);
    for k = 1:nCfg
        nTx = cfgList(k,1);  nRx = cfgList(k,2);  nc = 2*nTx*nRx;
        S = load(fullfile(dataDir, files(k).name), 'trainData', 'trainLabels');
        Xk = padMIMO(S.trainData, nTx, nRx, nc);  Yk = padMIMO(S.trainLabels, nTx, nRx, nc);
        if USE_NORM, sk = normScale(Xk);  Xk = Xk ./ sk;  Yk = Yk ./ sk; end
        ii = find(cfgIdx == k);
        [~, locTr] = ismember(idTr(cfgIdx(idTr) == k), ii);
        [~, locVa] = ismember(idVa(cfgIdx(idVa) == k), ii);
        lg = getUniMIMO_Lite([612 14 nc], struct('aspp',1,'attn',1,'res',1));
        ckK = fullfile(ckDir, sprintf('net_PerConfig_%dx%d.mat', nTx, nRx));
        if RESUME && exist(ckK, 'file')
            C = load(ckK);  netK = C.netK;
            fprintf('--- %dx%d: da co checkpoint ---\n', nTx, nRx);
        else
            fprintf('--- Huan luyen mo hinh rieng cho %dx%d (%s) ---\n', nTx, nRx, datestr(now));
            optK = makeOptions(Xk(:,:,:,locVa), Yk(:,:,:,locVa), maxEpochs, miniBatch, max(1, floor(numel(locTr)/miniBatch)));
            rng(42);
            netK = trainNetwork(Xk(:,:,:,locTr), Yk(:,:,:,locTr), lg, optK);
            save(ckK, 'netK', '-v7.3');
        end
        P = predictNorm(netK, XTe(:,:,1:nc,cfgTe == k), USE_NORM, miniBatch);
        e = P - YTe(:,:,1:nc,cfgTe == k);  s = YTe(:,:,1:nc,cfgTe == k);
        nmseSep(k) = 10*log10(sum(e(:).^2) / sum(s(:).^2));
        paramsSep(k) = netComplexity(lg, [612 14 nc]);
        clear S Xk Yk
    end
    T_sep = table(cfgNames.', nmseSep.', nmseCfg(strcmp(names,'UniMIMO_Lite'),:).', ...
        'VariableNames', {'Config','NMSE_9models_dB','NMSE_UniMIMO_Lite_dB'});
    disp(T_sep);
    fprintf('Tong tham so 9 mo hinh rieng: %d  |  Uni-MIMO-Lite (1 mo hinh): %d\n', ...
        sum(paramsSep), nParams(strcmp(names,'UniMIMO_Lite')));
    writetable(T_sep, fullfile(resultDir, 'Table_Ablation_PerConfig.csv'));
end

save(fullfile(resultDir, 'results.mat'), 'T', 'names', 'nParams', 'gflops', 'latMs', ...
     'nmseCfg', 'cfgList', 'idTr', 'idVa', 'idTe', '-v7.3');
fprintf('\n--- XONG. Ket qua trong thu muc %s ---\n', resultDir);

function options = makeOptions(XVa, YVa, maxEpochs, miniBatch, itersPerEpoch)
    options = trainingOptions('adam', ...
        'MaxEpochs', maxEpochs, ...
        'MiniBatchSize', miniBatch, ...
        'InitialLearnRate', 1e-3, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.1, ...
        'LearnRateDropPeriod', 20, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {XVa, YVa}, ...
        'ValidationFrequency', max(1, itersPerEpoch), ...
        'ValidationPatience', 8, ...
        'OutputNetwork', 'best-validation-loss', ...
        'Plots', 'none', ...
        'Verbose', true, 'VerboseFrequency', max(1, itersPerEpoch));
end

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
function ms = measureLatency(net, x1)
    for k = 1:10, predict(net, x1); end
    t = tic;
    for k = 1:100, predict(net, x1); end
    ms = toc(t) / 100 * 1000;
end

function lgraph = getUniMIMO_v1(inputShape)
    numOut = inputShape(3);  numF = 72;
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, imageInputLayer(inputShape, 'Name', 'Input', 'Normalization', 'none'));
    lgraph = addLayers(lgraph, [convolution2dLayer(3, numF, 'Padding', 'same', 'Name', 'Enc_Conv1')
                                batchNormalizationLayer('Name', 'BN1')
                                reluLayer('Name', 'Relu1')]);
    lgraph = addLayers(lgraph, [convolution2dLayer(3, numF, 'Padding', 'same', 'Stride', 2, 'Name', 'Down_Conv')
                                reluLayer('Name', 'Relu_Down')]);
    lgraph = addLayers(lgraph, convolution2dLayer(1, numF/2, 'Name', 'ASPP_1x1'));
    lgraph = addLayers(lgraph, [groupedConvolution2dLayer(3, 1, 'channel-wise', 'Padding', 'same', 'DilationFactor', 6, 'Name', 'ASPP_D6')
                                convolution2dLayer(1, numF/2, 'Name', 'ASPP_D6_PW')]);
    lgraph = addLayers(lgraph, concatenationLayer(3, 2, 'Name', 'ASPP_Concat'));
    lgraph = addLayers(lgraph, [globalAveragePooling2dLayer('Name', 'Global_Pool')
                                convolution2dLayer(1, numF, 'Name', 'Global_Context_PW')
                                sigmoidLayer('Name', 'Global_Sigmoid')]);
    lgraph = addLayers(lgraph, multiplicationLayer(2, 'Name', 'Global_Attention'));
    lgraph = addLayers(lgraph, resize2dLayer('Name', 'Up_Resize', 'GeometricTransformMode', 'half-pixel', ...
                                             'Method', 'bilinear', 'OutputSize', inputShape(1:2)));
    lgraph = addLayers(lgraph, concatenationLayer(3, 2, 'Name', 'Skip_Merge'));
    lgraph = addLayers(lgraph, [convolution2dLayer(3, numF, 'Padding', 'same', 'Name', 'Refine_Conv')
                                batchNormalizationLayer('Name', 'Final_BN')
                                reluLayer('Name', 'Final_Relu')
                                convolution2dLayer(1, numOut, 'Name', 'Final_Proj')
                                regressionLayer('Name', 'Output')]);
    lgraph = connectLayers(lgraph, 'Input', 'Enc_Conv1');
    lgraph = connectLayers(lgraph, 'Relu1', 'Down_Conv');
    lgraph = connectLayers(lgraph, 'Relu_Down', 'ASPP_1x1');
    lgraph = connectLayers(lgraph, 'Relu_Down', 'ASPP_D6');
    lgraph = connectLayers(lgraph, 'ASPP_1x1', 'ASPP_Concat/in1');
    lgraph = connectLayers(lgraph, 'ASPP_D6_PW', 'ASPP_Concat/in2');
    lgraph = connectLayers(lgraph, 'Relu_Down', 'Global_Pool');
    lgraph = connectLayers(lgraph, 'ASPP_Concat', 'Global_Attention/in1');
    lgraph = connectLayers(lgraph, 'Global_Sigmoid', 'Global_Attention/in2');
    lgraph = connectLayers(lgraph, 'Global_Attention', 'Up_Resize');
    lgraph = connectLayers(lgraph, 'Up_Resize', 'Skip_Merge/in1');
    lgraph = connectLayers(lgraph, 'Relu1', 'Skip_Merge/in2');
    lgraph = connectLayers(lgraph, 'Skip_Merge', 'Refine_Conv');
end

function lgraph = getUniMIMO_Lite(inputShape, opt)
    numOut = inputShape(3);  numF = 72;
    if opt.res, wInit = 'zeros'; else, wInit = 'glorot'; end
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, imageInputLayer(inputShape, 'Name', 'Input', 'Normalization', 'none'));
    lgraph = addLayers(lgraph, [groupedConvolution2dLayer(3, 1, 'channel-wise', 'Padding', 'same', 'Name', 'Enc_DW')
                                convolution2dLayer(1, numF, 'Name', 'Enc_PW')
                                batchNormalizationLayer('Name', 'BN1')
                                reluLayer('Name', 'Relu1')]);
    lgraph = addLayers(lgraph, [groupedConvolution2dLayer(3, 1, 'channel-wise', 'Padding', 'same', 'Stride', 2, 'Name', 'Down_DW')
                                convolution2dLayer(1, numF, 'Name', 'Down_PW')
                                reluLayer('Name', 'Relu_Down')]);
    lgraph = connectLayers(lgraph, 'Input', 'Enc_DW');
    lgraph = connectLayers(lgraph, 'Relu1', 'Down_DW');

    if opt.aspp
        lgraph = addLayers(lgraph, convolution2dLayer(1, numF/2, 'Name', 'ASPP_1x1'));
        lgraph = addLayers(lgraph, [groupedConvolution2dLayer(3, 1, 'channel-wise', 'Padding', 'same', 'DilationFactor', 6, 'Name', 'ASPP_D6')
                                    convolution2dLayer(1, numF/2, 'Name', 'ASPP_D6_PW')]);
        lgraph = addLayers(lgraph, concatenationLayer(3, 2, 'Name', 'ASPP_Concat'));
        lgraph = connectLayers(lgraph, 'Relu_Down', 'ASPP_1x1');
        lgraph = connectLayers(lgraph, 'Relu_Down', 'ASPP_D6');
        lgraph = connectLayers(lgraph, 'ASPP_1x1', 'ASPP_Concat/in1');
        lgraph = connectLayers(lgraph, 'ASPP_D6_PW', 'ASPP_Concat/in2');
        feat = 'ASPP_Concat';
    else
        lgraph = addLayers(lgraph, convolution2dLayer(3, numF, 'Padding', 'same', 'Name', 'Plain_Conv'));
        lgraph = connectLayers(lgraph, 'Relu_Down', 'Plain_Conv');
        feat = 'Plain_Conv';
    end

    if opt.attn
        lgraph = addLayers(lgraph, [globalAveragePooling2dLayer('Name', 'Global_Pool')
                                    convolution2dLayer(1, numF, 'Name', 'Global_Context_PW')
                                    sigmoidLayer('Name', 'Global_Sigmoid')]);
        lgraph = addLayers(lgraph, multiplicationLayer(2, 'Name', 'Global_Attention'));
        lgraph = connectLayers(lgraph, 'Relu_Down', 'Global_Pool');
        lgraph = connectLayers(lgraph, feat, 'Global_Attention/in1');
        lgraph = connectLayers(lgraph, 'Global_Sigmoid', 'Global_Attention/in2');
        feat = 'Global_Attention';
    end

    lgraph = addLayers(lgraph, resize2dLayer('Name', 'Up_Resize', 'GeometricTransformMode', 'half-pixel', ...
                                             'Method', 'bilinear', 'OutputSize', inputShape(1:2)));
    lgraph = addLayers(lgraph, concatenationLayer(3, 2, 'Name', 'Skip_Merge'));
    lgraph = addLayers(lgraph, [groupedConvolution2dLayer(3, 1, 'channel-wise', 'Padding', 'same', 'Name', 'Refine_DW')
                                convolution2dLayer(1, numF, 'Name', 'Refine_PW')
                                batchNormalizationLayer('Name', 'Final_BN')
                                reluLayer('Name', 'Final_Relu')
                                convolution2dLayer(1, numOut, 'Name', 'Final_Proj', ...
                                    'WeightsInitializer', wInit)]);
    lgraph = addLayers(lgraph, regressionLayer('Name', 'Output'));
    lgraph = connectLayers(lgraph, feat, 'Up_Resize');
    lgraph = connectLayers(lgraph, 'Up_Resize', 'Skip_Merge/in1');
    lgraph = connectLayers(lgraph, 'Relu1', 'Skip_Merge/in2');
    lgraph = connectLayers(lgraph, 'Skip_Merge', 'Refine_DW');

    if opt.res
        lgraph = addLayers(lgraph, additionLayer(2, 'Name', 'Res_Add'));
        lgraph = connectLayers(lgraph, 'Final_Proj', 'Res_Add/in1');
        lgraph = connectLayers(lgraph, 'Input', 'Res_Add/in2');
        lgraph = connectLayers(lgraph, 'Res_Add', 'Output');
    else
        lgraph = connectLayers(lgraph, 'Final_Proj', 'Output');
    end
end

function lgraph = getHELENA(inputShape, C)
    if nargin < 2, C = 8; end
    numOut = inputShape(3);  D = 64;  P = 12;  T = inputShape(2);
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, [imageInputLayer(inputShape, 'Name', 'in', 'Normalization', 'none')
        convolution2dLayer([12 2], C, 'Padding', 'same', 'Name', 'h_conv1')
        reluLayer('Name', 'h_relu1')
        convolution2dLayer([6 7], C, 'Padding', 'same', 'Name', 'h_conv2')
        reluLayer('Name', 'h_relu2')
        dropoutLayer(0.1, 'Name', 'h_drop')
        convolution2dLayer([P T], D, 'Stride', [P T], 'Name', 'h_patch')
        sscbToScbLayer('h_toSeq')
        selfAttentionLayer(4, D, 'Name', 'h_mhsa')]);
    lgraph = addLayers(lgraph, [additionLayer(2, 'Name', 'h_add1')
        layerNormalizationLayer('Name', 'h_ln1')
        scbToSscbLayer('h_toImg')]);
    lgraph = addLayers(lgraph, [globalAveragePooling2dLayer('Name', 'h_gap')
        convolution2dLayer(1, D/4, 'Name', 'h_se1')
        reluLayer('Name', 'h_se_relu')
        convolution2dLayer(1, D, 'Name', 'h_se2')
        sigmoidLayer('Name', 'h_se_sig')]);
    lgraph = addLayers(lgraph, [multiplicationLayer(2, 'Name', 'h_se_mul')
        transposedConv2dLayer([P T], C, 'Stride', [P T], 'Name', 'h_head')
        convolution2dLayer(1, numOut, 'Name', 'h_out', 'WeightsInitializer', 'zeros')]);
    lgraph = addLayers(lgraph, [additionLayer(2, 'Name', 'h_res')
        regressionLayer('Name', 'out')]);
    lgraph = connectLayers(lgraph, 'h_mhsa', 'h_add1/in1');
    lgraph = connectLayers(lgraph, 'h_toSeq', 'h_add1/in2');
    lgraph = connectLayers(lgraph, 'h_toImg', 'h_gap');
    lgraph = connectLayers(lgraph, 'h_toImg', 'h_se_mul/in1');
    lgraph = connectLayers(lgraph, 'h_se_sig', 'h_se_mul/in2');
    lgraph = connectLayers(lgraph, 'h_out', 'h_res/in1');
    lgraph = connectLayers(lgraph, 'in', 'h_res/in2');
end

function lgraph = getChannelformer(inputShape, E, F)
    if nargin < 2, E = 16; end
    if nargin < 3, F = 16; end
    numOut = inputShape(3);  D = 64;  P = 4;  T = inputShape(2);
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, [imageInputLayer(inputShape, 'Name', 'in', 'Normalization', 'none')
        convolution2dLayer(1, E, 'Name', 'c_reduce')
        convolution2dLayer([P T], D, 'Stride', [P T], 'Name', 'c_embed')
        sscbToScbLayer('c_toSeq')
        selfAttentionLayer(4, D, 'Name', 'c_mhsa')]);
    lgraph = addLayers(lgraph, [additionLayer(2, 'Name', 'c_add1')
        layerNormalizationLayer('Name', 'c_ln1')]);
    lgraph = addLayers(lgraph, [convolution1dLayer(1, 2*D, 'Name', 'c_ff1')
        reluLayer('Name', 'c_ff_relu')
        convolution1dLayer(1, D, 'Name', 'c_ff2')]);
    lgraph = addLayers(lgraph, [additionLayer(2, 'Name', 'c_add2')
        layerNormalizationLayer('Name', 'c_ln2')
        scbToSscbLayer('c_toImg')
        transposedConv2dLayer([P T], F, 'Stride', [P T], 'Name', 'c_up')
        reluLayer('Name', 'c_up_relu')]);
    for b = 1:2
        pre = sprintf('c_rb%d_', b);
        lgraph = addLayers(lgraph, [convolution2dLayer(3, F, 'Padding', 'same', 'Name', [pre 'conv1'])
            reluLayer('Name', [pre 'relu'])
            convolution2dLayer(3, F, 'Padding', 'same', 'Name', [pre 'conv2'])]);
        lgraph = addLayers(lgraph, additionLayer(2, 'Name', [pre 'add']));
        lgraph = connectLayers(lgraph, [pre 'conv2'], [pre 'add/in1']);
    end
    lgraph = connectLayers(lgraph, 'c_up_relu', 'c_rb1_conv1');
    lgraph = connectLayers(lgraph, 'c_up_relu', 'c_rb1_add/in2');
    lgraph = connectLayers(lgraph, 'c_rb1_add', 'c_rb2_conv1');
    lgraph = connectLayers(lgraph, 'c_rb1_add', 'c_rb2_add/in2');
    lgraph = addLayers(lgraph, [convolution2dLayer(1, numOut, 'Name', 'c_out', 'WeightsInitializer', 'zeros')
        additionLayer(2, 'Name', 'c_res')
        regressionLayer('Name', 'out')]);
    lgraph = connectLayers(lgraph, 'c_rb2_add', 'c_out');
    lgraph = connectLayers(lgraph, 'in', 'c_res/in2');
    lgraph = connectLayers(lgraph, 'c_mhsa', 'c_add1/in1');
    lgraph = connectLayers(lgraph, 'c_toSeq', 'c_add1/in2');
    lgraph = connectLayers(lgraph, 'c_ln1', 'c_ff1');
    lgraph = connectLayers(lgraph, 'c_ff2', 'c_add2/in1');
    lgraph = connectLayers(lgraph, 'c_ln1', 'c_add2/in2');
end

function lgraph = getStandardUNetMIMO(inputShape, useRes)
    if nargin < 2, useRes = false; end
    numOut = inputShape(3);
    if useRes, wInit = 'zeros'; else, wInit = 'glorot'; end
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, [imageInputLayer(inputShape, 'Name', 'in', 'Normalization', 'none')
                                convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'enc1')
                                reluLayer('Name', 'relu1')
                                maxPooling2dLayer([2 1], 'Stride', [2 1], 'Name', 'pool1')
                                convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'enc2')
                                reluLayer('Name', 'relu2')
                                transposedConv2dLayer([2 1], 64, 'Stride', [2 1], 'Name', 'up1')]);
    lgraph = addLayers(lgraph, concatenationLayer(3, 2, 'Name', 'cat1'));
    lgraph = addLayers(lgraph, [convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'dec1')
                                reluLayer('Name', 'relu_dec1')
                                convolution2dLayer(1, numOut, 'Name', 'f', 'WeightsInitializer', wInit)]);
    lgraph = addLayers(lgraph, regressionLayer('Name', 'out'));
    lgraph = connectLayers(lgraph, 'up1', 'cat1/in1');
    lgraph = connectLayers(lgraph, 'relu1', 'cat1/in2');
    lgraph = connectLayers(lgraph, 'cat1', 'dec1');
    if useRes
        lgraph = addLayers(lgraph, additionLayer(2, 'Name', 'res_add'));
        lgraph = connectLayers(lgraph, 'f', 'res_add/in1');
        lgraph = connectLayers(lgraph, 'in', 'res_add/in2');
        lgraph = connectLayers(lgraph, 'res_add', 'out');
    else
        lgraph = connectLayers(lgraph, 'f', 'out');
    end
end

function lgraph = getResNetMIMO(inputShape)
    numOut = inputShape(3);
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, [imageInputLayer(inputShape, 'Name', 'in', 'Normalization', 'none')
                                convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'c0')
                                batchNormalizationLayer('Name', 'bn0')
                                reluLayer('Name', 'r0')
                                convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'c1')
                                batchNormalizationLayer('Name', 'bn1')
                                reluLayer('Name', 'r1')
                                convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'c2')
                                batchNormalizationLayer('Name', 'bn2')]);
    lgraph = addLayers(lgraph, [additionLayer(2, 'Name', 'add')
                                reluLayer('Name', 'r2')
                                convolution2dLayer(1, numOut, 'Name', 'f')
                                regressionLayer('Name', 'out')]);
    lgraph = connectLayers(lgraph, 'bn2', 'add/in1');
    lgraph = connectLayers(lgraph, 'r0', 'add/in2');
end

function lgraph = getMobileNetMIMO(inputShape)
    numOut = inputShape(3);
    layers = [
        imageInputLayer(inputShape, 'Name', 'in', 'Normalization', 'none')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'c0')
        batchNormalizationLayer('Name', 'bn0')
        reluLayer('Name', 'r0')
        groupedConvolution2dLayer(3, 1, 'channel-wise', 'Padding', 'same', 'Name', 'dw')
        batchNormalizationLayer('Name', 'bn_dw')
        reluLayer('Name', 'r_dw')
        convolution2dLayer(1, 128, 'Name', 'pw')
        batchNormalizationLayer('Name', 'bn_pw')
        reluLayer('Name', 'r_pw')
        convolution2dLayer(1, numOut, 'Name', 'f')
        regressionLayer('Name', 'out')];
    lgraph = layerGraph(layers);
end

function lgraph = getDeepLabV3MIMO(inputShape)
    numOut = inputShape(3);
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, [imageInputLayer(inputShape, 'Name', 'in', 'Normalization', 'none')
                                convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'backbone')
                                reluLayer('Name', 'relu_backbone')]);
    lgraph = addLayers(lgraph, convolution2dLayer(1, 32, 'Name', 'aspp1'));
    lgraph = addLayers(lgraph, convolution2dLayer(3, 32, 'Padding', 'same', 'DilationFactor', 6, 'Name', 'aspp2'));
    lgraph = addLayers(lgraph, [concatenationLayer(3, 2, 'Name', 'cat')
                                convolution2dLayer(1, numOut, 'Name', 'f')
                                regressionLayer('Name', 'out')]);
    lgraph = connectLayers(lgraph, 'relu_backbone', 'aspp1');
    lgraph = connectLayers(lgraph, 'relu_backbone', 'aspp2');
    lgraph = connectLayers(lgraph, 'aspp1', 'cat/in1');
    lgraph = connectLayers(lgraph, 'aspp2', 'cat/in2');
end
