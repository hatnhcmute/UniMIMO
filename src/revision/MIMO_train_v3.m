clear; close all; clc;

QUICK_TEST = true;
if ~isempty(getenv('UNIMIMO_QUICK')), QUICK_TEST = strcmp(getenv('UNIMIMO_QUICK'), '1'); end

RUN_SEEDS      = true;
RUN_SEEDS_ATTN = true;
RUN_DEDICATED  = true;
RUN_EMBED      = true;
RUN_OVERSAMPLE = true;
RUN_OVER_SEEDS = true;
RUN_NONORM     = true;

SEEDS       = [43 44 45 46];
SEED_MODELS = {'UniMIMO_Lite','UNet','UNet_Res','UniMIMO_v1','Lite_noASPP','Lite_noAttn','Lite_noRes'};
ATTN_MODELS = {'Channelformer','HELENA'};

LOW_RAM = strcmp(getenv('UNIMIMO_LOWRAM'), '1');
if ~isempty(getenv('UNIMIMO_SEEDS')), SEEDS = str2num(getenv('UNIMIMO_SEEDS')); end
if ~isempty(getenv('UNIMIMO_GROUPS'))
    g = upper(getenv('UNIMIMO_GROUPS'));
    RUN_SEEDS = contains(g, 'A');  RUN_DEDICATED = contains(g, 'B');  RUN_EMBED = contains(g, 'C');
    RUN_OVERSAMPLE = contains(g, 'D');  RUN_NONORM = contains(g, 'E');  RUN_OVER_SEEDS = contains(g, 'F');
end

if QUICK_TEST
    dataDir = 'Dataset_v2_QUICKTEST';  maxEpochs = 2;  resultDir = 'Results_v3_QUICKTEST';
    SEEDS = SEEDS(1);  MIN_TRAIN_SNR = -Inf;
else
    dataDir = 'Dataset_v2';            maxEpochs = 50; resultDir = 'Results_v3';
    MIN_TRAIN_SNR = -10;
end
ckDir = fullfile(resultDir, 'checkpoints');
if ~exist(ckDir, 'dir'), mkdir(ckDir); end
miniBatch = 16;
numCh = 128;  inputShape = [612, 14, numCh];

rng(42);
files = dir(fullfile(dataDir, 'MIMO_*x*.mat'));
if isempty(files), error('Khong tim thay du lieu trong %s', dataDir); end
nPer = zeros(numel(files), 1);  cfgList = zeros(numel(files), 2);  cfgIdx = [];  snrAll = [];
for k = 1:numel(files)
    tok = regexp(files(k).name, 'MIMO_(\d+)x(\d+)', 'tokens');
    cfgList(k,:) = [str2double(tok{1}{1}), str2double(tok{1}{2})];
    S = load(fullfile(dataDir, files(k).name), 'metaData');
    nPer(k) = numel(S.metaData.snr);
    cfgIdx = [cfgIdx; k * ones(nPer(k), 1)];  snrAll = [snrAll; S.metaData.snr(:)];
end
idTr = [];  idVa = [];  idTe = [];
for k = 1:numel(files)
    ii = find(cfgIdx == k & snrAll >= MIN_TRAIN_SNR);  ii = ii(randperm(numel(ii)));
    nTr = round(0.8 * numel(ii));  nVa = round(0.1 * numel(ii));
    idTr = [idTr; ii(1:nTr)];  idVa = [idVa; ii(nTr+1:nTr+nVa)];  idTe = [idTe; ii(nTr+nVa+1:end)];
end
v2file = fullfile(strrep(resultDir, 'v3', 'v2'), 'trainedNets.mat');
if exist(v2file, 'file')
    old = load(v2file, 'idTe', 'idTr');
    same = isequal(old.idTe, idTe) && isequal(old.idTr, idTr);
    if ~same && ~QUICK_TEST, error('Cach chia du lieu KHAC Results_v2 - dung lai!'); end
    fprintf('Kiem tra cach chia so voi Results_v2: %s\n', ternary(same, 'TRUNG (OK)', 'KHAC (chay thu, bo qua)'));
end
save(fullfile(resultDir, 'split_v3.mat'), 'idTr', 'idVa', 'idTe', 'cfgIdx', 'cfgList', ...
     'snrAll', 'nPer', 'dataDir', 'MIN_TRAIN_SNR');

if LOW_RAM
    if RUN_DEDICATED || RUN_EMBED || RUN_OVERSAMPLE || RUN_NONORM
        fprintf('LOW_RAM: chi chay nhom A; cac nhom B-E de may nhieu RAM chay.\n');
        RUN_DEDICATED = false;  RUN_EMBED = false;  RUN_OVERSAMPLE = false;  RUN_NONORM = false;
    end
    cacheDir = fullfile(resultDir, 'cache');
    [dsTr, nTrC] = buildCache(fullfile(cacheDir, 'train'), idTr, files, dataDir, cfgList, nPer, numCh);
    [dsVa, ~]    = buildCache(fullfile(cacheDir, 'val'),   idVa, files, dataDir, cfgList, nPer, numCh);
    fprintf('Train/Val/Test = %d / %d / %d mau (doc tu o cung)\n', numel(idTr), numel(idVa), numel(idTe));
    itPerEp = floor(nTrC / miniBatch);
    optsJoint = makeOptions(dsVa, maxEpochs, miniBatch, itPerEp);
    XTr = dsTr;  YTr = [];
else
XTr = zeros([inputShape numel(idTr)], 'single');  YTr = XTr;
XVa = zeros([inputShape numel(idVa)], 'single');  YVa = XVa;
off = [0; cumsum(nPer)];
for k = 1:numel(files)
    fprintf('Doc %s ...\n', files(k).name);
    g = off(k) + (1:nPer(k))';
    [inT, locT] = ismember(g, idTr);  [inV, locV] = ismember(g, idVa);
    S = load(fullfile(dataDir, files(k).name), 'trainData');
    XTr(:,:,:,locT(inT)) = padMIMO(S.trainData(:,:,:,:,inT), cfgList(k,1), cfgList(k,2), numCh);
    XVa(:,:,:,locV(inV)) = padMIMO(S.trainData(:,:,:,:,inV), cfgList(k,1), cfgList(k,2), numCh);
    clear S
    S = load(fullfile(dataDir, files(k).name), 'trainLabels');
    YTr(:,:,:,locT(inT)) = padMIMO(S.trainLabels(:,:,:,:,inT), cfgList(k,1), cfgList(k,2), numCh);
    YVa(:,:,:,locV(inV)) = padMIMO(S.trainLabels(:,:,:,:,inV), cfgList(k,1), cfgList(k,2), numCh);
    clear S
end
sTr = zeros(1, 1, 1, size(XTr,4), 'single');
for i0 = 1:128:size(XTr,4)
    ii = i0:min(size(XTr,4), i0+127);
    sc = normScale(XTr(:,:,:,ii));  sTr(ii) = sc;
    XTr(:,:,:,ii) = XTr(:,:,:,ii) ./ sc;  YTr(:,:,:,ii) = YTr(:,:,:,ii) ./ sc;
end
sVa = zeros(1, 1, 1, size(XVa,4), 'single');
for i0 = 1:128:size(XVa,4)
    ii = i0:min(size(XVa,4), i0+127);
    sc = normScale(XVa(:,:,:,ii));  sVa(ii) = sc;
    XVa(:,:,:,ii) = XVa(:,:,:,ii) ./ sc;  YVa(:,:,:,ii) = YVa(:,:,:,ii) ./ sc;
end
cTr = cfgIdx(idTr);  cVa = cfgIdx(idVa);
fprintf('Train/Val/Test = %d / %d / %d mau\n', numel(idTr), numel(idVa), numel(idTe));
itPerEp = floor(numel(idTr) / miniBatch);
optsJoint = makeOptions({XVa, YVa}, maxEpochs, miniBatch, itPerEp);
end

if RUN_SEEDS && ~isempty(SEEDS)
    for m = 1:numel(SEED_MODELS)
        ck = fullfile(ckDir, sprintf('net_%s_s%d.mat', SEED_MODELS{m}, SEEDS(1)));
        trainOne(SEED_MODELS{m}, buildNet(SEED_MODELS{m}, inputShape), XTr, YTr, optsJoint, ck, SEEDS(1));
    end
end

if RUN_DEDICATED
    target = 49288;
    for k = 1:numel(files)
        nc = 2 * cfgList(k,1) * cfgList(k,2);
        Xk = XTr(:,:,1:nc,cTr == k);  Yk = YTr(:,:,1:nc,cTr == k);
        Vk = {XVa(:,:,1:nc,cVa == k), YVa(:,:,1:nc,cVa == k)};
        optK = makeOptions(Vk, maxEpochs, miniBatch, max(1, floor(size(Xk,4)/miniBatch)));
        for arch = {'Same', 'Matched'}
            if strcmp(arch{1}, 'Same'), F = 72; else, F = matchedWidth(nc, target); end
            lg = getUniMIMO_Lite([612 14 nc], struct('aspp',1,'attn',1,'res',1,'F',F));
            ck = fullfile(ckDir, sprintf('net_Ded%s_%dx%d.mat', arch{1}, cfgList(k,1), cfgList(k,2)));
            trainOne(sprintf('Ded%s_%dx%d (F=%d)', arch{1}, cfgList(k,1), cfgList(k,2), F), lg, Xk, Yk, optK, ck, 42);
        end
        clear Xk Yk Vk
    end
end

if RUN_EMBED
    lg = getUniMIMO_Lite([612 14 numCh+2], struct('aspp',1,'attn',1,'res',1,'numOut',numCh));
    ntTr = cfgList(cTr,1);  nrTr = cfgList(cTr,2);  ntVa = cfgList(cVa,1);  nrVa = cfgList(cVa,2);
    dsTr = makeDs(XTr, YTr, 1:numel(idTr), @(x,y,i) {addCfgPlanes(x, ntTr(i), nrTr(i)), y});
    dsVa = makeDs(XVa, YVa, 1:numel(idVa), @(x,y,i) {addCfgPlanes(x, ntVa(i), nrVa(i)), y});
    opt = makeOptions(dsVa, maxEpochs, miniBatch, itPerEp);
    trainOne('LiteEmbed', lg, dsTr, [], opt, fullfile(ckDir, 'net_LiteEmbed.mat'), 42);
end

if RUN_OVERSAMPLE
    big = find(2 * cfgList(:,1) .* cfgList(:,2) >= 64);
    idx = [(1:numel(idTr))'; find(ismember(cTr, big))];
    dsTr = makeDs(XTr, YTr, idx, @(x,y,i) {x, y});
    opt = makeOptions({XVa, YVa}, maxEpochs, miniBatch, floor(numel(idx)/miniBatch));
    trainOne('LiteOversample', buildNet('UniMIMO_Lite', inputShape), dsTr, [], opt, ...
             fullfile(ckDir, 'net_LiteOversample.mat'), 42);
end

if RUN_NONORM
    dsTr = makeDs(XTr, YTr, 1:numel(idTr), @(x,y,i) {x * sTr(i), y * sTr(i)});
    dsVa = makeDs(XVa, YVa, 1:numel(idVa), @(x,y,i) {x * sVa(i), y * sVa(i)});
    opt = makeOptions(dsVa, maxEpochs, miniBatch, itPerEp);
    trainOne('LiteNoNorm', buildNet('UniMIMO_Lite', inputShape), dsTr, [], opt, ...
             fullfile(ckDir, 'net_LiteNoNorm.mat'), 42);
end
if RUN_SEEDS
    for sd = SEEDS(2:end)
        for m = 1:numel(SEED_MODELS)
            ck = fullfile(ckDir, sprintf('net_%s_s%d.mat', SEED_MODELS{m}, sd));
            trainOne(SEED_MODELS{m}, buildNet(SEED_MODELS{m}, inputShape), XTr, YTr, optsJoint, ck, sd);
        end
    end
end

if RUN_SEEDS && RUN_SEEDS_ATTN && exist('selfAttentionLayer', 'file')
    for sd = SEEDS
        for m = 1:numel(ATTN_MODELS)
            ck = fullfile(ckDir, sprintf('net_%s_s%d.mat', ATTN_MODELS{m}, sd));
            trainOne(ATTN_MODELS{m}, buildNet(ATTN_MODELS{m}, inputShape), XTr, YTr, optsJoint, ck, sd);
        end
    end
end
if RUN_OVER_SEEDS
    big  = find(2 * cfgList(:,1) .* cfgList(:,2) >= 64);
    cTrF = cfgIdx(idTr);
    idxO = [(1:numel(idTr))'; find(ismember(cTrF(:), big))];
    if LOW_RAM
        dirTr = fullfile(cacheDir, 'train');
        dsO = transform(arrayDatastore(idxO), @(c) readCachedRows(dirTr, c, numCh));
        optO = makeOptions(dsVa, maxEpochs, miniBatch, floor(numel(idxO)/miniBatch));
    else
        dsO = makeDs(XTr, YTr, idxO, @(x,y,i) {x, y});
        optO = makeOptions({XVa, YVa}, maxEpochs, miniBatch, floor(numel(idxO)/miniBatch));
    end
    for sd = SEEDS(SEEDS ~= 42)
        trainOne('LiteOversample', buildNet('UniMIMO_Lite', inputShape), dsO, [], optO, ...
                 fullfile(ckDir, sprintf('net_LiteOversample_s%d.mat', sd)), sd);
    end
end
fprintf('\n--- XONG HUAN LUYEN (%s) ---\n', datestr(now));

function trainOne(name, lg, Xin, Yin, opts, ckFile, seed)
    if exist(ckFile, 'file')
        fprintf('=== %s: da co checkpoint, bo qua ===\n', name);  return;
    end
    fprintf('\n=== Huan luyen %s, seed %d (%s) ===\n', name, seed, datestr(now));
    rng(seed);  t0 = tic;
    if isempty(Yin)
        [net, info] = trainNetwork(Xin, lg, opts);
    else
        [net, info] = trainNetwork(Xin, Yin, lg, opts);
    end
    tmin = toc(t0) / 60;
    save(ckFile, 'net', 'info', 'tmin', 'seed', '-v7.3');
    vr = info.ValidationRMSE(~isnan(info.ValidationRMSE));
    fprintf('==> %s: %.1f phut, Val RMSE dau/tot nhat = %.4f / %.4f\n', name, tmin, vr(1), min(vr));
    fid = fopen(fullfile(fileparts(ckFile), 'train_log.csv'), 'a');
    fprintf(fid, '%s,%d,%.2f,%d,%.6f\n', name, seed, tmin, numel(info.TrainingLoss), min(vr));
    fclose(fid);
end

function [ds, n] = buildCache(dirOut, ids, files, dataDir, cfgList, nPer, numCh)
    if ~exist(dirOut, 'dir'), mkdir(dirOut); end
    off = [0; cumsum(nPer)];
    for k = 1:numel(files)
        g = off(k) + (1:nPer(k))';  [in, loc] = ismember(g, ids);
        rows = find(in);  pos = loc(in);
        names = arrayfun(@(p) fullfile(dirOut, sprintf('s%05d.mat', p)), pos, 'UniformOutput', false);
        todo = ~cellfun(@(f) exist(f, 'file') == 2, names);
        if ~any(todo), continue; end
        fprintf('Ghi bo dem %s: %s (%d mau)...\n', dirOut, files(k).name, sum(todo));
        nt = cfgList(k,1);  nr = cfgList(k,2);  nc = 2*nt*nr;
        S = load(fullfile(dataDir, files(k).name), 'trainData', 'trainLabels');
        for j = find(todo)'
            xp = padMIMO(S.trainData(:,:,:,:,rows(j)),   nt, nr, numCh);
            yp = padMIMO(S.trainLabels(:,:,:,:,rows(j)), nt, nr, numCh);
            sc = normScale(xp);
            x = xp(:,:,1:nc) ./ sc;  y = yp(:,:,1:nc) ./ sc;  s = sc;
            save(names{j}, 'x', 'y', 's', 'nt', 'nr', '-v6');
        end
        clear S
    end
    ds = fileDatastore(fullfile(dirOut, '*.mat'), 'ReadFcn', @(f) readCached(f, numCh), 'FileExtensions', '.mat');
    n = numel(ds.Files);
    assert(n == numel(ids), 'Bo dem %s co %d file, can %d', dirOut, n, numel(ids));
end

function out = readCachedRows(dirTr, c, numCh)
    if ~iscell(c), c = num2cell(c); end
    out = cell(numel(c), 2);
    for r = 1:numel(c)
        out(r,:) = readCached(fullfile(dirTr, sprintf('s%05d.mat', c{r})), numCh);
    end
end

function out = readCached(f, numCh)
    S = load(f);  nc = size(S.x, 3);
    x = zeros(size(S.x,1), size(S.x,2), numCh, 'single');  y = x;
    x(:,:,1:nc) = S.x;  y(:,:,1:nc) = S.y;
    out = {x, y};
end

function lg = buildNet(name, inputShape)
    switch name
        case 'UniMIMO_Lite', lg = getUniMIMO_Lite(inputShape, struct('aspp',1,'attn',1,'res',1));
        case 'Lite_noASPP',  lg = getUniMIMO_Lite(inputShape, struct('aspp',0,'attn',1,'res',1));
        case 'Lite_noAttn',  lg = getUniMIMO_Lite(inputShape, struct('aspp',1,'attn',0,'res',1));
        case 'Lite_noRes',   lg = getUniMIMO_Lite(inputShape, struct('aspp',1,'attn',1,'res',0));
        case 'UNet',         lg = getStandardUNetMIMO(inputShape, false);
        case 'UNet_Res',     lg = getStandardUNetMIMO(inputShape, true);
        case 'UniMIMO_v1',   lg = getUniMIMO_v1(inputShape);
        case 'Channelformer',lg = getChannelformer(inputShape);
        case 'HELENA',       lg = getHELENA(inputShape);
        otherwise, error('Khong biet mang %s', name);
    end
end

function options = makeOptions(valData, maxEpochs, miniBatch, itersPerEpoch)
    options = trainingOptions('adam', 'MaxEpochs', maxEpochs, 'MiniBatchSize', miniBatch, ...
        'InitialLearnRate', 1e-3, 'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.1, 'LearnRateDropPeriod', 20, 'Shuffle', 'every-epoch', ...
        'ValidationData', valData, 'ValidationFrequency', max(1, itersPerEpoch), ...
        'ValidationPatience', 8, 'OutputNetwork', 'best-validation-loss', ...
        'Plots', 'none', 'Verbose', true, 'VerboseFrequency', max(1, itersPerEpoch));
end

function ds = makeDs(X, Y, idx, fxy)
    dsI = arrayDatastore(idx(:));
    ds = transform(dsI, @(c) readRows(X, Y, c, fxy));
end

function out = readRows(X, Y, c, fxy)
    if ~iscell(c), c = num2cell(c); end
    out = cell(numel(c), 2);
    for r = 1:numel(c)
        i = c{r};
        out(r,:) = fxy(X(:,:,:,i), Y(:,:,:,i), i);
    end
end

function x = addCfgPlanes(x, nt, nr)
    x = cat(3, x, (nt/8) * ones(size(x,1), size(x,2), 1, 'single'), (nr/8) * ones(size(x,1), size(x,2), 1, 'single'));
end

function out = ternary(c, a, b), if c, out = a; else, out = b; end, end

function s = normScale(X)
    s = sqrt(mean(X.^2, [1 2 3])) + 1e-8;
end

function Xp = padMIMO(H, nTx, nRx, numCh)
    [K, T, ~, ~, N] = size(H);
    Hc = reshape(H, K, T, nRx*nTx, N);
    Xp = zeros(K, T, numCh, N, 'single');
    Xp(:,:,1:2:2*nRx*nTx,:) = real(Hc);
    Xp(:,:,2:2:2*nRx*nTx,:) = imag(Hc);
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
    if ~isfield(opt, 'F'), opt.F = 72; end
    if ~isfield(opt, 'numOut'), opt.numOut = inputShape(3); end
    numOut = opt.numOut;  numF = opt.F;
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
        if numOut == inputShape(3)
            lgraph = connectLayers(lgraph, 'Input', 'Res_Add/in2');
        else
            lgraph = addLayers(lgraph, functionLayer(@(X) X(:,:,1:numOut,:), ...
                'Name', 'LS_Slice', 'Formattable', true, 'Acceleratable', true));
            lgraph = connectLayers(lgraph, 'Input', 'LS_Slice');
            lgraph = connectLayers(lgraph, 'LS_Slice', 'Res_Add/in2');
        end
        lgraph = connectLayers(lgraph, 'Res_Add', 'Output');
    else
        lgraph = connectLayers(lgraph, 'Final_Proj', 'Output');
    end
end

function F = matchedWidth(C, target)
    Fc = (-(49 + 2*C) + sqrt((49 + 2*C)^2 - 20*(11*C - target))) / 10;
    F = max(2, 2*round(Fc/2));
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
