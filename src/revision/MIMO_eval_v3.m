clear; close all; clc;

QUICK_TEST = true;
if ~isempty(getenv('UNIMIMO_QUICK')), QUICK_TEST = strcmp(getenv('UNIMIMO_QUICK'), '1'); end
if QUICK_TEST
    dataDir = 'Dataset_v2_QUICKTEST';  dataDir3 = 'Dataset_v3_QUICKTEST';
    resultDir = 'Results_v3_QUICKTEST';  ckV2 = fullfile('Results_v2_QUICKTEST', 'checkpoints');
    SEEDS = [42 43];
else
    dataDir = 'Dataset_v2';  dataDir3 = 'Dataset_v3';
    resultDir = 'Results_v3';  ckV2 = fullfile('Results_v2', 'checkpoints');
    SEEDS = [42 43 44 45 46];
end
ckV3 = fullfile(resultDir, 'checkpoints');
numCh = 128;  miniBatch = 16;  NBOOT = 2000;
SP = load(fullfile(resultDir, 'split_v3.mat'));
cfgList = SP.cfgList;  nCfg = size(cfgList, 1);
files = dir(fullfile(dataDir, 'MIMO_*x*.mat'));

NM = {'UniMIMO_Lite','UNet','UNet_Res','UniMIMO_v1','Lite_noASPP','Lite_noAttn','Lite_noRes','Channelformer','HELENA'};
M = struct('key', {}, 'name', {}, 'seed', {}, 'type', {}, 'net', {}, 'cfg', {});
for m = 1:numel(NM)
    for sd = SEEDS
        if sd == 42, f = fullfile(ckV2, ['net_' NM{m} '.mat']);
        else,        f = fullfile(ckV3, sprintf('net_%s_s%d.mat', NM{m}, sd)); end
        M = addModel(M, f, NM{m}, sd, 'std', []);
    end
end
M = addModel(M, fullfile(ckV3, 'net_LiteEmbed.mat'),      'LiteEmbed',      42, 'embed',  []);
M = addModel(M, fullfile(ckV3, 'net_LiteOversample.mat'), 'LiteOversample', 42, 'std',    []);
for sd = SEEDS(SEEDS ~= 42)
    M = addModel(M, fullfile(ckV3, sprintf('net_LiteOversample_s%d.mat', sd)), 'LiteOversample', sd, 'std', []);
end
M = addModel(M, fullfile(ckV3, 'net_LiteNoNorm.mat'),     'LiteNoNorm',     42, 'nonorm', []);
for k = 1:nCfg
    for arch = {'Same', 'Matched'}
        f = fullfile(ckV3, sprintf('net_Ded%s_%dx%d.mat', arch{1}, cfgList(k,1), cfgList(k,2)));
        M = addModel(M, f, ['Ded' arch{1}], 42, 'ded', cfgList(k,:));
    end
end
fprintf('Da nap %d mang.\n', numel(M));
isN = @(nm) strcmp({M.name}, nm);

fprintf('\n=== Tap test chinh ===\n');
blkMain = {};  blkLow = {};  indep = [];
RfTr = zeros(612);  nFTr = 0;  RtTr = zeros(14);  nTTr = 0;
off = [0; cumsum(SP.nPer)];
for k = 1:nCfg
    nt = cfgList(k,1);  nr = cfgList(k,2);  nc = 2*nt*nr;
    S = load(fullfile(dataDir, files(k).name), 'trainData', 'trainLabels', 'metaData');
    rowsTe = SP.idTe(SP.cfgIdx(SP.idTe) == k) - off(k);
    rowsTr = SP.idTr(SP.cfgIdx(SP.idTr) == k) - off(k);
    rowsLo = find(S.metaData.snr < -10);
    A = reshape(padMIMO(S.trainLabels(:,:,:,:,rowsTe), nt, nr, nc), [], numel(rowsTe));
    B = reshape(padMIMO(S.trainLabels(:,:,:,:,rowsTr), nt, nr, nc), [], numel(rowsTr));
    D = (double(sum(A.^2,1))' + double(sum(B.^2,1)) - 2*double(A'*B)) ./ double(sum(A.^2,1))';
    md = 10*log10(max(min(D, [], 2), eps));
    indep = [indep; nt nr numel(rowsTe) numel(rowsTr) min(md) mean(md) ...
             numel(intersect(S.metaData.seed(rowsTe), S.metaData.seed(rowsTr)))];
    clear A B D
    Htr = double(S.trainLabels(:,:,:,:,rowsTr));
    Hf = reshape(Htr, 612, []);  RfTr = RfTr + Hf * Hf';  nFTr = nFTr + size(Hf, 2);  clear Hf
    Ht = reshape(permute(Htr, [2 1 3 4 5]), 14, []);  RtTr = RtTr + Ht * Ht';  nTTr = nTTr + size(Ht, 2);
    clear Htr Ht
    for part = 1:2
        if part == 1, rows = rowsTe; else, rows = rowsLo; end
        if isempty(rows), continue; end
        Xp = padMIMO(S.trainData(:,:,:,:,rows), nt, nr, numCh);
        Yp = padMIMO(S.trainLabels(:,:,:,:,rows), nt, nr, numCh);
        meta = table(repmat(nt,numel(rows),1), repmat(nr,numel(rows),1), S.metaData.snr(rows), ...
                     string(S.metaData.tdl(rows)), S.metaData.doppler(rows), ...
                     'VariableNames', {'nt','nr','snr','tdl','fd'});
        if part == 1
            sel = find(~strcmp({M.type}, 'ded') | arrayfun(@(q) isequal(q.cfg, [nt nr]), M));
        else
            sel = find(ismember({M.name}, {'UniMIMO_Lite','UNet','UNet_Res'}));
        end
        B = evalBlock(M(sel), Xp, Yp, nc, nt, nr, miniBatch);
        B.meta = meta;
        if part == 1, blkMain{end+1} = B; else, blkLow{end+1} = B; end
    end
    fprintf('  %dx%d: %d test, %d mau SNR<-10\n', nt, nr, numel(rowsTe), numel(rowsLo));
    clear S Xp Yp
end
RfTr = RfTr / nFTr;  RtTr = RtTr / nTTr;  RtTr = RtTr / mean(real(diag(RtTr)));
fprintf('Hiep phuong sai tap huan luyen: %d vector tan so, %d vector thoi gian\n', nFTr, nTTr);
Dm = catBlocks(blkMain);  Dl = catBlocks(blkLow);
cfgKey = compose('%dx%d', Dm.meta.nt, Dm.meta.nr);

mainModels = [NM, {'LiteEmbed','LiteOversample','LiteNoNorm'}];
rows = {};
for m = [{'LS'}, mainModels]
    [pm, ps, n] = seedStat(Dm, M, m{1}, @(e,s) 10*log10(sum(e)/sum(s)));
    [cm, cs]    = seedStat(Dm, M, m{1}, @(e,s) meanPerGroup(e, s, cfgKey));
    [dm, ds]    = seedStat(Dm, M, m{1}, @(e,s) mean(10*log10(e./s)));
    if n > 0, rows(end+1,:) = {m{1}, n, pm, ps, cm, cs, dm, ds}; end
end
T01 = cell2table(rows, 'VariableNames', {'Model','nSeeds','Pooled_dB','Pooled_std', ...
      'MeanOverConfigs_dB','MeanOverConfigs_std','MeanPerSample_dB','MeanPerSample_std'});
disp(T01);  writetable(T01, fullfile(resultDir, 'T01_main_overall.csv'));

T02 = groupTable(Dm, M, [{'LS'}, mainModels, {'DedSame','DedMatched'}], cfgKey, 'cfg');
writetable(T02, fullfile(resultDir, 'T02_main_perConfig.csv'));
T03 = groupTable(Dm, M, [{'LS'}, mainModels], compose('SNR%+d', Dm.meta.snr), 'snr');
writetable(T03, fullfile(resultDir, 'T03_main_perSNR.csv'));
T04 = groupTable(Dm, M, [{'LS'}, mainModels], cellstr(Dm.meta.tdl), 'tdl');
writetable(T04, fullfile(resultDir, 'T04_main_perProfile.csv'));
T05 = groupTable(Dm, M, [{'LS'}, mainModels], compose('fd%d', Dm.meta.fd), 'fd');
writetable(T05, fullfile(resultDir, 'T05_main_perDoppler.csv'));
if ~isempty(blkLow)
    T10 = groupTable(Dl, M, {'LS','UniMIMO_Lite','UNet','UNet_Res'}, compose('SNR%+d', Dl.meta.snr), 'snr');
    writetable(T10, fullfile(resultDir, 'T10_lowSNR_main.csv'));
end

allSeeds = [];
for k = 1:nCfg
    mm = load(fullfile(dataDir, files(k).name), 'metaData');  allSeeds = [allSeeds; mm.metaData.seed];
end
tf = [dir(fullfile(dataDir, 'TEST_*.mat')); dir(fullfile(dataDir3, '*.mat'))];
for j = 1:numel(tf)
    mm = load(fullfile(tf(j).folder, tf(j).name), 'testMeta');
    if ~startsWith(tf(j).name, 'DOPSWEEP') || contains(tf(j).name, 'SNR+0_fd10.')
        allSeeds = [allSeeds; mm.testMeta.seed(:)];
    end
end
T16 = array2table(indep, 'VariableNames', {'nTx','nRx','nTest','nTrain','minDist_dB_min','minDist_dB_mean', 'sharedSeeds'});
T16 = [T16; {0, 0, numel(allSeeds), numel(unique(allSeeds)), NaN, NaN, numel(allSeeds) - numel(unique(allSeeds))}];
disp(T16);  writetable(T16, fullfile(resultDir, 'T16_independence.csv'));

fprintf('\n=== 2x8 TDL-C theo SNR ===\n');
snrFiles = [dir(fullfile(dataDir3, 'TEST_2x8_SNR*.mat')); dir(fullfile(dataDir, 'TEST_2x8_SNR*.mat'))];
[Rf, RtMap] = estimateCov(snrFiles);
pil = pilotGroups(2, 8);
blk = {};
for j = 1:numel(snrFiles)
    S = load(fullfile(snrFiles(j).folder, snrFiles(j).name));
    N = size(S.testData, 5);
    Xp = padMIMO(S.testData, 2, 8, numCh);  Yp = padMIMO(S.testLabels, 2, 8, numCh);
    sel = find(~strcmp({M.type}, 'ded') | arrayfun(@(q) isequal(q.cfg, [2 8]), M));
    B = evalBlock(M(sel), Xp, Yp, 32, 2, 8, miniBatch);
    sig2 = noiseVar(S.testData, S.testLabels, pil);
    Hl = lmmseEst(S.testData, S.testMeta.doppler, Rf, RtMap, sig2, pil);
    B.E.LMMSE = sampleErr(padMIMO(Hl, 2, 8, numCh), Yp, 32);
    [RfR, RtR, tauHat] = robustCov(S.testData, S.testMeta.doppler, sig2, pil);
    Hr = lmmseEst(S.testData, S.testMeta.doppler, RfR, RtR, sig2, pil);
    B.E.LMMSE_robust = sampleErr(padMIMO(Hr, 2, 8, numCh), Yp, 32);
    Ht = lmmseEst(S.testData, S.testMeta.doppler, RfTr, sameRt(S.testMeta.doppler, RtTr), sig2, pil);
    B.E.LMMSE_train = sampleErr(padMIMO(Ht, 2, 8, numCh), Yp, 32);
    fprintf('    (tre trung binh uoc luong cho LMMSE robust: %.0f ns)\n', tauHat*1e9);
    B.meta = table(repmat(S.testMeta.snr, N, 1), S.testMeta.doppler(:), 'VariableNames', {'snr','fd'});
    blk{end+1} = B;
    fprintf('  %s: LS %.2f dB, LMMSE oracle %.2f dB, LMMSE train %.2f dB, LMMSE robust %.2f dB\n', snrFiles(j).name, ...
        10*log10(sum(B.E.LS)/sum(B.sig)), 10*log10(sum(B.E.LMMSE)/sum(B.sig)), ...
        10*log10(sum(B.E.LMMSE_train)/sum(B.sig)), 10*log10(sum(B.E.LMMSE_robust)/sum(B.sig)));
end
D8 = catBlocks(blk);
T06 = groupTable(D8, M, [{'LS','LMMSE','LMMSE_train','LMMSE_robust'}, mainModels, {'DedSame','DedMatched'}], compose('SNR%+d', D8.meta.snr), 'snr');
disp(T06);  writetable(T06, fullfile(resultDir, 'T06_2x8_perSNR.csv'));

rows = {};
for snr = [10 15 20]
    ii = D8.meta.snr == snr;
    for m = {'UniMIMO_Lite','UNet_Res','Channelformer','HELENA'}
        eM = seedMeanErr(D8, M, m{1});  if isempty(eM), continue; end
        d = 10*log10(eM(ii) ./ D8.E.LS(ii));
        rows(end+1,:) = {snr, m{1}, mean(d), median(d), max(d), mean(d > 0), mean(d > 0.5)};
    end
end
T12 = cell2table(rows, 'VariableNames', {'SNR','Model','meanDiff_dB','medianDiff_dB','maxDiff_dB','fracWorseThanLS','fracWorseBy0p5dB'});
disp(T12);  writetable(T12, fullfile(resultDir, 'T12_highSNR.csv'));

rows = {};
pairs = {'UniMIMO_Lite','LS'; 'UniMIMO_Lite','UNet'; 'UniMIMO_Lite','UNet_Res'; 'UniMIMO_Lite','Channelformer'; ...
         'UniMIMO_Lite','HELENA'; 'UniMIMO_Lite','UniMIMO_v1'; 'UniMIMO_Lite','Lite_noASPP'; ...
         'UniMIMO_Lite','Lite_noAttn'; 'UniMIMO_Lite','Lite_noRes'; 'LiteOversample','UniMIMO_Lite'; ...
         'LiteOversample','LS'; 'LiteOversample','UNet'};
groups = [{'ALL'}; unique(cfgKey)];
for p = 1:size(pairs, 1)
    for g = 1:numel(groups)
        if g == 1, ii = true(height(Dm.meta), 1); else, ii = strcmp(cfgKey, groups{g}); end
        rows(end+1,:) = pairStats(Dm, M, pairs{p,1}, pairs{p,2}, ii, ['main_' groups{g}], NBOOT);
    end
    for snr = unique(D8.meta.snr)'
        rows(end+1,:) = pairStats(D8, M, pairs{p,1}, pairs{p,2}, D8.meta.snr == snr, sprintf('2x8_SNR%+d', snr), NBOOT);
    end
end
for ref = {'LMMSE', 'LMMSE_train', 'LMMSE_robust'}
    rows(end+1,:) = pairStats(D8, M, 'UniMIMO_Lite', ref{1}, true(height(D8.meta),1), '2x8_ALL', NBOOT);
    for snr = unique(D8.meta.snr)'
        rows(end+1,:) = pairStats(D8, M, 'UniMIMO_Lite', ref{1}, D8.meta.snr == snr, sprintf('2x8_SNR%+d', snr), NBOOT);
    end
end
T11 = cell2table(rows, 'VariableNames', {'Set','ModelA','ModelB','n','gainPooled_dB','CI95_lo','CI95_hi', ...
                 'meanPerSampleDiff_dB','wilcoxon_p','seedGain_mean','seedGain_std'});
writetable(T11, fullfile(resultDir, 'T11_stats.csv'));
disp(T11(contains(T11.Set, 'ALL'), :));

rows = {};
for k = 1:nCfg
    key = sprintf('%dx%d', cfgList(k,1), cfgList(k,2));  ii = strcmp(cfgKey, key);
    f = @(e,s) 10*log10(sum(e(ii))/sum(s(ii)));
    [jm, js] = seedStat(Dm, M, 'UniMIMO_Lite', f);
    r = {key, 2*cfgList(k,1)*cfgList(k,2), 10*log10(sum(Dm.E.LS(ii))/sum(Dm.sig(ii))), jm, js};
    for nm = {'DedSame','DedMatched','LiteEmbed','LiteOversample','LiteNoNorm'}
        r{end+1} = seedStat(Dm, M, nm{1}, f);
    end
    q1 = M(isN('DedSame')    & arrayfun(@(q) isequal(q.cfg, cfgList(k,:)), M));
    q2 = M(isN('DedMatched') & arrayfun(@(q) isequal(q.cfg, cfgList(k,:)), M));
    r = [r, {nParamsOf(q1), nParamsOf(q2), trainMinOf(q1), trainMinOf(q2)}];
    rows(end+1,:) = r;
end
T07 = cell2table(rows, 'VariableNames', {'Config','nChannels','LS_dB','Joint_dB','Joint_std','DedSame_dB', ...
      'DedMatched_dB','Embed_dB','Oversample_dB','NoNorm_dB','DedSame_params','DedMatched_params', ...
      'DedSame_trainMin','DedMatched_trainMin'});
disp(T07);  writetable(T07, fullfile(resultDir, 'T07_dedicated.csv'));

uf = dir(fullfile(dataDir3, 'UNSEEN_*.mat'));
if ~isempty(uf)
    fprintf('\n=== Cau hinh chua thay ===\n');
    blk = {};
    for j = 1:numel(uf)
        tok = regexp(uf(j).name, 'UNSEEN_(\d+)x(\d+)', 'tokens');  nt = str2double(tok{1}{1});  nr = str2double(tok{1}{2});
        S = load(fullfile(uf(j).folder, uf(j).name));  N = size(S.testData, 5);
        Xp = padMIMO(S.testData, nt, nr, numCh);  Yp = padMIMO(S.testLabels, nt, nr, numCh);
        B = evalBlock(M(~strcmp({M.type}, 'ded')), Xp, Yp, 2*nt*nr, nt, nr, miniBatch);
        B.meta = table(repmat(nt,N,1), repmat(nr,N,1), S.testMeta.snr, 'VariableNames', {'nt','nr','snr'});
        blk{end+1} = B;
    end
    Du = catBlocks(blk);
    T08 = groupTable(Du, M, [{'LS'}, mainModels], compose('%dx%d', Du.meta.nt, Du.meta.nr), 'cfg');
    disp(T08);  writetable(T08, fullfile(resultDir, 'T08_unseen.csv'));
end

sf = dir(fullfile(dataDir3, 'DOPSWEEP_*.mat'));
if ~isempty(sf)
    fprintf('\n=== Quet Doppler ===\n');
    [RfS, RtS] = estimateCov(sf);
    swModels = {'UniMIMO_Lite','LiteOversample','UNet','UNet_Res','Channelformer','HELENA','UniMIMO_v1'};
    selS = ismember({M.name}, swModels);
    blk = {};
    for j = 1:numel(sf)
        S = load(fullfile(sf(j).folder, sf(j).name));  N = size(S.testData, 5);
        Xp = padMIMO(S.testData, 2, 8, numCh);  Yp = padMIMO(S.testLabels, 2, 8, numCh);
        B = evalBlock(M(selS), Xp, Yp, 32, 2, 8, miniBatch);
        sig2 = noiseVar(S.testData, S.testLabels, pil);
        Hl = lmmseEst(S.testData, S.testMeta.doppler, RfS, RtS, sig2, pil);
        B.E.LMMSE = sampleErr(padMIMO(Hl, 2, 8, numCh), Yp, 32);
        [RfR, RtR] = robustCov(S.testData, S.testMeta.doppler, sig2, pil);
        Hr = lmmseEst(S.testData, S.testMeta.doppler, RfR, RtR, sig2, pil);
        B.E.LMMSE_robust = sampleErr(padMIMO(Hr, 2, 8, numCh), Yp, 32);
        Ht = lmmseEst(S.testData, S.testMeta.doppler, RfTr, sameRt(S.testMeta.doppler, RtTr), sig2, pil);
        B.E.LMMSE_train = sampleErr(padMIMO(Ht, 2, 8, numCh), Yp, 32);
        B.meta = table(repmat(S.testMeta.snr,N,1), S.testMeta.doppler(:), 'VariableNames', {'snr','fd'});
        blk{end+1} = B;
    end
    Ds = catBlocks(blk);
    keyS = compose('SNR%+d_fd%04d', Ds.meta.snr, Ds.meta.fd);
    T09 = groupTable(Ds, M, [{'LS','LMMSE','LMMSE_train','LMMSE_robust'}, swModels], keyS, 'cond');
    disp(T09);  writetable(T09, fullfile(resultDir, 'T09_dopplerSweep.csv'));
end

fprintf('\n=== Do phuc tap ===\n');
inputShape = [612 14 numCh];
[TL, tot] = layerwise(M(find(isN('UniMIMO_Lite'), 1)).net, inputShape);
disp(TL);  writetable(TL, fullfile(resultDir, 'T13_layers_Lite.csv'));
rows = {};
nThr = maxNumCompThreads;
for m = [NM, {'LiteEmbed'}]
    q = M(find(isN(m{1}), 1));  if isempty(q), continue; end
    shp = inputShape;  if strcmp(q.type, 'embed'), shp(3) = shp(3) + 2; end
    [~, t] = layerwise(q.net, shp);
    x1 = randn([shp 1], 'single');
    maxNumCompThreads(1);   l1 = latency(q.net, x1);
    maxNumCompThreads(nThr); lN = latency(q.net, x1);
    rows(end+1,:) = {m{1}, t.params, t.flopsConv/1e9, t.flopsOther/1e9, l1, lN};
end
T14 = cell2table(rows, 'VariableNames', {'Model','Params','GFLOPs_conv','GFLOPs_otherOps','Latency1thread_ms','LatencyAllThreads_ms'});
T14.Threads = repmat(nThr, height(T14), 1);
disp(T14);  writetable(T14, fullfile(resultDir, 'T14_complexity_all.csv'));

rows = {};
for c = [2 2; 2 8; 8 8]'
    [fl, ms, msSlow, md] = lsCost(c(1), c(2));
    rows(end+1,:) = {sprintf('%dx%d', c(1), c(2)), fl/1e6, ms, msSlow, md};
end
T15 = cell2table(rows, 'VariableNames', {'Config','LS_MFLOPs','LS_time_ms_precomputed','LS_time_ms_scatteredInterpolant','relMaxDiff'});
disp(T15);  writetable(T15, fullfile(resultDir, 'T15_LS_cost.csv'));

save(fullfile(resultDir, 'eval_v3.mat'), 'Dm', 'Dl', 'D8', '-v7.3');
fprintf('\n--- XONG DANH GIA. Ket qua: %s ---\n', resultDir);

function M = addModel(M, f, name, seed, type, cfg)
    if ~exist(f, 'file'), fprintf('  (thieu) %s\n', f); return; end
    C = load(f);
    if isfield(C, 'net'), net = C.net; else, net = C.netK; end
    q.key = matlab.lang.makeValidName(sprintf('%s_s%d', name, seed));
    if ~isempty(cfg), q.key = matlab.lang.makeValidName(sprintf('%s_%dx%d', name, cfg(1), cfg(2))); end
    q.name = name;  q.seed = seed;  q.type = type;  q.net = net;  q.cfg = cfg;
    if isfield(C, 'tmin'), q.tmin = C.tmin; else, q.tmin = NaN; end
    if isempty(M), M = q; else, M(end+1) = q; end
end

function B = evalBlock(Ms, Xp, Yp, nc, nt, nr, mb)
    B.sig = squeeze(sum(Yp(:,:,1:nc,:).^2, [1 2 3]));
    B.E = struct();
    B.E.LS = sampleErr(Xp, Yp, nc);
    for q = 1:numel(Ms)
        P = predictModel(Ms(q), Xp, nc, nt, nr, mb);
        B.E.(Ms(q).key) = sampleErr(P, Yp, nc);
    end
end

function e = sampleErr(P, Y, nc)
    d = P(:,:,1:nc,:) - Y(:,:,1:nc,:);
    e = double(squeeze(sum(d.^2, [1 2 3])));
end

function P = predictModel(q, X, nc, nt, nr, mb)
    s = sqrt(mean(X.^2, [1 2 3])) + 1e-8;
    switch q.type
        case 'std'
            P = predict(q.net, X ./ s, 'MiniBatchSize', mb) .* s;
        case 'nonorm'
            P = predict(q.net, X, 'MiniBatchSize', mb);
        case 'embed'
            pl = ones(size(X,1), size(X,2), 1, size(X,4), 'single');
            P = predict(q.net, cat(3, X ./ s, (nt/8)*pl, (nr/8)*pl), 'MiniBatchSize', mb) .* s;
        case 'ded'
            P = zeros(size(X), 'single');
            P(:,:,1:nc,:) = predict(q.net, X(:,:,1:nc,:) ./ s, 'MiniBatchSize', mb) .* s;
    end
end

function D = catBlocks(blk)
    D = struct('sig', [], 'E', struct(), 'meta', table());
    if isempty(blk), return; end
    keys = fieldnames(blk{1}.E);
    for b = 2:numel(blk), keys = union(keys, fieldnames(blk{b}.E), 'stable'); end
    D.sig = cell2mat(cellfun(@(b) b.sig(:), blk(:), 'UniformOutput', false));
    for k = 1:numel(keys)
        v = cell(numel(blk), 1);
        for b = 1:numel(blk)
            n = numel(blk{b}.sig);
            if isfield(blk{b}.E, keys{k}), v{b} = blk{b}.E.(keys{k})(:); else, v{b} = NaN(n, 1); end
        end
        D.E.(keys{k}) = cell2mat(v);
    end
    D.meta = vertcat(blk{1}.meta);
    for b = 2:numel(blk), D.meta = [D.meta; blk{b}.meta]; end
end

function keys = keysOf(D, M, name)
    if any(strcmp(name, {'LS','LMMSE','LMMSE_train','LMMSE_robust'})), keys = {name}; return; end
    keys = {M(strcmp({M.name}, name)).key};
    keys = keys(isfield(D.E, keys));
end

function [mu, sd, n] = seedStat(D, M, name, fun)
    keys = keysOf(D, M, name);
    if any(strcmp(name, {'DedSame','DedMatched'})) && ~isempty(keys)
        e = mergeCols(D, keys);
        mu = fun(e, D.sig);  sd = 0;  n = 1;  return;
    end
    v = [];
    for k = 1:numel(keys)
        e = D.E.(keys{k});  ok = ~isnan(e);
        if ~all(ok), continue; end
        v(end+1) = fun(e, D.sig);
    end
    n = numel(v);
    if n == 0, mu = NaN; sd = NaN; else, mu = mean(v); sd = std(v); end
end

function e = mergeCols(D, keys)
    e = NaN(size(D.sig));
    for k = 1:numel(keys), v = D.E.(keys{k}); e(~isnan(v)) = v(~isnan(v)); end
end

function eM = seedMeanErr(D, M, name)
    keys = keysOf(D, M, name);
    if isempty(keys), eM = []; return; end
    if any(strcmp(name, {'DedSame','DedMatched'})), eM = mergeCols(D, keys); return; end
    eM = mean(cell2mat(cellfun(@(k) D.E.(k)(:), keys, 'UniformOutput', false)), 2);
end

function v = meanPerGroup(e, s, key)
    g = unique(key);  v = 0;
    for i = 1:numel(g), ii = strcmp(key, g{i}); v = v + 10*log10(sum(e(ii))/sum(s(ii))); end
    v = v / numel(g);
end

function T = groupTable(D, M, models, key, label)
    g = unique(key);  rows = {};
    for m = 1:numel(models)
        r = {models{m}};  any_ = false;
        for i = 1:numel(g)
            ii = strcmp(key, g{i});
            [mu, sd, n] = seedStat(D, M, models{m}, @(e,s) 10*log10(sum(e(ii))/sum(s(ii))));
            r = [r, {mu, sd}];
            any_ = any_ || n > 0;
        end
        if any_, rows(end+1,:) = r; end
    end
    vn = {'Model'};
    for i = 1:numel(g)
        gi = strrep(strrep(g{i}, '+', 'p'), '-', 'm');
        vn = [vn, {matlab.lang.makeValidName([label '_' gi]), matlab.lang.makeValidName([label '_' gi '_std'])}];
    end
    T = cell2table(rows, 'VariableNames', vn);
    cnt = arrayfun(@(i) sum(strcmp(key, g{i})), 1:numel(g));
    T = [T; [{'n_samples'}, num2cell(reshape([cnt; zeros(size(cnt))], 1, []))]];
end

function r = pairStats(D, M, a, b, ii, setName, nb)
    ea = seedMeanErr(D, M, a);  eb = seedMeanErr(D, M, b);
    if isempty(ea) || isempty(eb), r = {setName, a, b, 0, NaN, NaN, NaN, NaN, NaN, NaN, NaN}; return; end
    ea = ea(ii);  eb = eb(ii);  s = D.sig(ii);  n = numel(s);
    gain = 10*log10(sum(eb)/sum(ea));
    rs = RandStream('mt19937ar', 'Seed', 7);  bs = zeros(nb, 1);
    for t = 1:nb
        j = randi(rs, n, n, 1);  bs(t) = 10*log10(sum(eb(j))/sum(ea(j)));
    end
    ci = quantile_(bs, [0.025 0.975]);
    d = 10*log10(eb./s) - 10*log10(ea./s);
    ka = keysOf(D, M, a);  kb = keysOf(D, M, b);  sg = [];
    for k = 1:numel(ka)
        sa = M(strcmp({M.key}, ka{k})).seed;
        if any(strcmp(b, {'LS','LMMSE','LMMSE_train','LMMSE_robust'})), eB = D.E.(b)(ii);
        else
            kk = kb(arrayfun(@(q) M(strcmp({M.key}, q{1})).seed == sa, kb));
            if isempty(kk), continue; end
            eB = D.E.(kk{1})(ii);
        end
        sg(end+1) = 10*log10(sum(eB)/sum(D.E.(ka{k})(ii)));
    end
    r = {setName, a, b, n, gain, ci(1), ci(2), mean(d), signrankP(d), mean(sg), std(sg)};
end

function q = quantile_(x, p)
    x = sort(x(:));  n = numel(x);
    q = interp1(linspace(0, 1, n), x, p);
end

function p = signrankP(d)
    d = d(d ~= 0 & ~isnan(d));  n = numel(d);
    if n < 10, p = NaN; return; end
    [~, ord] = sort(abs(d));  r = zeros(n, 1);  r(ord) = 1:n;
    a = abs(d);  [u, ~, ic] = unique(a);
    tieAdj = 0;
    for k = 1:numel(u)
        t = sum(ic == k);
        if t > 1, r(ic == k) = mean(r(ic == k)); tieAdj = tieAdj + (t^3 - t); end
    end
    W = sum(r(d > 0));  mu = n*(n+1)/4;  sg = sqrt(n*(n+1)*(2*n+1)/24 - tieAdj/48);
    z = (W - mu) / sg;  p = erfc(abs(z)/sqrt(2));
end

function v = nParamsOf(q)
    if isempty(q), v = NaN; return; end
    v = sum(cellfun(@numel, dlnetFromNet(q.net).Learnables.Value));
end
function v = trainMinOf(q), if isempty(q), v = NaN; else, v = q.tmin; end, end

function dn = dlnetFromNet(net)
    lg = layerGraph(net);
    isReg = arrayfun(@(l) isa(l, 'nnet.cnn.layer.RegressionOutputLayer'), lg.Layers);
    lg = removeLayers(lg, {lg.Layers(isReg).Name});
    dn = dlnetwork(lg);
end

function [T, tot] = layerwise(net, inputShape)
    dn = dlnetFromNet(net);  L = dn.Layers;
    L = L(~arrayfun(@(l) isa(l, 'nnet.cnn.layer.ImageInputLayer'), L));  names = {L.Name};
    x = dlarray(zeros([inputShape 1], 'single'), 'SSCB');
    outs = cell(1, numel(names));  [outs{:}] = forward(dn, x, 'Outputs', names);
    src = containers.Map();
    C = dn.Connections;
    for i = 1:height(C), d = extractBefore([C.Destination{i} '/'], '/'); if ~isKey(src, d), src(d) = extractBefore([C.Source{i} '/'], '/'); end, end
    rows = {};  tot = struct('params', 0, 'flopsConv', 0, 'flopsOther', 0);
    for j = 1:numel(L)
        l = L(j);  o = size(outs{j});  o(end+1:3) = 1;  nOut = prod(o(1:3));
        lv = dn.Learnables(strcmp(dn.Learnables.Layer, l.Name), :);
        w = sum(cellfun(@numel, lv.Value));
        fc = 0;  fo = 0;  typ = class(l);  typ = typ(find(typ == '.', 1, 'last')+1:end);
        if isa(l,'nnet.cnn.layer.Convolution2DLayer') || isa(l,'nnet.cnn.layer.GroupedConvolution2DLayer')
            fc = 2 * o(1) * o(2) * numel(l.Weights);  fo = o(1) * o(2) * numel(l.Bias);
        elseif isa(l,'nnet.cnn.layer.TransposedConvolution2DLayer')
            fc = 2 * o(1) * o(2) * numel(l.Weights) / prod(l.Stride) + nOut;
        elseif isa(l,'nnet.cnn.layer.Convolution1DLayer')
            fc = 2 * o(1) * numel(l.Weights);
        elseif isa(l,'nnet.cnn.layer.SelfAttentionLayer')
            len = o(1);  ww = 0;
            for pn = {'QueryWeights','KeyWeights','ValueWeights','OutputWeights'}, if isprop(l, pn{1}), ww = ww + numel(l.(pn{1})); end, end
            fc = 2 * (len * ww + 2 * len^2 * l.NumKeyChannels);
        elseif isa(l,'nnet.cnn.layer.BatchNormalizationLayer'), fo = 2 * nOut;
        elseif isa(l,'nnet.cnn.layer.ReLULayer'),               fo = nOut;
        elseif isa(l,'nnet.cnn.layer.SigmoidLayer'),            fo = 4 * nOut;
        elseif isa(l,'nnet.cnn.layer.AdditionLayer') || isa(l,'nnet.cnn.layer.MultiplicationLayer'), fo = nOut;
        elseif isa(l,'nnet.cnn.layer.GlobalAveragePooling2DLayer')
            k = find(strcmp(names, src(l.Name)));  fo = numel(extractdata(outs{k}));
        elseif isa(l,'nnet.cnn.layer.Resize2DLayer'),           fo = 7 * nOut;
        elseif isa(l,'nnet.cnn.layer.LayerNormalizationLayer'), fo = 5 * nOut;
        end
        rows(end+1,:) = {l.Name, typ, sprintf('%dx%dx%d', o(1), o(2), o(3)), w, fc, fo};
        tot.params = tot.params + w;  tot.flopsConv = tot.flopsConv + fc;  tot.flopsOther = tot.flopsOther + fo;
    end
    T = cell2table(rows, 'VariableNames', {'Layer','Type','OutputSize','Weights','FLOPs_conv','FLOPs_other'});
    T.Share_pct = 100 * (T.FLOPs_conv + T.FLOPs_other) / (tot.flopsConv + tot.flopsOther);
    T = [T; {'TOTAL', '', '', tot.params, tot.flopsConv, tot.flopsOther, 100}];
end

function ms = latency(net, x1)
    for k = 1:10, predict(net, x1, 'ExecutionEnvironment', 'cpu'); end
    t = zeros(100, 1);
    for k = 1:100, t0 = tic; predict(net, x1, 'ExecutionEnvironment', 'cpu'); t(k) = toc(t0); end
    ms = 1000 * median(t);
end

function pil = pilotGroups(nTx, nRx)
    sp = hSimParameters(nTx, nRx);
    idx = nrPDSCHDMRSIndices(sp.Carrier, sp.PDSCH);
    K = 612;  plane = K * 14;
    pil.re = cell(1, nTx);  pil.grp = cell(1, nTx);
    for v = 1:nTx
        re = mod(double(idx(:, v)) - 1, plane) + 1;
        [sub, sym] = ind2sub([K 14], re);
        g = hCDMGroups(sub, sym, sp.PDSCH.DMRS.CDMLengths);
        G = max(g);  m = accumarray(g, 1);  assert(all(m == m(1)), 'Nhom CDM khong deu');
        R = zeros(G, m(1));
        for gg = 1:G, R(gg, :) = re(g == gg).'; end
        pil.re{v} = R;
    end
end

function [Rf, RtMap] = estimateCov(fl)
    Rf = zeros(612);  nF = 0;  RtMap = containers.Map('KeyType', 'double', 'ValueType', 'any');  cntT = containers.Map('KeyType','double','ValueType','double');
    for j = 1:numel(fl)
        S = load(fullfile(fl(j).folder, fl(j).name), 'testLabels', 'testMeta');
        H = double(S.testLabels);  sz = size(H);  N = sz(5);
        Hf = reshape(H, 612, []);  Rf = Rf + Hf * Hf';  nF = nF + size(Hf, 2);
        fd = S.testMeta.doppler(:);
        for n = 1:N
            Ht = reshape(permute(H(:,:,:,:,n), [2 1 3 4]), 14, []);
            R = Ht * Ht' / size(Ht, 2);
            if isKey(RtMap, fd(n)), RtMap(fd(n)) = RtMap(fd(n)) + R; cntT(fd(n)) = cntT(fd(n)) + 1;
            else, RtMap(fd(n)) = R; cntT(fd(n)) = 1; end
        end
    end
    Rf = Rf / nF;
    for k = cell2mat(keys(RtMap))
        R = RtMap(k) / cntT(k);  RtMap(k) = R / mean(real(diag(R)));
    end
end

function s2 = noiseVar(Hls, H, pil)
    [~, ~, nRx, nTx, N] = size(Hls);  acc = 0;  cnt = 0;
    for v = 1:nTx
        R = pil.re{v};
        for n = 1:N
            for r = 1:nRx
                a = Hls(:,:,r,v,n);  h = H(:,:,r,v,n);
                y = a(R(:,1));  ht = mean(h(R), 2);
                acc = acc + sum(abs(y - ht).^2);  cnt = cnt + numel(y);
            end
        end
    end
    s2 = acc / cnt;
end

function Hh = lmmseEst(Hls, fd, Rf, RtMap, s2, pil)
    [K, T, nRx, nTx, N] = size(Hls);  Hh = complex(zeros(size(Hls), 'single'));
    for f = unique(fd(:))'
        Rt = RtMap(f);  nn = find(fd(:) == f);
        for v = 1:nTx
            R = pil.re{v};  [G, m] = size(R);
            [kk, ll] = ind2sub([K T], R);
            Rhy = zeros(K*T, G);
            for j = 1:m
                for gg = 1:G
                    Rhy(:, gg) = Rhy(:, gg) + kron(Rt(:, ll(gg,j)), Rf(:, kk(gg,j))) / m;
                end
            end
            Ryy = zeros(G);
            for j1 = 1:m
                for j2 = 1:m
                    Ryy = Ryy + Rf(kk(:,j1), kk(:,j2)) .* Rt(ll(:,j1), ll(:,j2)) / m^2;
                end
            end
            W = Rhy / (Ryy + s2 * eye(G));
            for n = nn'
                Y = reshape(Hls(:,:,:,v,n), K*T, nRx);
                Hh(:,:,:,v,n) = reshape(single(W * double(Y(R(:,1), :))), K, T, nRx);
            end
        end
    end
end

function [RfR, RtMapR, tauHat] = robustCov(Hls, fd, s2, pil)
    tauW = 2.34e-6;  df = 30e3;  fdD = 310;  Ts = 0.5e-3 / 14;
    [K, T, nRx, nTx, N] = size(Hls);  acc = 0;  cnt = 0;  z = 0;  dkAll = [];
    for v = 1:nTx
        R = pil.re{v};  [kk, ll] = ind2sub([K T], R(:,1));
        [~, ord] = sortrows([ll kk]);  R1 = R(ord, 1);  kk = kk(ord);  ll = ll(ord);
        nb = find(diff(ll) == 0);
        dkAll = [dkAll; kk(nb+1) - kk(nb)];
        for n = 1:N
            for r = 1:nRx
                a = Hls(:,:,r,v,n);  y = a(R1);
                acc = acc + sum(abs(y).^2);  cnt = cnt + numel(y);
                z = z + sum(y(nb+1) .* conj(y(nb)));
            end
        end
    end
    dk = median(dkAll);
    tauHat = -angle(z) / (2*pi*dk*df);
    P = max(acc/cnt - s2, 1e-6 * acc/cnt);
    d = (0:K-1)';
    c = exp(-1j*2*pi*d*df*tauHat) .* sincn(d*df*tauW);
    RfR = P * toeplitz(c, conj(c));
    Rt = toeplitz(besselj(0, 2*pi*fdD*Ts*(0:T-1)));
    RtMapR = containers.Map('KeyType', 'double', 'ValueType', 'any');
    for f = unique(fd(:))', RtMapR(f) = Rt; end
end

function mp = sameRt(fd, Rt)
    mp = containers.Map('KeyType', 'double', 'ValueType', 'any');
    for f = unique(fd(:))', mp(f) = Rt; end
end

function y = sincn(x)
    y = ones(size(x));  nz = x ~= 0;  y(nz) = sin(pi*x(nz)) ./ (pi*x(nz));
end

function [fl, ms, msSlow, maxDiff] = lsCost(nTx, nRx)
    sp = hSimParameters(nTx, nRx);  carrier = sp.Carrier;  pdsch = sp.PDSCH;
    sym = nrPDSCHDMRS(carrier, pdsch);  idx = nrPDSCHDMRSIndices(carrier, pdsch);
    cdm = pdsch.DMRS.CDMLengths;  K = 612;  plane = K * 14;
    rx = complex(randn(K, 14, nRx), randn(K, 14, nRx));
    [symGrid, subGrid] = meshgrid(1:14, 1:K);
    Wint = cell(1, nTx);  re = cell(1, nTx);  grp = cell(1, nTx);
    for L = 1:nTx
        re{L} = mod(double(idx(:, L)) - 1, plane) + 1;
        [sb, sy] = ind2sub([K 14], re{L});
        grp{L} = hCDMGroups(sb, sy, cdm);
        Np = numel(re{L});  ri = cell(Np, 1);  vi = cell(Np, 1);
        F = scatteredInterpolant(sy, sb, zeros(Np, 1), 'linear', 'nearest');
        for p = 1:Np
            F.Values = double((1:Np)' == p);
            w = F(symGrid, subGrid);  nz = find(abs(w(:)) > 1e-12);
            ri{p} = nz;  vi{p} = w(nz);
        end
        ci = arrayfun(@(p) p * ones(numel(ri{p}), 1), (1:Np)', 'UniformOutput', false);
        Wint{L} = sparse(cell2mat(ri), cell2mat(ci), cell2mat(vi), plane, Np);
    end
    fast = @() lsFast(rx, sym, re, grp, Wint, nTx, nRx);
    Hf = fast();
    Hs = hLSInterpolate(rx, idx, sym, nTx, cdm);
    maxDiff = max(abs(Hf(:) - Hs(:))) / max(abs(Hs(:)));
    t = zeros(50, 1);
    for k = 1:50, t0 = tic; fast(); t(k) = toc(t0); end
    ms = 1000 * median(t);
    t = zeros(5, 1);
    for k = 1:5, t0 = tic; hLSInterpolate(rx, idx, sym, nTx, cdm); t(k) = toc(t0); end
    msSlow = 1000 * median(t);
    nnzW = sum(cellfun(@nnz, Wint)) / nTx;  Np = numel(re{1});
    fl = nTx * nRx * (6*Np + 2*Np + 8*nnzW);
end

function H = lsFast(rx, sym, re, grp, Wint, nTx, nRx)
    K = size(rx, 1);  H = complex(zeros(K, 14, nRx, nTx));
    R = reshape(rx, [], nRx);
    for L = 1:nTx
        p = sym(:, L);  Y = R(re{L}, :) .* (conj(p) ./ abs(p).^2);
        g = grp{L};  cnt = accumarray(g, 1);
        M = zeros(max(g), nRx);
        for r = 1:nRx, M(:, r) = (accumarray(g, real(Y(:, r))) + 1j * accumarray(g, imag(Y(:, r)))) ./ cnt; end
        H(:, :, :, L) = reshape(Wint{L} * M(g, :), K, 14, nRx);
    end
end

function Xp = padMIMO(H, nTx, nRx, numCh)
    [K, T, ~, ~, N] = size(H);
    Hc = reshape(H, K, T, nRx*nTx, N);
    Xp = zeros(K, T, numCh, N, 'single');
    Xp(:,:,1:2:2*nRx*nTx,:) = real(Hc);
    Xp(:,:,2:2:2*nRx*nTx,:) = imag(Hc);
end

function sp = hSimParameters(nTx, nRx)
    sp.Carrier = nrCarrierConfig;
    sp.Carrier.NSizeGrid = 51;
    sp.Carrier.SubcarrierSpacing = 30;
    sp.Carrier.CyclicPrefix = 'Normal';
    sp.Carrier.NCellID = 2;

    sp.PDSCH = nrPDSCHConfig;
    sp.PDSCH.NumLayers = nTx;
    sp.PDSCH.PRBSet = 0:sp.Carrier.NSizeGrid-1;
    sp.PDSCH.SymbolAllocation = [0, sp.Carrier.SymbolsPerSlot];
    sp.PDSCH.MappingType = 'A';
    sp.PDSCH.NID = sp.Carrier.NCellID;
    sp.PDSCH.RNTI = 1;
    sp.PDSCH.VRBToPRBInterleaving = 0;
    sp.PDSCH.Modulation = '16QAM';

    sp.PDSCH.DMRS.DMRSConfigurationType = 2;
    sp.PDSCH.DMRS.DMRSPortSet = 0:nTx-1;
    sp.PDSCH.DMRS.DMRSTypeAPosition = 2;
    sp.PDSCH.DMRS.DMRSAdditionalPosition = 1;
    if nTx > 6
        sp.PDSCH.DMRS.DMRSLength = 2;
    else
        sp.PDSCH.DMRS.DMRSLength = 1;
    end
    sp.PDSCH.DMRS.NumCDMGroupsWithoutData = 3;
    sp.PDSCH.DMRS.NIDNSCID = 1;
    sp.PDSCH.DMRS.NSCID = 0;
end

function hest = hLSInterpolate(rxGrid, dmrsIndices, dmrsSymbols, nTx, cdmLengths)
    [K, Nsym, Nrx] = size(rxGrid);
    if Nsym < 14
        rxGrid = cat(2, rxGrid, zeros(K, 14 - Nsym, Nrx));
    end
    planeSize = K * 14;
    [symGrid, subGrid] = meshgrid(1:14, 1:K);
    hest = complex(zeros(K, 14, Nrx, nTx));

    for L = 1:nTx
        pilot = dmrsSymbols(:, L);
        idxIn = mod(double(dmrsIndices(:, L)) - 1, planeSize) + 1;
        [sub, sym] = ind2sub([K, 14], idxIn);

        rxP = zeros(numel(idxIn), Nrx);
        for r = 1:Nrx
            plane = rxGrid(:, :, r);
            rxP(:, r) = plane(idxIn);
        end

        Hls = rxP .* conj(pilot) ./ abs(pilot).^2;

        grp = hCDMGroups(sub, sym, cdmLengths);
        cntG = accumarray(grp, 1);
        for r = 1:Nrx
            mR = accumarray(grp, real(Hls(:, r))) ./ cntG;
            mI = accumarray(grp, imag(Hls(:, r))) ./ cntG;
            Hls(:, r) = mR(grp) + 1j * mI(grp);
        end

        for r = 1:Nrx
            Fr = scatteredInterpolant(sym, sub, real(Hls(:, r)), 'linear', 'nearest');
            Fi = scatteredInterpolant(sym, sub, imag(Hls(:, r)), 'linear', 'nearest');
            hest(:, :, r, L) = Fr(symGrid, subGrid) + 1j * Fi(symGrid, subGrid);
        end
    end
end

function grp = hCDMGroups(sub, sym, cdmLengths)
    fd = cdmLengths(1);  td = cdmLengths(2);
    n = numel(sub);
    [~, order] = sortrows([sym sub]);
    rankInSym = zeros(n, 1);
    symSorted = sym(order);
    cnt = 0;
    for t = 1:n
        if t == 1 || symSorted(t) ~= symSorted(t-1), cnt = 0; end
        rankInSym(order(t)) = cnt;  cnt = cnt + 1;
    end
    freqBlock = floor(rankInSym / fd);

    uSym = unique(sym);
    if td > 1
        blk = cumsum([1; diff(uSym) > 1]);
    else
        blk = (1:numel(uSym)).';
    end
    [~, loc] = ismember(sym, uSym);
    timeBlock = blk(loc);

    [~, ~, grp] = unique([timeBlock freqBlock], 'rows');
end
