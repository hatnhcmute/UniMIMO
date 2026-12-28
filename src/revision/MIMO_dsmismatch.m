clear; close all; clc;

QUICK_TEST = false;
if ~isempty(getenv('UNIMIMO_QUICK')), QUICK_TEST = strcmp(getenv('UNIMIMO_QUICK'), '1'); end
if QUICK_TEST
    dataDir = 'Dataset_v2_QUICKTEST';  resultDir = 'Results_v3_QUICKTEST';
    ckV2 = fullfile('Results_v2_QUICKTEST', 'checkpoints');
    outDir = 'Dataset_v4_QUICKTEST';  nPer = 4;  SEEDS = [42 43];
else
    dataDir = 'Dataset_v2';  resultDir = 'Results_v3';
    ckV2 = fullfile('Results_v2', 'checkpoints');
    outDir = 'Dataset_v4';  nPer = 100;  SEEDS = 42:46;
end
ckV3 = fullfile(resultDir, 'checkpoints');
if ~exist(outDir, 'dir'), mkdir(outDir); end

dsList  = [100 300 1000];
snrList = [-10 0 10 20];
doppler_range = 10:50:310;
numCh = 128;  miniBatch = 16;  NBOOT = 2000;
tAll = tic;

rng(3034);
nC = numel(dsList) * numel(snrList);
allSeed = randi(2^31 - 1, nPer, nC);
allFd   = doppler_range(randi(numel(doppler_range), nPer, nC));
c = 0;
for ds = dsList
    for snr = snrList
        c = c + 1;
        fileName = fullfile(outDir, sprintf('DS_2x8_TDLC_ds%04d_SNR%+d.mat', ds, snr));
        if exist(fileName, 'file'), fprintf('Bo qua %s\n', fileName); continue; end
        fprintf('Tao %s (%d mau)...\n', fileName, nPer);
        testData   = complex(zeros(612, 14, 8, 2, nPer, 'single'));
        testLabels = testData;
        for i = 1:nPer
            [d, l] = hGenerateOneSample(2, 8, snr, 'TDL-C', allFd(i,c), ds*1e-9, allSeed(i,c));
            testData(:,:,:,:,i) = single(d);  testLabels(:,:,:,:,i) = single(l);
        end
        testMeta = struct('snr', snr, 'tdl', "TDL-C", 'doppler', allFd(:,c), ...
                          'seed', allSeed(:,c), 'delaySpread_ns', ds);
        save(fileName, 'testData', 'testLabels', 'testMeta', '-v7.3');
    end
end
fprintf('--- Xong du lieu (%.1f phut) ---\n', toc(tAll)/60);

M = struct('key', {}, 'name', {}, 'seed', {}, 'type', {}, 'net', {}, 'cfg', {});
for nm = {'UniMIMO_Lite', 'UNet', 'UNet_Res'}
    for sd = SEEDS
        if sd == 42, f = fullfile(ckV2, ['net_' nm{1} '.mat']);
        else,        f = fullfile(ckV3, sprintf('net_%s_s%d.mat', nm{1}, sd)); end
        M = addModel(M, f, nm{1}, sd, 'std', []);
    end
end
M = addModel(M, fullfile(ckV3, 'net_LiteOversample.mat'), 'LiteOversample', 42, 'std', []);
for sd = 43:46
    M = addModel(M, fullfile(ckV3, sprintf('net_LiteOversample_s%d.mat', sd)), 'LiteOversample', sd, 'std', []);
end
fprintf('Da nap %d mang.\n', numel(M));

SP = load(fullfile(resultDir, 'split_v3.mat'));
files = dir(fullfile(dataDir, 'MIMO_*x*.mat'));
off = [0; cumsum(SP.nPer)];
RfTr = zeros(612);  nFTr = 0;  RtTr = zeros(14);  nTTr = 0;
for k = 1:numel(files)
    fprintf('Hiep phuong sai tap huan luyen: %s\n', files(k).name);
    S = load(fullfile(dataDir, files(k).name), 'trainLabels');
    rowsTr = SP.idTr(SP.cfgIdx(SP.idTr) == k) - off(k);
    Htr = double(S.trainLabels(:,:,:,:,rowsTr));  clear S
    Hf = reshape(Htr, 612, []);  RfTr = RfTr + Hf * Hf';  nFTr = nFTr + size(Hf, 2);  clear Hf
    Ht = reshape(permute(Htr, [2 1 3 4 5]), 14, []);  RtTr = RtTr + Ht * Ht';  nTTr = nTTr + size(Ht, 2);
    clear Htr Ht
end
RfTr = RfTr / nFTr;  RtTr = RtTr / nTTr;  RtTr = RtTr / mean(real(diag(RtTr)));

pil = pilotGroups(2, 8);
blk = {};
for ds = dsList
    fl = dir(fullfile(outDir, sprintf('DS_2x8_TDLC_ds%04d_SNR*.mat', ds)));
    [Rf, RtMap] = estimateCov(fl);
    for j = 1:numel(fl)
        S = load(fullfile(fl(j).folder, fl(j).name));  N = size(S.testData, 5);
        Xp = padMIMO(S.testData, 2, 8, numCh);  Yp = padMIMO(S.testLabels, 2, 8, numCh);
        B = evalBlock(M, Xp, Yp, 32, 2, 8, miniBatch);
        sig2 = noiseVar(S.testData, S.testLabels, pil);
        H1 = lmmseEst(S.testData, S.testMeta.doppler, Rf, RtMap, sig2, pil);
        B.E.LMMSE = sampleErr(padMIMO(H1, 2, 8, numCh), Yp, 32);
        H2 = lmmseEst(S.testData, S.testMeta.doppler, RfTr, sameRt(S.testMeta.doppler, RtTr), sig2, pil);
        B.E.LMMSE_train = sampleErr(padMIMO(H2, 2, 8, numCh), Yp, 32);
        [RfR, RtR] = robustCov(S.testData, S.testMeta.doppler, sig2, pil);
        H3 = lmmseEst(S.testData, S.testMeta.doppler, RfR, RtR, sig2, pil);
        B.E.LMMSE_robust = sampleErr(padMIMO(H3, 2, 8, numCh), Yp, 32);
        B.meta = table(repmat(S.testMeta.snr, N, 1), S.testMeta.doppler(:), repmat(ds, N, 1), ...
                       'VariableNames', {'snr', 'fd', 'ds'});
        blk{end+1} = B;
        nm = @(e) 10*log10(sum(e) / sum(B.sig));
        uni = B.E.(M(find(strcmp({M.name}, 'UniMIMO_Lite'), 1)).key);
        fprintf('  ds %4d ns, SNR %+3d dB: LS %6.2f | Uni-MIMO(s42) %6.2f | LMMSE_train %6.2f | LMMSE oracle %6.2f | robust %6.2f\n', ...
            ds, S.testMeta.snr, nm(B.E.LS), nm(uni), nm(B.E.LMMSE_train), nm(B.E.LMMSE), nm(B.E.LMMSE_robust));
    end
end
D = catBlocks(blk);
models = {'LS', 'LMMSE', 'LMMSE_train', 'LMMSE_robust', 'UniMIMO_Lite', 'LiteOversample', 'UNet', 'UNet_Res'};
models = models(ismember(models, [{'LS','LMMSE','LMMSE_train','LMMSE_robust'}, {M.name}]));
T17 = groupTable(D, M, models, compose('ds%04d_SNR%+d', D.meta.ds, D.meta.snr), 'cond');
disp(T17);  writetable(T17, fullfile(resultDir, 'T17_dsMismatch.csv'));
T17b = groupTable(D, M, models, compose('ds%04d', D.meta.ds), 'ds');
disp(T17b);  writetable(T17b, fullfile(resultDir, 'T17b_dsMismatch_pooled.csv'));

rows = {};
for ref = {'LS', 'LMMSE_train', 'LMMSE_robust', 'LMMSE'}
    for ds = dsList
        rows(end+1,:) = pairStats(D, M, 'UniMIMO_Lite', ref{1}, D.meta.ds == ds, sprintf('ds%04d_ALL', ds), NBOOT);
        for snr = snrList
            ii = D.meta.ds == ds & D.meta.snr == snr;
            rows(end+1,:) = pairStats(D, M, 'UniMIMO_Lite', ref{1}, ii, sprintf('ds%04d_SNR%+d', ds, snr), NBOOT);
        end
    end
end
T18 = cell2table(rows, 'VariableNames', {'Set','ModelA','ModelB','n','gainPooled_dB','CI95_lo','CI95_hi', ...
                 'meanPerSampleDiff_dB','wilcoxon_p','seedGain_mean','seedGain_std'});
writetable(T18, fullfile(resultDir, 'T18_dsMismatch_stats.csv'));
disp(T18(contains(T18.Set, 'ALL'), :));
fprintf('\n==== XONG THI NGHIEM LECH DO TRAI TRE (%.1f phut) ====\n', toc(tAll)/60);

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

function [sampleData, sampleLabel] = hGenerateOneSample(nTx, nRx, snr, tdl, doppler, delaySpread, chSeed)
    simParams = hSimParameters(nTx, nRx);
    carrier = simParams.Carrier;
    pdsch   = simParams.PDSCH;

    channel = nrTDLChannel;
    channel.NumTransmitAntennas = nTx;
    channel.NumReceiveAntennas  = nRx;
    channel.DelayProfile        = tdl;
    channel.MaximumDopplerShift = doppler;
    channel.DelaySpread         = delaySpread;
    channel.RandomStream        = 'mt19937ar with seed';
    channel.Seed                = chSeed;

    waveformInfo = nrOFDMInfo(carrier);
    channel.SampleRate = waveformInfo.SampleRate;

    dmrsSymbols = nrPDSCHDMRS(carrier, pdsch);
    dmrsIndices = nrPDSCHDMRSIndices(carrier, pdsch);
    pdschGrid = nrResourceGrid(carrier, nTx);
    pdschGrid(dmrsIndices) = dmrsSymbols;
    txWaveform = nrOFDMModulate(carrier, pdschGrid);

    chInfo = info(channel);
    maxChDelay = ceil(max(chInfo.PathDelays * channel.SampleRate)) + chInfo.ChannelFilterDelay;
    txWaveform = [txWaveform; zeros(maxChDelay, size(txWaveform, 2))];
    [rxWaveform, pathGains, sampleTimes] = channel(txWaveform);

    N0 = 1 / sqrt(2.0 * nRx * double(waveformInfo.Nfft) * 10^(snr/10));
    rxWaveform = rxWaveform + N0 * complex(randn(size(rxWaveform)), randn(size(rxWaveform)));

    pathFilters = getPathFilters(channel);
    offset = nrPerfectTimingEstimate(pathGains, pathFilters);
    rxWaveform = rxWaveform(1+offset:end, :);
    rxGrid = nrOFDMDemodulate(carrier, rxWaveform);

    sampleLabel = nrPerfectChannelEstimate(carrier, pathGains, pathFilters, offset, sampleTimes);
    sampleData  = hLSInterpolate(rxGrid, dmrsIndices, dmrsSymbols, nTx, pdsch.DMRS.CDMLengths);
end
