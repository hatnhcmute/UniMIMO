clear; close all; clc;

QUICK_TEST = true;
if ~isempty(getenv('UNIMIMO_QUICK')), QUICK_TEST = strcmp(getenv('UNIMIMO_QUICK'), '1'); end

if QUICK_TEST
    outputDir = 'Dataset_v3_QUICKTEST';  nUnseen = 4;  nSweep = 3;  nLow = 3;
else
    outputDir = 'Dataset_v3';            nUnseen = 100; nSweep = 100; nLow = 200;
end
if ~exist(outputDir, 'dir'), mkdir(outputDir); end

delaySpread   = 300e-9;
tdl_models    = {'TDL-A','TDL-B','TDL-C','TDL-D','TDL-E'};
doppler_range = 10:50:310;
fc            = 3.5e9;
tStart = tic;

rng(3031);
unseenCfg = [3 3; 2 6; 6 2; 4 6; 6 4; 6 6];
for k = 1:size(unseenCfg, 1)
    nTx = unseenCfg(k,1);  nRx = unseenCfg(k,2);
    fileName = fullfile(outputDir, sprintf('UNSEEN_%dx%d.mat', nTx, nRx));
    if exist(fileName, 'file'), fprintf('Bo qua %s\n', fileName); continue; end
    fprintf('Cau hinh chua thay %dx%d (%d mau)...\n', nTx, nRx, nUnseen);
    testData   = complex(zeros(612, 14, nRx, nTx, nUnseen, 'single'));
    testLabels = testData;
    testMeta = struct('snr', zeros(nUnseen,1), 'tdl', strings(nUnseen,1), ...
                      'doppler', zeros(nUnseen,1), 'seed', zeros(nUnseen,1));
    for i = 1:nUnseen
        snrL = -10:5:20;  snr = snrL(randi(numel(snrL)));  tdl = tdl_models{randi(5)};
        fd  = doppler_range(randi(numel(doppler_range)));  sd = randi(2^31 - 1);
        [d, l] = hGenerateOneSample(nTx, nRx, snr, tdl, fd, delaySpread, sd);
        testData(:,:,:,:,i) = single(d);  testLabels(:,:,:,:,i) = single(l);
        testMeta.snr(i) = snr;  testMeta.tdl(i) = tdl;  testMeta.doppler(i) = fd;  testMeta.seed(i) = sd;
    end
    save(fileName, 'testData', 'testLabels', 'testMeta', '-v7.3');
end

rng(3032);
sweepFd  = [10 60 110 160 210 260 310 500 800 1000 1200];
sweepSNR = [0 10];
chSeeds    = randi(2^31 - 1, nSweep, 1);
noiseSeeds = randi(2^31 - 1, nSweep, 1);
for snr = sweepSNR
    for fd = sweepFd
        fileName = fullfile(outputDir, sprintf('DOPSWEEP_2x8_SNR%+d_fd%d.mat', snr, fd));
        if exist(fileName, 'file'), fprintf('Bo qua %s\n', fileName); continue; end
        fprintf('Quet Doppler: SNR %+d dB, fd = %d Hz (%.0f km/h tai 3.5 GHz)...\n', snr, fd, fd*3e8/fc*3.6);
        testData   = complex(zeros(612, 14, 8, 2, nSweep, 'single'));
        testLabels = testData;
        for i = 1:nSweep
            rng(noiseSeeds(i));
            [d, l] = hGenerateOneSample(2, 8, snr, 'TDL-C', fd, delaySpread, chSeeds(i));
            testData(:,:,:,:,i) = single(d);  testLabels(:,:,:,:,i) = single(l);
        end
        testMeta = struct('snr', snr, 'tdl', "TDL-C", 'doppler', fd*ones(nSweep,1), ...
                          'seed', chSeeds, 'noiseSeed', noiseSeeds, 'fc', fc);
        save(fileName, 'testData', 'testLabels', 'testMeta', '-v7.3');
    end
end

rng(3033);
for snr = [-20 -15]
    fileName = fullfile(outputDir, sprintf('TEST_2x8_SNR%+d.mat', snr));
    if exist(fileName, 'file'), fprintf('Bo qua %s\n', fileName); continue; end
    fprintf('Tap test 2x8, TDL-C, SNR %+d dB...\n', snr);
    testData   = complex(zeros(612, 14, 8, 2, nLow, 'single'));
    testLabels = testData;
    testMeta = struct('snr', snr, 'tdl', "TDL-C", 'doppler', zeros(nLow,1), 'seed', zeros(nLow,1));
    for i = 1:nLow
        fd = doppler_range(randi(numel(doppler_range)));  sd = randi(2^31 - 1);
        [d, l] = hGenerateOneSample(2, 8, snr, 'TDL-C', fd, delaySpread, sd);
        testData(:,:,:,:,i) = single(d);  testLabels(:,:,:,:,i) = single(l);
        testMeta.doppler(i) = fd;  testMeta.seed(i) = sd;
    end
    save(fileName, 'testData', 'testLabels', 'testMeta', '-v7.3');
end
fprintf('--- XONG Dataset_v3 (%.1f phut) ---\n', toc(tStart)/60);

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
