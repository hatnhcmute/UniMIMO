clear; close all; clc;

QUICK_TEST = true;
if ~isempty(getenv('UNIMIMO_QUICK'))
    QUICK_TEST = strcmp(getenv('UNIMIMO_QUICK'), '1');
end

rng(42);

nTx_list = [2, 4, 8];
nRx_list = [2, 4, 8];

if QUICK_TEST
    samplesPerFile    = 10;
    testSamplesPerSNR = 5;
    outputDir = 'Dataset_v2_QUICKTEST';
else
    samplesPerFile    = 500;
    testSamplesPerSNR = 200;
    outputDir = 'Dataset_v2';
end

snr_range     = -20:5:20;
tdl_models    = {'TDL-A','TDL-B','TDL-C','TDL-D','TDL-E'};
doppler_range = 10:50:310;
delaySpread   = 300e-9;

testConfigs  = [2 8];
testSNRs     = -10:5:20;
testProfile  = 'TDL-C';
testSeed     = 2027;

FRESH = strcmp(getenv('UNIMIMO_FRESH'), '1');
if FRESH
    rng(2028);
    samplesPerFile    = 50;
    testSamplesPerSNR = 200;
    snr_range = -10:5:20;
    testSeed  = 2029;
    outputDir = 'Dataset_v2_fresh';
end

if ~exist(outputDir, 'dir'), mkdir(outputDir); end
tStart = tic;

for nTx = nTx_list
    for nRx = nRx_list
        fileName = fullfile(outputDir, sprintf('MIMO_%dx%d.mat', nTx, nRx));
        if exist(fileName, 'file')
            fprintf('Bo qua %s (da ton tai)\n', fileName);
            continue;
        end
        fprintf('Dang tao du lieu cho cau hinh %dx%d (%d mau)...\n', nTx, nRx, samplesPerFile);

        trainData   = complex(zeros(612, 14, nRx, nTx, samplesPerFile, 'single'));
        trainLabels = complex(zeros(612, 14, nRx, nTx, samplesPerFile, 'single'));
        metaData.snr     = zeros(samplesPerFile, 1);
        metaData.tdl     = strings(samplesPerFile, 1);
        metaData.doppler = zeros(samplesPerFile, 1);
        metaData.seed    = zeros(samplesPerFile, 1);

        for i = 1:samplesPerFile
            this_snr     = snr_range(randi(numel(snr_range)));
            this_tdl     = tdl_models{randi(numel(tdl_models))};
            this_doppler = doppler_range(randi(numel(doppler_range)));
            this_seed    = randi(2^31 - 1);

            [d, l] = hGenerateOneSample(nTx, nRx, this_snr, this_tdl, ...
                                        this_doppler, delaySpread, this_seed);
            trainData(:,:,:,:,i)   = single(d);
            trainLabels(:,:,:,:,i) = single(l);

            metaData.snr(i)     = this_snr;
            metaData.tdl(i)     = this_tdl;
            metaData.doppler(i) = this_doppler;
            metaData.seed(i)    = this_seed;

            if mod(i, max(1, round(samplesPerFile/5))) == 0
                fprintf('   %3d%%  (%.1f phut)\n', round(i/samplesPerFile*100), toc(tStart)/60);
            end
        end
        save(fileName, 'trainData', 'trainLabels', 'metaData', '-v7.3');
        clear trainData trainLabels metaData
    end
end

rng(testSeed);
for k = 1:size(testConfigs, 1)
    nTx = testConfigs(k, 1);  nRx = testConfigs(k, 2);
    for snr = testSNRs
        fileName = fullfile(outputDir, sprintf('TEST_%dx%d_SNR%+d.mat', nTx, nRx, snr));
        if exist(fileName, 'file')
            fprintf('Bo qua %s (da ton tai)\n', fileName);
            continue;
        end
        fprintf('Tap test %dx%d, %s, SNR = %+d dB...\n', nTx, nRx, testProfile, snr);

        testData   = complex(zeros(612, 14, nRx, nTx, testSamplesPerSNR, 'single'));
        testLabels = complex(zeros(612, 14, nRx, nTx, testSamplesPerSNR, 'single'));
        testMeta.snr     = snr;
        testMeta.tdl     = testProfile;
        testMeta.doppler = zeros(testSamplesPerSNR, 1);
        testMeta.seed    = zeros(testSamplesPerSNR, 1);

        for i = 1:testSamplesPerSNR
            this_doppler = doppler_range(randi(numel(doppler_range)));
            this_seed    = randi(2^31 - 1);
            [d, l] = hGenerateOneSample(nTx, nRx, snr, testProfile, ...
                                        this_doppler, delaySpread, this_seed);
            testData(:,:,:,:,i)   = single(d);
            testLabels(:,:,:,:,i) = single(l);
            testMeta.doppler(i) = this_doppler;
            testMeta.seed(i)    = this_seed;
        end
        save(fileName, 'testData', 'testLabels', 'testMeta', '-v7.3');
        clear testData testLabels testMeta
    end
end
fprintf('--- DA TAO XONG DATASET (%.1f phut) ---\n', toc(tStart)/60);

fprintf('\n=== KIEM TRA DU LIEU ===\n');
S = load(fullfile(outputDir, 'MIMO_2x2.mat'), 'trainLabels', 'metaData');
L = reshape(S.trainLabels, [], size(S.trainLabels, 5)).';
nUnique = size(unique(round([real(L(:,1:50)) imag(L(:,1:50))], 5), 'rows'), 1);
fprintf('MIMO_2x2: %d mau, %d kenh khac nhau\n', size(L,1), nUnique);

fprintf('NMSE cua uoc luong LS (dau vao) tren tap test %dx%d:\n', testConfigs(1,1), testConfigs(1,2));
for snr = testSNRs
    T = load(fullfile(outputDir, sprintf('TEST_%dx%d_SNR%+d.mat', ...
             testConfigs(1,1), testConfigs(1,2), snr)), 'testData', 'testLabels');
    e = T.testData(:) - T.testLabels(:);
    nmse = 10*log10(sum(abs(e).^2) / sum(abs(T.testLabels(:)).^2));
    fprintf('   SNR = %+3d dB : NMSE(LS) = %6.2f dB\n', snr, nmse);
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
