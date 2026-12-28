function make_checksums(dataDir, outFile)
if nargin < 1, dataDir = 'Dataset_v2'; end
if nargin < 2
    if ~exist('checksums', 'dir'), mkdir('checksums'); end
    [~, nm] = fileparts(dataDir);
    outFile = fullfile('checksums', [nm '_checksums.csv']);
end
files = dir(fullfile(dataDir, '*.mat'));
assert(~isempty(files), 'No .mat files in %s', dataDir);
C = {};
for k = 1:numel(files)
    f = fullfile(dataDir, files(k).name);
    vars = who('-file', f);
    if ismember('metaData', vars)
        xName = 'trainData';  yName = 'trainLabels';  mName = 'metaData';
    elseif ismember('testMeta', vars)
        xName = 'testData';   yName = 'testLabels';   mName = 'testMeta';
    else
        continue;
    end
    fprintf('Reading %s ...\n', files(k).name);
    M = load(f, mName);  M = M.(mName);
    S = load(f, xName);  eX = energy(S.(xName));  clear S
    S = load(f, yName);  eY = energy(S.(yName));  clear S
    n = numel(eX);
    C(end+1, :) = {repmat(string(files(k).name), n, 1), (1:n)', expand(M.snr, n), ...
                   string(expand(M.tdl, n)), expand(M.doppler, n), expand(M.seed, n), eX(:), eY(:)};
end
assert(~isempty(C), 'No dataset files found in %s', dataDir);
T = table(vertcat(C{:,1}), vertcat(C{:,2}), vertcat(C{:,3}), vertcat(C{:,4}), ...
          vertcat(C{:,5}), vertcat(C{:,6}), vertcat(C{:,7}), vertcat(C{:,8}), ...
          'VariableNames', {'File','Index','SNR_dB','TDL','Doppler_Hz','ChannelSeed','EnergyInput','EnergyLabel'});
writetable(T, outFile);
fprintf('Wrote %s (%d samples in %d files)\n', outFile, height(T), size(C, 1));
end

function e = energy(X)
n = size(X, ndims(X));
e = sum(reshape(abs(double(X)).^2, [], n), 1).';
end

function v = expand(v, n)
if ischar(v), v = string(v); end
v = v(:);
if numel(v) == 1, v = repmat(v, n, 1); end
end
