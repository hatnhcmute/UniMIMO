function package_release(outDir)
if nargin < 1, outDir = 'release'; end
if ~exist(outDir, 'dir'), mkdir(outDir); end
nets = [listFiles(fullfile('Results_v2', 'checkpoints'), '*.mat'); ...
        listFiles(fullfile('Results_v3', 'checkpoints'), '*.mat'); ...
        listFiles('Results_v2', 'trainedNets.mat'); ...
        listFiles('Results_v3', 'split_v3.mat')];
res  = [listFiles('Results_v2', '*.csv'); listFiles('Results_v2', '*.pdf'); ...
        listFiles('Results_v3', '*.csv'); listFiles('Results_v3', '*.pdf'); ...
        listFiles('checksums', '*.csv')];
assert(~isempty(nets), 'No trained networks found. Run reproduce first.');
zip(fullfile(outDir, 'UniMIMO_trained_networks.zip'), nets);
zip(fullfile(outDir, 'UniMIMO_results.zip'), res);
fprintf('Packed %d network files and %d result files into %s\n', numel(nets), numel(res), outDir);
end

function f = listFiles(d, pat)
    s = dir(fullfile(d, pat));
    f = fullfile(d, {s.name})';
    if isempty(f), f = cell(0, 1); end
end
