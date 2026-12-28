function ok = verify_dataset(dataDir, refFile, relTol)
if nargin < 1, dataDir = 'Dataset_v2'; end
if nargin < 2
    [~, nm] = fileparts(dataDir);
    refFile = fullfile('checksums', [nm '_checksums.csv']);
end
if nargin < 3, relTol = 1e-6; end
ref = readtable(refFile, 'TextType', 'string');
tmp = [tempname '.csv'];
make_checksums(dataDir, tmp);
new = readtable(tmp, 'TextType', 'string');  delete(tmp);
ok = height(ref) == height(new);
if ~ok
    fprintf(2, 'Different number of samples: reference %d, regenerated %d\n', height(ref), height(new));
    return;
end
ref = sortrows(ref, {'File','Index'});  new = sortrows(new, {'File','Index'});
sameMeta = all(ref.File == new.File) && all(ref.Index == new.Index) && ...
           all(ref.SNR_dB == new.SNR_dB) && all(ref.TDL == new.TDL) && ...
           all(ref.Doppler_Hz == new.Doppler_Hz) && all(ref.ChannelSeed == new.ChannelSeed);
dX = max(abs(new.EnergyInput - ref.EnergyInput) ./ max(ref.EnergyInput, eps));
dY = max(abs(new.EnergyLabel - ref.EnergyLabel) ./ max(ref.EnergyLabel, eps));
ok = sameMeta && dX <= relTol && dY <= relTol;
fprintf('Metadata identical: %d | max rel. energy difference: input %.2e, label %.2e\n', sameMeta, dX, dY);
if ok, fprintf('Dataset matches the reference.\n');
else,  fprintf(2, 'Dataset does NOT match the reference.\n'); end
end
