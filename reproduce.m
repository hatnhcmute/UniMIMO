function reproduce(mode, varargin)

if nargin < 1, mode = 'quick'; end
p = inputParser;
p.addParameter('Stages', {'data', 'baseline', 'revision'});
p.addParameter('Seeds', []);
p.addParameter('Groups', '');
p.addParameter('LowRAM', false);
p.addParameter('Train', true);
p.parse(varargin{:});
o = p.Results;
quick = strcmpi(mode, 'quick');
assert(quick || strcmpi(mode, 'full'), 'mode must be ''quick'' or ''full''.');
stages = cellstr(lower(string(o.Stages)));

root = fileparts(mfilename('fullpath'));
oldDir = cd(root);
backHome = onCleanup(@() cd(oldDir));
addpath(fullfile(root, 'src', 'baseline'), fullfile(root, 'src', 'revision'), ...
        fullfile(root, 'src', 'layers'), fullfile(root, 'tools'));
checkToolboxes();

steps = {};
if ismember('data', stages)
    steps(end+1, :) = {'MIMO_code_dataset_v2', {}, 'Dataset_v2: training and test data'};
    steps(end+1, :) = {'MIMO_dataset_v3',  {}, 'Dataset_v3: additional test sets'};
end
if ismember('baseline', stages)
    steps(end+1, :) = {'MIMO_train_eval_v2', {'UNIMIMO_PERCFG', '0'}, 'Seed-42 models'};
    steps(end+1, :) = {'MIMO_eval_v2',       {}, 'Evaluation of the seed-42 models'};
end
if ismember('revision', stages)
    env = {};
    if ~isempty(o.Seeds),  env = [env, {'UNIMIMO_SEEDS', num2str(o.Seeds)}]; end
    if ~isempty(o.Groups), env = [env, {'UNIMIMO_GROUPS', char(o.Groups)}]; end
    if o.LowRAM,           env = [env, {'UNIMIMO_LOWRAM', '1'}]; end
    if o.Train, steps(end+1, :) = {'MIMO_train_v3', env, 'Additional models'}; end
    steps(end+1, :) = {'MIMO_eval_v3', {}, 'Evaluation: tables T01-T16'};
    steps(end+1, :) = {'MIMO_dsmismatch',  {}, 'Delay-spread mismatch: tables T17-T18'};
    steps(end+1, :) = {'make_figures',     {}, 'Figures 2-7'};
end

logFile = sprintf('reproduce_log_%s.txt', datestr(now, 'yyyymmdd_HHMMSS'));
diary(logFile);  diary on;
cleaner = onCleanup(@() finish());
setenv('UNIMIMO_QUICK', num2str(quick));
fprintf('==== Uni-MIMO reproduction, mode %s, %s ====\n', upper(mode), datestr(now));
tAll = tic;
for s = 1:size(steps, 1)
    [name, env, desc] = steps{s, :};
    for e = 1:2:numel(env), setenv(env{e}, env{e + 1}); end
    fprintf('\n######## Step %d/%d: %s (%s) ########\n', s, size(steps, 1), desc, name);
    t0 = tic;
    try
        runScript(name);
    catch ME
        fprintf(2, '\nStep "%s" failed after %.1f min:\n%s\n', desc, toc(t0) / 60, ...
                getReport(ME, 'extended'));
        fprintf(2, 'Later steps were not run. Log: %s\n', logFile);
        return;
    end
    for e = 1:2:numel(env), setenv(env{e}, ''); end
    close all;
    fprintf('==> "%s" finished in %.1f min\n', desc, toc(t0) / 60);
end
fprintf('\n==== All %d steps finished in %.2f h. Log: %s ====\n', ...
        size(steps, 1), toc(tAll) / 3600, logFile);
end

function runScript(name)
    run(name);
end

function finish()
    for v = {'UNIMIMO_QUICK', 'UNIMIMO_FRESH', 'UNIMIMO_PERCFG', 'UNIMIMO_EVALDIR', ...
             'UNIMIMO_SEEDS', 'UNIMIMO_GROUPS', 'UNIMIMO_LOWRAM'}
        setenv(v{1}, '');
    end
    diary off;
end

function checkToolboxes()
    need = {'5G Toolbox', 'Deep Learning Toolbox', 'Image Processing Toolbox'};
    v = ver;  have = {v.Name};
    miss = need(~ismember(need, have));
    if ~isempty(miss)
        error('Missing toolbox(es): %s', strjoin(miss, ', '));
    end
    if verLessThan('matlab', '9.14')
        warning('The code was developed with MATLAB R2023a (9.14); older releases are untested.');
    end
end
