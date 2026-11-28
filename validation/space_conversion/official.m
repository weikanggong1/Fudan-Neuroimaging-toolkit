% All transforms are performed by the installed original CBIG functions.
threads = str2double(getenv('OMP_NUM_THREADS'));
if isfinite(threads) && threads >= 1
    maxNumCompThreads(threads);
end
cbig = getenv('CBIG_CODE_DIR');
fs = getenv('FREESURFER_HOME');
rf = fullfile(cbig, 'stable_projects/registration/Wu2017_RegistrationFusion/bin');
addpath(fullfile(fs, 'matlab'));
addpath(genpath(fullfile(cbig, 'utilities/matlab')));
addpath(genpath(fullfile(cbig, 'external_packages/SD/SDv1.5.1-svn593')));
addpath(fullfile(rf, 'standalone_scripts_for_MNI_fsaverage_projection'), fullfile(rf, 'scripts_final_proj'));
job = jsondecode(fileread(getenv('FNIT_ORACLE_JOB')));
tic;
if strcmp(job.kind, 'reverse')
    data = load(job.input);
    [result, ~] = CBIG_RF_projectfsaverage2Vol_single(data.left, data.right, 'nearest', job.prop, job.mask);
    if job.label
        volume = int32(result.vol);
    else
        volume = single(result.vol);
    end
    save(job.output, 'volume', '-v7');
else
    if strcmp(job.mesh, 'fsaverage')
        [left, right] = CBIG_RF_projectMNI2fsaverage(job.input, job.method, job.left_map, job.right_map);
    else
        input = MRIread(job.input);
        [left, right] = CBIG_RF_projectVol2fsaverage_single(input, job.method, job.left_map, job.right_map, job.mesh);
    end
    save(job.output, 'left', 'right', '-v7');
end
fprintf('CBIG_SECONDS %.9f\n', toc);
