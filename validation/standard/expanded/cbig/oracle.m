% MNI152 to fsaverage7 on the standard ds000114 cohort. Reference only.
job = jsondecode(fileread(getenv('FNIT_CB_JOB')));
maxNumCompThreads(job.threads);
addpath(fullfile(job.freesurfer, 'matlab'), '-begin');
addpath(job.cbig_bin, '-begin');
assert(strcmp(which('CBIG_RF_projectMNI2fsaverage'), job.projection));
assert(strcmp(which('MRIread'), job.mriread));
run_seconds = zeros(10,1);
native_seconds = zeros(10,1);
for k=1:10
    file = job.sources{k};
    out = job.outputs{k};
    start = tic;
    [left,right] = CBIG_RF_projectMNI2fsaverage(file,'linear',job.left_map,job.right_map);
    run_seconds(k) = toc(start);
    save(out,'left','right','-v7');
    native_seconds(k) = toc(start);
    assert(isequal(size(left),[1,163842]) && isequal(size(right),[1,163842]));
    assert(all(isfinite(left)) && all(isfinite(right)));
    fprintf('CBIG %02d %.9f %.9f\n', k,run_seconds(k),native_seconds(k));
end
meta = struct('matlab',version,'threads',maxNumCompThreads, ...
    'seconds',run_seconds,'seconds_with_mat',native_seconds);
handle = fopen(job.timing,'w');
assert(handle >= 0);
fprintf(handle,'%s',jsonencode(meta));
fclose(handle);
