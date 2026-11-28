function export_mesh_indices(output_directory)
% Reference-only MATLAB script. Set FREESURFER_HOME and configure CBIG first.
% Both hemispheres are evaluated independently using public spherical meshes.
if ~isfolder(output_directory), mkdir(output_directory); end
for hemisphere = {'lh', 'rh'}
    side = hemisphere{1};
    target = CBIG_ReadNCAvgMesh(side, 'fsaverage', 'sphere', 'cortex');
    for name = {'fsaverage5', 'fsaverage6'}
        source = CBIG_ReadNCAvgMesh(side, name{1}, 'sphere', 'cortex');
        ids = MARS_findNV_kdTree(target.vertices, source.vertices);
        save(fullfile(output_directory, [name{1} '_' side '.mat']), 'ids', '-v7');
    end
end
end
