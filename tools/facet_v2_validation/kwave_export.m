function kwave_export(job_file)
% Export a fixed finite-area mass-source problem for native k-Wave CUDA.
script_started = tic;
job = jsondecode(fileread(job_file));
saved_path = path;
path_guard = onCleanup(@() path(saved_path)); %#ok<NASGU>
addpath(job.kwave_root, '-begin');
assert(strcmp(which('kWaveGrid'), fullfile(job.kwave_root, 'kWaveGrid.m')), ...
    'Unexpected k-Wave installation.');
input = load(job.input_mat);
shape = job.grid.shape;
dx = job.grid.spacing;
grid = kWaveGrid(shape(1), dx, shape(2), dx, shape(3), dx);
grid.setTime(job.grid.nt, job.grid.dt);
medium.sound_speed = job.c0;
medium.density = input.density;
source.p_mask = input.source_mask;
source.p = input.source_p;
source.p_mode = 'additive';
sensor.mask = input.sensor_mask;
sensor.record = {'p'};
started = tic;
kspaceFirstOrder3D(grid, medium, source, sensor, ...
    'SaveToDisk', job.input_h5, 'PMLInside', false, ...
    'PMLSize', job.grid.pml_points, 'PMLAlpha', job.grid.pml_alpha, 'PlotSim', false, ...
    'Smooth', false, 'DataCast', 'single');
receipt.export_seconds = toc(started);
receipt.matlab_version = version;
receipt.kwave_grid = which('kWaveGrid');
receipt.kwave_solver = which('kspaceFirstOrder3D');
receipt.input_h5 = job.input_h5;
receipt.shape = shape;
receipt.nt = job.grid.nt;
receipt.run_sha256 = job.run_sha256;
receipt.input_mat_sha256 = job.input_mat_sha256;
receipt.input_h5_sha256 = file_sha256(job.input_h5);
receipt.script_seconds = toc(script_started);
fid = fopen(job.export_receipt, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Cannot open export receipt.');
file_guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(receipt));
end

function value = file_sha256(filename)
fid = fopen(filename, 'rb');
assert(fid >= 0, 'Cannot open exported HDF5 for hashing.');
file_guard = onCleanup(@() fclose(fid)); %#ok<NASGU>
hasher = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    bytes = fread(fid, 1024*1024, '*uint8');
    hasher.update(typecast(bytes, 'int8'));
end
value = lower(reshape(dec2hex(typecast(hasher.digest(), 'uint8'), 2).', 1, []));
end
