function AddSubdirectoriesToPath()
    %ADDSUBDIRECTORIESTOPATH Add all subdirectories to MATLAB's path

    % Get the absolute path of the current file
    [rootDirectory, ~, ~] = fileparts(mfilename("fullpath"));
    % Get a list of all subdirectories including itself
    subdirectories = genpath(rootDirectory);
    % Add folder to matlab's path
    addpath(subdirectories);
    fprintf("Setup complete! Added subdirectories of '%s' to path.\n", ...
        rootDirectory);
end

AddSubdirectoriesToPath();