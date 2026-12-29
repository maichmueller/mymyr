# mymyr_keep_origin_run_paths(<directory>): every shared library and module below <directory> keeps only the entries of
# its run path (RPATH or RUNPATH) that begin with $ORIGIN, and no run path without such an entry. The other entries
# name directories of the build host, or, when empty, the current directory, and the loader searches them before the
# system's. They come from toolchains that add their library directory to every link (conda-forge's GCC does), which
# CMake's handling of its own entries leaves in place. ELF files only.
cmake_policy(VERSION 3.25)  # empty list elements are elements (CMP0007), also under cmake -P
function(mymyr_keep_origin_run_paths directory)
    file(GLOB_RECURSE binaries "${directory}/*.so")
    foreach(binary IN LISTS binaries)
        # READ_ELF leaves a variable as it was when the file has no such entry
        set(rpath "")
        set(runpath "")
        file(READ_ELF "${binary}" RPATH rpath RUNPATH runpath)
        # a file has one of the two as a rule; quoted: an empty entry is an entry
        if(rpath STREQUAL "")
            set(entries "${runpath}")
        elseif(runpath STREQUAL "")
            set(entries "${rpath}")
        else()
            set(entries "${rpath};${runpath}")
        endif()
        set(kept "${entries}")
        list(FILTER kept INCLUDE REGEX "^\\$ORIGIN(/|$)")
        if(kept STREQUAL entries)
            continue()
        endif()
        if(kept STREQUAL "")
            file(RPATH_REMOVE FILE "${binary}")
        else()
            list(JOIN kept ":" kept)
            file(RPATH_SET FILE "${binary}" NEW_RPATH "${kept}")
        endif()
        message(STATUS "mymyr: run path of ${binary}: '${kept}'")
    endforeach()
endfunction()
