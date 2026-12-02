# Idempotent: resets the checkout, then applies every PATCH_DIR/*.patch in order.
if(NOT GIT OR NOT PATCH_DIR)
    message(FATAL_ERROR "apply_patch.cmake needs -DGIT= and -DPATCH_DIR=")
endif()

execute_process(COMMAND "${GIT}" checkout -- . RESULT_VARIABLE reset_result)
if(NOT reset_result EQUAL 0)
    message(FATAL_ERROR "Failed to reset the minja checkout before patching")
endif()

file(GLOB patch_files "${PATCH_DIR}/*.patch")
list(SORT patch_files)
foreach(patch_file IN LISTS patch_files)
    execute_process(
        COMMAND "${GIT}" apply --ignore-whitespace "${patch_file}"
        RESULT_VARIABLE apply_result)
    if(NOT apply_result EQUAL 0)
        message(FATAL_ERROR "Failed to apply ${patch_file}")
    endif()
    message(STATUS "Applied ${patch_file}")
endforeach()
