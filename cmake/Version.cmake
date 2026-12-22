# Version header generation.
#
#   pde_configure_version_header(<template> <output>)
#
# Fills <template> (a configure_file template using @VAR@ placeholders) with
#   PROJECT_VERSION  from project(... VERSION x.y.z)
#   PDE_GIT_SHA      `git rev-parse --short HEAD`, or "unknown" outside git
# and writes it to <output>.
#
# This runs at CONFIGURE time, not build time: the SHA is a snapshot of HEAD
# from the last time CMake configured. After a new commit it stays stale until
# you re-run the configure step (e.g. `cmake --preset dev`). That is acceptable
# here; it avoids re-running git and recompiling on every build.

include_guard(GLOBAL)

function(pde_configure_version_header template output)
  set(PDE_GIT_SHA "unknown")

  find_package(Git QUIET)
  if(Git_FOUND)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      OUTPUT_VARIABLE sha
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE rc
    )
    if(rc EQUAL 0 AND NOT sha STREQUAL "")
      set(PDE_GIT_SHA "${sha}")
    endif()
  endif()

  configure_file("${template}" "${output}" @ONLY)
  message(STATUS "pde_core version ${PROJECT_VERSION} (git ${PDE_GIT_SHA})")
endfunction()
