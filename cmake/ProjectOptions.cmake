# Project-wide build options, carried by the INTERFACE target `pde_options`.
#
# Link it PRIVATE to each of our own targets:
#     target_link_libraries(<target> PRIVATE pde_options)
# so our warning/sanitizer flags apply when *we* compile, but are not forced
# onto whoever consumes our libraries.

include_guard(GLOBAL)

option(PDE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (-Werror)" OFF)
option(PDE_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(PDE_ENABLE_OPENMP "Build pde_core with OpenMP" ON)

add_library(pde_options INTERFACE)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(pde_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wsign-conversion
    $<$<BOOL:${PDE_WARNINGS_AS_ERRORS}>:-Werror>
    # Without OpenMP, -Wall would warn about every `#pragma omp`.
    $<$<NOT:$<BOOL:${PDE_ENABLE_OPENMP}>>:-Wno-unknown-pragmas>
  )

  if(PDE_SANITIZE)
    # Sanitizers need the flag at compile time (instrumentation) AND at link
    # time (runtime library), so it goes into both.
    # Without -fno-sanitize-recover, undefined behaviour is only printed and the test still passes.
    target_compile_options(pde_options INTERFACE
      -fsanitize=address,undefined
      -fno-sanitize-recover=all
      -fno-omit-frame-pointer
    )
    target_link_options(pde_options INTERFACE
      -fsanitize=address,undefined
    )
  endif()
else()
  message(WARNING
    "ProjectOptions: compiler '${CMAKE_CXX_COMPILER_ID}' is not GCC/Clang; "
    "warning and sanitizer flags are not applied.")
endif()
