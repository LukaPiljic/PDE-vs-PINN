# Runs pde_solve once and checks its exit code and output files.
#
#   cmake -DPDE_SOLVE=<exe> -DOUT_DIR=<dir> -DEXIT_CODE=<n> -DFILES=<names> -DARGS=<args>
#         -DSTALE=<bool> -DTHREADS=<n> -P run_cli_test.cmake
#
# FILES and ARGS are separated by spaces. FILES must match the contents of OUT_DIR exactly.
# STALE puts an old solution.npy into OUT_DIR before the run.
# THREADS, if not empty, is the thread count that summary.json must contain.

cmake_minimum_required(VERSION 3.28)

file(REMOVE_RECURSE "${OUT_DIR}")
if(STALE)
  file(WRITE "${OUT_DIR}/solution.npy" "left over from an earlier run")
endif()

separate_arguments(args UNIX_COMMAND "${ARGS}")
execute_process(
  COMMAND "${PDE_SOLVE}" ${args} --out-dir "${OUT_DIR}"
  RESULT_VARIABLE exit_code
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr
)
message(STATUS "exit code ${exit_code}\nstdout: ${stdout}\nstderr: ${stderr}")

if(NOT exit_code STREQUAL EXIT_CODE)
  message(FATAL_ERROR "expected exit code ${EXIT_CODE}")
endif()
if(EXIT_CODE EQUAL 1 AND stderr STREQUAL "")
  message(FATAL_ERROR "expected an error message on stderr")
endif()

file(GLOB files RELATIVE "${OUT_DIR}" "${OUT_DIR}/*")
separate_arguments(expected_files UNIX_COMMAND "${FILES}")
if(NOT "${files}" STREQUAL "${expected_files}")
  message(FATAL_ERROR "expected the files [${expected_files}] but found [${files}]")
endif()

# string(JSON) also fails if summary.json is not valid JSON.
if("summary.json" IN_LIST files)
  file(READ "${OUT_DIR}/summary.json" json)
  string(JSON converged GET "${json}" converged) # ON or OFF
  if((EXIT_CODE EQUAL 0 AND NOT converged) OR (EXIT_CODE EQUAL 2 AND converged))
    message(FATAL_ERROR "\"converged\" is ${converged}, which contradicts the exit code")
  endif()
  string(JSON threads GET "${json}" threads)
  if(NOT THREADS STREQUAL "" AND NOT threads EQUAL THREADS)
    message(FATAL_ERROR "expected \"threads\" to be ${THREADS} but it is ${threads}")
  endif()
endif()
