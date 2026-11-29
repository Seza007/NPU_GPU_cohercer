add_executable(test_api_v3_hardening test_api_v3_hardening.cpp)
target_link_libraries(test_api_v3_hardening PRIVATE
    ggml-xdna-objs
    ${GGML_BASE_LIB}
    ${GGML_CORE_LIB}
    $<$<BOOL:${GGML_CPU_LIB}>:${GGML_CPU_LIB}>
    $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${XRT_COREUTIL_LIB}>
    $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${UUID_LIB}>
    Threads::Threads
)
target_compile_options(test_api_v3_hardening PRIVATE
    -O3
    -Wall
    -Wextra
    -Wmissing-field-initializers
    ${GGML_XDNA_ARCH_FLAG}
)
set_target_properties(test_api_v3_hardening PROPERTIES
    BUILD_RPATH "${LLAMA_BUILD_BIN_DIR};/usr/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_test(NAME test_api_v3_hardening COMMAND test_api_v3_hardening)

# MUL_MAT_ID with an unused expert slot passes id -1. Whether that is a valid
# request depends on the linked ggml-cpu:
#   * llama.cpp-inkling accepts it -- ggml/src/ggml-cpu/ggml-cpu.c has
#     `i02 == -1 || (i02 >= 0 && i02 < n_as)` and zeroes/skips the row, same as
#     repack.cpp:4858. XDNA_Host weights take the ggml-cpu.c path.
#   * stock llama.cpp has no -1 support on that path: ggml-cpu.c:1631 checks
#     `i02 >= 0 && i02 < n_as` (a plain assert(), compiled out in Release) and
#     repack.cpp:4461 uses GGML_ASSERT. A -1 id either aborts or silently
#     indexes matrix_rows out of bounds.
# test_hax_routing asserts CPU parity when the linked CPU accepts -1, and
# otherwise reports the stock behaviour as a named KNOWN-BUG (it fails only if
# the run stops misbehaving). Detect the behaviour from the llama.cpp tree that
# LLAMA_CPP_DIR points at, which is also the tree its libggml-cpu.so came from.
if(TARGET test_hax_routing)
    set(_xdna_cpu_accepts_neg_ids FALSE)
    foreach(_xdna_cpu_src
            "${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/ggml-cpu.c"
            "${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/repack.cpp")
        if(EXISTS "${_xdna_cpu_src}")
            file(STRINGS "${_xdna_cpu_src}" _xdna_neg_id_hits REGEX "i02 == -1")
            if(_xdna_neg_id_hits)
                set(_xdna_cpu_accepts_neg_ids TRUE)
            endif()
        endif()
    endforeach()
    if(_xdna_cpu_accepts_neg_ids)
        target_compile_definitions(test_hax_routing PRIVATE XDNA_TEST_CPU_ACCEPTS_NEG_IDS=1)
        message(STATUS "ggml-xdna: linked ggml-cpu accepts -1 MUL_MAT_ID ids (CPU parity enabled)")
    else()
        message(STATUS "ggml-xdna: linked ggml-cpu rejects -1 MUL_MAT_ID ids (KNOWN-BUG expected)")
    endif()
endif()
