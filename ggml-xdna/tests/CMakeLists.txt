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

