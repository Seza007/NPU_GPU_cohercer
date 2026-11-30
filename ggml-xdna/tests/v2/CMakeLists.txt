if(NOT GGML_XDNA_V2_SANITIZE STREQUAL "off"
   AND NOT GGML_XDNA_V2_SANITIZE STREQUAL "address"
   AND NOT GGML_XDNA_V2_SANITIZE STREQUAL "thread")
    message(FATAL_ERROR "GGML_XDNA_V2_SANITIZE must be one of: off, address, thread (got '${GGML_XDNA_V2_SANITIZE}')")
endif()

file(GLOB GGML_XDNA_V2_TEST_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
foreach(_test_src IN LISTS GGML_XDNA_V2_TEST_FILES)
    get_filename_component(_test_name "${_test_src}" NAME_WE)
    add_executable(${_test_name} "${_test_src}")
    target_link_libraries(${_test_name} PRIVATE
        ggml-xdna-objs
        ${GGML_BASE_LIB}
        ${GGML_CORE_LIB}
        $<$<BOOL:${GGML_CPU_LIB}>:${GGML_CPU_LIB}>
        $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${XRT_COREUTIL_LIB}>
        $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${UUID_LIB}>
        Threads::Threads
    )
    target_compile_options(${_test_name} PRIVATE
        -O3
        -Wall
        -Wextra
        ${GGML_XDNA_ARCH_FLAG}
    )
    if(NOT GGML_XDNA_V2_SANITIZE STREQUAL "off")
        target_compile_options(${_test_name} PRIVATE
            -fsanitize=${GGML_XDNA_V2_SANITIZE}
            -fno-omit-frame-pointer
        )
        target_link_options(${_test_name} PRIVATE
            -fsanitize=${GGML_XDNA_V2_SANITIZE}
        )
    endif()
    set_target_properties(${_test_name} PROPERTIES
        BUILD_RPATH "${LLAMA_BUILD_BIN_DIR};/usr/lib"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    add_test(NAME ${_test_name} COMMAND ${_test_name})
    set_tests_properties(${_test_name} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
