cmake_minimum_required(VERSION 3.21)
project(ggml-xdna LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LLAMA_CPP_DIR "$ENV{HOME}/llama.cpp" CACHE PATH "Path to llama.cpp source tree")
set(LLAMA_BUILD_BIN_DIR "${LLAMA_CPP_DIR}/build/bin" CACHE PATH "Path to llama.cpp build/bin libraries")
option(GGML_XDNA_ENABLE_XRT "Enable XRT / amdxdna NPU support" ON)
option(GGML_XDNA_ALLOW_ABI_DRIFT "Allow building against a llama.cpp commit other than ece963f41b0b" OFF)

include(CheckCXXSourceCompiles)
include(CheckCXXCompilerFlag)

find_package(Threads REQUIRED)
find_package(Git QUIET)

# Verify llama.cpp commit lock (R-4: expected ece963f41b0b)
set(GGML_XDNA_EXPECTED_LLAMA_COMMIT "ece963f41b0b")
if(GIT_EXECUTABLE AND EXISTS "${LLAMA_CPP_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_DIR}" rev-parse HEAD
        RESULT_VARIABLE _ggml_xdna_git_rc
        OUTPUT_VARIABLE _ggml_xdna_git_head
        ERROR_VARIABLE _ggml_xdna_git_err
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_ggml_xdna_git_rc EQUAL 0 AND _ggml_xdna_git_head)
        string(LENGTH "${_ggml_xdna_git_head}" _ggml_xdna_git_len)
        set(_ggml_xdna_git_short "${_ggml_xdna_git_head}")
        if(_ggml_xdna_git_len GREATER_EQUAL 12)
            string(SUBSTRING "${_ggml_xdna_git_head}" 0 12 _ggml_xdna_git_short)
        endif()
        if(NOT _ggml_xdna_git_short STREQUAL "${GGML_XDNA_EXPECTED_LLAMA_COMMIT}")
            if(GGML_XDNA_ALLOW_ABI_DRIFT)
                message(WARNING
                    "ggml-xdna: llama.cpp commit '${_ggml_xdna_git_head}' does not match locked '${GGML_XDNA_EXPECTED_LLAMA_COMMIT}' "
                    "(proceeding because GGML_XDNA_ALLOW_ABI_DRIFT=ON)")
            else()
                message(FATAL_ERROR
                    "ggml-xdna: llama.cpp commit '${_ggml_xdna_git_head}' does not match locked '${GGML_XDNA_EXPECTED_LLAMA_COMMIT}' (R-4). "
                    "Pass -DGGML_XDNA_ALLOW_ABI_DRIFT=ON to override.")
            endif()
        else()
            message(STATUS "ggml-xdna: verified llama.cpp commit lock (${_ggml_xdna_git_short})")
        endif()
    else()
        message(WARNING
            "ggml-xdna: failed to query git HEAD in ${LLAMA_CPP_DIR} (${_ggml_xdna_git_err}); "
            "skipping commit lock check against ${GGML_XDNA_EXPECTED_LLAMA_COMMIT}")
    endif()
else()
    message(WARNING
        "ggml-xdna: git executable or ${LLAMA_CPP_DIR}/.git not found; "
        "skipping commit lock check against ${GGML_XDNA_EXPECTED_LLAMA_COMMIT}")
endif()

# Verify GGML_BACKEND_API_VERSION == 2 against the unmodified llama.cpp headers (R-4)
set(_saved_req_includes "${CMAKE_REQUIRED_INCLUDES}")
set(CMAKE_REQUIRED_INCLUDES
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/ggml/src"
)
check_cxx_source_compiles("
#include \"ggml-backend-impl.h\"
static_assert(GGML_BACKEND_API_VERSION == 2, \"Expected GGML_BACKEND_API_VERSION == 2\");
int main() { return 0; }
" GGML_XDNA_BACKEND_API_V2)
set(CMAKE_REQUIRED_INCLUDES "${_saved_req_includes}")

if(NOT GGML_XDNA_BACKEND_API_V2)
    message(FATAL_ERROR "GGML_BACKEND_API_VERSION != 2 in ${LLAMA_CPP_DIR}/ggml/src/ggml-backend-impl.h (R-4)")
endif()

# CPU tuning: prefer -march=znver5 (Krackan 1 / Zen 5), fall back to -march=native
check_cxx_compiler_flag("-march=znver5" GGML_XDNA_HAS_ZNVER5)
if(GGML_XDNA_HAS_ZNVER5)
    set(GGML_XDNA_ARCH_FLAG "-march=znver5")
else()
    check_cxx_compiler_flag("-march=native" GGML_XDNA_HAS_NATIVE)
    if(GGML_XDNA_HAS_NATIVE)
        set(GGML_XDNA_ARCH_FLAG "-march=native")
    else()
        set(GGML_XDNA_ARCH_FLAG "")
    endif()
endif()

# Locate prebuilt ggml libraries from unmodified llama.cpp build
find_library(GGML_BASE_LIB NAMES ggml-base PATHS "${LLAMA_BUILD_BIN_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_CORE_LIB NAMES ggml      PATHS "${LLAMA_BUILD_BIN_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_CPU_LIB  NAMES ggml-cpu  PATHS "${LLAMA_BUILD_BIN_DIR}" NO_DEFAULT_PATH)

set(GGML_XDNA_HAS_XRT_DEF 0)
if(GGML_XDNA_ENABLE_XRT)
    find_library(XRT_COREUTIL_LIB NAMES xrt_coreutil PATHS /usr/lib /usr/lib64 /opt/xilinx/xrt/lib)
    find_library(UUID_LIB NAMES uuid PATHS /usr/lib /usr/lib64)
    if(XRT_COREUTIL_LIB AND UUID_LIB AND EXISTS "/usr/include/xrt/experimental/xrt_ext.h")
        set(GGML_XDNA_HAS_XRT_DEF 1)
        message(STATUS "ggml-xdna: XRT enabled (${XRT_COREUTIL_LIB}, ${UUID_LIB})")
    else()
        set(XRT_COREUTIL_LIB "")
        set(UUID_LIB "")
        message(WARNING "ggml-xdna: XRT requested but xrt_coreutil / uuid / xrt_ext.h not found; building without XRT")
    endif()
endif()

set(GGML_XDNA_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/ggml/src"
    "/usr/include"
    "/usr/include/xrt"
)

set(GGML_XDNA_SOURCES
    src/ggml-xdna.cpp
    src/xdna-buffer.cpp
    src/xdna-stage.cpp
    src/xdna-seq.cpp
    src/xdna-exec.cpp
)

# Shared PIC object library so both libggml-xdna.so (MODULE) and C++ test binaries
# can link against the internal/public symbols cleanly without dlopen restrictions.
add_library(ggml-xdna-objs OBJECT ${GGML_XDNA_SOURCES})
set_target_properties(ggml-xdna-objs PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(ggml-xdna-objs PUBLIC ${GGML_XDNA_INCLUDE_DIRS})
target_compile_definitions(ggml-xdna-objs PUBLIC
    GGML_BACKEND_DL
    GGML_BACKEND_BUILD
    GGML_BACKEND_SHARED
)
if(GGML_XDNA_HAS_XRT_DEF)
    target_compile_definitions(ggml-xdna-objs PUBLIC GGML_XDNA_HAS_XRT=1)
endif()
target_compile_options(ggml-xdna-objs PRIVATE
    -O3
    -Wall
    -Wextra
    ${GGML_XDNA_ARCH_FLAG}
)

# Target 1: Dynamic GGML backend plugin -> libggml-xdna.so (R-4: never link libggml-cpu.so)
add_library(ggml-xdna MODULE $<TARGET_OBJECTS:ggml-xdna-objs>)
set_target_properties(ggml-xdna PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "ggml-xdna"
    BUILD_RPATH "${LLAMA_BUILD_BIN_DIR};/usr/lib"
)
target_link_libraries(ggml-xdna PRIVATE
    ${GGML_BASE_LIB}
    ${GGML_CORE_LIB}
    $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${XRT_COREUTIL_LIB}>
    $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${UUID_LIB}>
    Threads::Threads
)

# Target 2: Standalone hardware truth probe tool (M0 / Gate K0)
add_executable(xdna-probe tools/xdna-probe.cpp)
target_include_directories(xdna-probe PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "/usr/include"
    "/usr/include/xrt"
)
if(GGML_XDNA_HAS_XRT_DEF)
    target_compile_definitions(xdna-probe PRIVATE GGML_XDNA_HAS_XRT=1)
endif()
target_compile_options(xdna-probe PRIVATE
    -O3
    -Wall
    -Wextra
    ${GGML_XDNA_ARCH_FLAG}
)
target_link_libraries(xdna-probe PRIVATE
    $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${XRT_COREUTIL_LIB}>
    $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${UUID_LIB}>
    Threads::Threads
)
set_target_properties(xdna-probe PROPERTIES
    BUILD_RPATH "/usr/lib"
)

# Target 3: Conditional auto-tuner tool (M5)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/xdna-autotune.cpp")
    add_executable(xdna-autotune tools/xdna-autotune.cpp)
    target_link_libraries(xdna-autotune PRIVATE
        ggml-xdna-objs
        ${GGML_BASE_LIB}
        ${GGML_CORE_LIB}
        $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${XRT_COREUTIL_LIB}>
        $<$<BOOL:${GGML_XDNA_HAS_XRT_DEF}>:${UUID_LIB}>
        Threads::Threads
    )
    target_compile_options(xdna-autotune PRIVATE
        -O3
        -Wall
        -Wextra
        ${GGML_XDNA_ARCH_FLAG}
    )
    set_target_properties(xdna-autotune PROPERTIES
        BUILD_RPATH "${LLAMA_BUILD_BIN_DIR};/usr/lib"
    )
endif()

# Tests (registered conditionally as files are added)
enable_testing()

set(GGML_XDNA_TEST_FILES
    tests/ref_gemm_fp64.cpp
    tests/test_weights_usage.cpp
    tests/test_seq_validator.cpp
    tests/test_aie_dequant_host.cpp
    tests/test_hax_routing.cpp
)

foreach(_test_src IN LISTS GGML_XDNA_TEST_FILES)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_test_src}")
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
        set_target_properties(${_test_name} PROPERTIES
            BUILD_RPATH "${LLAMA_BUILD_BIN_DIR};/usr/lib"
        )
        add_test(NAME ${_test_name} COMMAND ${_test_name})
    endif()
endforeach()
