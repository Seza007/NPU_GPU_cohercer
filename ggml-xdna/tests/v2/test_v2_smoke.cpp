#include "ggml-backend-impl.h"
#include <cstdio>

int main() {
    std::printf("ggml-xdna v2 smoke: GGML_BACKEND_API_VERSION=%d\n", GGML_BACKEND_API_VERSION);
    return 0;
}
