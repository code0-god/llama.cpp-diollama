#include "issuer.hpp"

extern "C" int __real_main(int, char **, char **);

extern "C" int __wrap_main(int argc, char ** argv, char ** envp) {
    return ggml_gemmini_issuer_main(__real_main, argc, argv, envp);
}
