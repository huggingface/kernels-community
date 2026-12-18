/*
 * Copyright (c) 2025 by FlashInfer team.
 * Licensed under the Apache License, Version 2.0.
 * Zero-dependency shim replacing spdlog for kernels-community builds.
 */
#ifndef FLASHINFER_LOGGING_H_
#define FLASHINFER_LOGGING_H_

#include <cstdio>

#define FLASHINFER_LOG_TRACE(...) ((void)0)
#define FLASHINFER_LOG_DEBUG(...) ((void)0)
#define FLASHINFER_LOG_INFO(...) ((void)0)
#define FLASHINFER_LOG_WARN(...) ((void)0)
#define FLASHINFER_LOG_ERROR(...) std::fprintf(stderr, "[flashinfer-mnnvl] error\n")
#define FLASHINFER_LOG_CRITICAL(...) std::fprintf(stderr, "[flashinfer-mnnvl] critical\n")

#endif  // FLASHINFER_LOGGING_H_
