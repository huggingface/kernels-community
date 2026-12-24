/*
 * Copyright (c) 2025 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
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
