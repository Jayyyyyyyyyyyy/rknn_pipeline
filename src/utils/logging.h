#pragma once
// 日志:全部走 stderr,stdout 留给视频流。
#include <cstdio>

#ifndef LOGI
#define LOGI(...) std::fprintf(stderr, __VA_ARGS__)
#define LOGE(...) std::fprintf(stderr, __VA_ARGS__)
#endif
