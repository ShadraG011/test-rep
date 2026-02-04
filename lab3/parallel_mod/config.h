// config.h
#pragma once
#include <cstddef>
#include <cstdint>

typedef unsigned long long IntegerWord;
#define INTWORD_MAX 0xffffffffffffffffu

#ifdef __cplusplus
#define EXTERN_C extern "C"
#else
#define EXTERN_C extern
#endif