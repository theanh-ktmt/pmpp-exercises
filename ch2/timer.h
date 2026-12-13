// Simple timing helper (own implementation; replace with the course's timer.h if you have it).
// Usage:
//   Timer timer;
//   startTime(&timer);
//   ... work ...
//   stopTime(&timer);
//   printElapsedTime(timer, "CPU time", CYAN);
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cuda_runtime.h>

#define CYAN  "\033[1;36m"
#define GREEN "\033[1;32m"
#define RED   "\033[1;31m"
#define RESET "\033[0m"

typedef struct {
    std::chrono::high_resolution_clock::time_point startTime;
    std::chrono::high_resolution_clock::time_point endTime;
} Timer;

static inline void startTime(Timer* timer) {
    timer->startTime = std::chrono::high_resolution_clock::now();
}

static inline void stopTime(Timer* timer) {
    timer->endTime = std::chrono::high_resolution_clock::now();
}

static inline float elapsedTime(Timer timer) {  // milliseconds
    return std::chrono::duration<float, std::milli>(timer.endTime - timer.startTime).count();
}

static inline void printElapsedTime(Timer timer, const char* msg, const char* color = "") {
    printf("%s%s: %f ms%s\n", color, msg, elapsedTime(timer), RESET);
}
