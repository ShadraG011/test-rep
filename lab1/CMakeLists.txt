cmake_minimum_required(VERSION 3.22)
project(OpenMP_Benchmark LANGUAGES CXX)

# Требуемый стандарт C++
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Оптимизации для релизной сборки (важно для бенчмарка!)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

# Поиск и подключение OpenMP (кроссплатформенный подход)
find_package(OpenMP REQUIRED COMPONENTS CXX)

# Создание исполняемого файла
add_executable(omp_benchmark lab1.cpp)  # Замените на имя вашего .cpp файла

# Применение настроек OpenMP к цели
target_link_libraries(omp_benchmark PRIVATE OpenMP::OpenMP_CXX)

# Дополнительные оптимизации для GCC/Clang
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(omp_benchmark PRIVATE
        $<$<CONFIG:Release>:-march=native -ffast-math -funroll-loops>
    )
endif()

# Для MSVC (Windows) - включение оптимизаций
if(MSVC)
    target_compile_options(omp_benchmark PRIVATE
        $<$<CONFIG:Release>:/O2 /fp:fast>
    )
endif()

# Проверка поддержки OpenMP на этапе конфигурации
if(NOT TARGET OpenMP::OpenMP_CXX)
    message(FATAL_ERROR "OpenMP не найден. Убедитесь, что установлен компилятор с поддержкой OpenMP (GCC/MinGW-w64/Clang/MSVC 2019+)")
endif()

message(STATUS "Сборка: ${CMAKE_BUILD_TYPE}")
message(STATUS "OpenMP найден: ${OpenMP_CXX_FOUND}")
message(STATUS "Флаги компиляции: ${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}}")