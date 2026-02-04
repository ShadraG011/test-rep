cmake_minimum_required(VERSION 3.22)
project(DFT_OpenMP_Benchmark LANGUAGES CXX)

# Требуемый стандарт C++17 (обязателен для <filesystem>)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Режим сборки по умолчанию — Release (критично для производительности DFT)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Базовые оптимизации
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

# Поиск OpenMP (обязательная зависимость)
find_package(OpenMP REQUIRED COMPONENTS CXX)

# Поиск библиотеки потоков
find_package(Threads REQUIRED)

# Создание исполняемого файла
add_executable(dft_benchmark lab4.cpp)  # Замените на имя вашего .cpp файла

# Линковка с OpenMP и потоками
target_link_libraries(dft_benchmark PRIVATE OpenMP::OpenMP_CXX Threads::Threads)

# Специальная обработка <filesystem> для разных компиляторов
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    # GCC < 9 требует явной линковки с libstdc++fs
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "9.0")
        target_link_libraries(dft_benchmark PRIVATE stdc++fs)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Clang на Linux может требовать линковки с libc++fs или stdc++fs
    if(UNIX AND NOT APPLE)
        target_link_libraries(dft_benchmark PRIVATE stdc++fs)
    endif()
elseif(MSVC)
    # MSVC 2017+ поддерживает <filesystem> без дополнительной линковки
    # Для совместимости добавляем определение макроса
    target_compile_definitions(dft_benchmark PRIVATE _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING)
endif()

# Платформенно-специфичные оптимизации
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(dft_benchmark PRIVATE
        $<$<CONFIG:Release>:-march=native -ffast-math -funroll-loops -fopenmp>
    )
    
    # Для MinGW: статическая линковка для избежания проблем с DLL
    if(MINGW)
        target_link_options(dft_benchmark PRIVATE -static-libgcc -static-libstdc++)
    endif()
elseif(MSVC)
    # Оптимизации для MSVC
    target_compile_options(dft_benchmark PRIVATE
        $<$<CONFIG:Release>:/O2 /fp:fast /arch:AVX2 /openmp>
    )
    # Отключаем предупреждения безопасности для производительности
    target_compile_definitions(dft_benchmark PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# Проверка поддержки OpenMP
if(NOT TARGET OpenMP::OpenMP_CXX)
    message(FATAL_ERROR "OpenMP не найден. Установите компилятор с поддержкой OpenMP:\n"
                        "  Linux: sudo apt install libgomp1\n"
                        "  Windows/MinGW: используйте MinGW-w64 UCRT\n"
                        "  Windows/MSVC: Visual Studio 2019+")
endif()

# Информационные сообщения для пользователя
message(STATUS "========================================")
message(STATUS "Сборка проекта DFT_OpenMP_Benchmark")
message(STATUS "========================================")
message(STATUS "Сборка:          ${CMAKE_BUILD_TYPE}")
message(STATUS "Компилятор:      ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "OpenMP:          ${OpenMP_CXX_FOUND} (версия ${OpenMP_CXX_SPEC_DATE})")
message(STATUS "Потоки:          ${CMAKE_THREAD_LIBS_INIT}")
message(STATUS "Флаги (Release): ${CMAKE_CXX_FLAGS_RELEASE}")
message(STATUS "========================================")

# Цель для удобного запуска
add_custom_target(run
    COMMAND $<TARGET_FILE:dft_benchmark>
    DEPENDS dft_benchmark
    COMMENT "Запуск программы DFT benchmark"
)

# Опционально: установка целевого каталога для выходных файлов
set_target_properties(dft_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)