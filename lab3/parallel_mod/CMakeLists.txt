cmake_minimum_required(VERSION 3.15)
project(parallel_mod VERSION 1.0 LANGUAGES CXX)

# Требуемый стандарт C++
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Для MinGW: явно указываем консольное приложение
if(MINGW)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -mconsole")
endif()

# Поиск OpenMP
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found")
else()
    message(FATAL_ERROR "OpenMP not found. Install with: pacman -S mingw-w64-x86_64-openmp")
endif()

# Исходные файлы
set(SOURCES
    vector_mod.cpp
    mod_ops.cpp
    num_threads.cpp
)

# Заголовочные файлы
set(HEADERS
    vector_mod.h
    mod_ops.h
    num_threads.h
    config.h
)

# СОЗДАЁМ ЦЕЛЬ
add_executable(vector_mod ${SOURCES} ${HEADERS})

# Включаем текущую директорию как include path
target_include_directories(vector_mod PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Связываем с библиотеками
target_link_libraries(vector_mod PRIVATE OpenMP::OpenMP_CXX)

# Для MinGW: явно линкуем pthread
if(MINGW)
    target_link_libraries(vector_mod PRIVATE pthread)
endif()

# Флаги компиляции
target_compile_options(vector_mod PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra>
)