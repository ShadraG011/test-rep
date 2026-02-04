/**
 * @brief Сравнение производительности различных методов вычисления среднего значения с использованием OpenMP.
 * 
 * Эта программа сравнивает производительность трех различных подходов к вычислению
 * среднего арифметического для большого массива double-значений:
 * 1. Последовательный подход (без параллелизма)
 * 2. Использование OpenMP с директивой reduction
 * 3. Ручное распределение нагрузки по потокам OpenMP
 * 
 * Программа измеряет время выполнения каждого метода и выводит результаты
 * в форматированной таблице с метриками производительности.
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <omp.h>
#include <stdexcept>
#include <cmath>
#include <algorithm>

/** @brief Размер массива по умолчанию для бенчмарка (134 217 728 элементов) */
constexpr size_t DEFAULT_ARRAY_SIZE = 1u << 27;

/**
 * @namespace benchmark
 * @brief Содержит утилиты для бенчмаркинга и алгоритмы для сравнения производительности.
 */
namespace benchmark {

/**
 * @brief Вычисляет среднее арифметическое последовательно (без параллелизма).
 * 
 * Эта функция вычисляет среднее значение массива double-значений с использованием
 * простого последовательного цикла без какой-либо параллелизации.
 * 
 * @param numbers Указатель на массив значений double
 * @param n Количество элементов в массиве
 * @return double Среднее арифметическое элементов массива
 * 
 * @pre numbers не должен быть nullptr
 * @pre n должно быть больше 0
 * @throws std::invalid_argument если numbers равен nullptr или n равно 0
 * 
 * @complexity O(n) по времени, O(1) по дополнительной памяти
 */
double calculate_sequential_average(const double* numbers, size_t n) {
    if (numbers == nullptr) {
        throw std::invalid_argument("Входной массив не может быть nullptr");
    }
    if (n == 0) {
        throw std::invalid_argument("Размер массива должен быть больше нуля");
    }

    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += numbers[i];
    }
    return sum / static_cast<double>(n);
}

/**
 * @brief Вычисляет среднее арифметическое с использованием OpenMP reduction.
 * 
 * Эта функция использует встроенную директиву reduction в OpenMP для параллельного
 * суммирования элементов массива, после чего вычисляет среднее значение.
 * 
 * @param numbers Указатель на массив значений double
 * @param n Количество элементов в массиве
 * @return double Среднее арифметическое элементов массива
 * 
 * @pre numbers не должен быть nullptr
 * @pre n должно быть больше 0
 * @throws std::invalid_argument если numbers равен nullptr или n равно 0
 * 
 * @note Этот метод обычно является наиболее эффективным и читаемым подходом с OpenMP.
 * @complexity O(n) по времени (с параллелизацией), O(1) по дополнительной памяти
 */
double calculate_omp_reduction_average(const double* numbers, size_t n) {
    if (numbers == nullptr) {
        throw std::invalid_argument("Входной массив не может быть nullptr");
    }
    if (n == 0) {
        throw std::invalid_argument("Размер массива должен быть больше нуля");
    }

    double sum = 0.0;
    
    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < n; ++i) {
        sum += numbers[i];
    }
    
    return sum / static_cast<double>(n);
}

/**
 * @brief Вычисляет среднее арифметическое с ручным распределением нагрузки по потокам.
 * 
 * Эта функция реализует ручной подход параллелизации, где каждый поток обрабатывает
 * непрерывный блок массива. Нагрузка распределяется максимально равномерно между потоками,
 * при этом некоторые потоки могут обрабатывать на один элемент больше, если размер массива
 * не делится нацело на количество потоков.
 * 
 * @param numbers Указатель на массив значений double
 * @param n Количество элементов в массиве
 * @return double Среднее арифметическое элементов массива
 * 
 * @pre numbers не должен быть nullptr
 * @pre n должно быть больше 0
 * @throws std::invalid_argument если numbers равен nullptr или n равно 0
 * 
 * @warning Эта реализация сложнее и обычно менее эффективна, чем подход с reduction.
 *          Предоставляется в образовательных целях.
 * @complexity O(n) по времени (с параллелизацией), O(1) по дополнительной памяти
 */
double calculate_manual_omp_average(const double* numbers, size_t n) {
    if (numbers == nullptr) {
        throw std::invalid_argument("Входной массив не может быть nullptr");
    }
    if (n == 0) {
        throw std::invalid_argument("Размер массива должен быть больше нуля");
    }

    double total_sum = 0.0;

    #pragma omp parallel
    {
        // Получаем информацию о потоках
        const size_t thread_id = static_cast<size_t>(omp_get_thread_num());
        const size_t num_threads = static_cast<size_t>(omp_get_num_threads());
        
        // Вычисляем базовый размер чанка и остаток
        const size_t base_chunk_size = n / num_threads;
        size_t remainder = n % num_threads;
        
        // Определяем начальный индекс и фактический размер чанка для этого потока
        size_t start_index;
        size_t chunk_size;
        
        if (thread_id < remainder) {
            // Первые 'remainder' потоков получают на один элемент больше
            chunk_size = base_chunk_size + 1;
            start_index = thread_id * chunk_size;
        } else {
            // Остальные потоки получают базовый размер чанка
            chunk_size = base_chunk_size;
            start_index = remainder * (base_chunk_size + 1) + (thread_id - remainder) * chunk_size;
        }
        
        // Локальная сумма для этого потока для минимизации накладных расходов critical section
        double thread_sum = 0.0;
        
        // Обрабатываем выделенный чанк
        for (size_t i = start_index; i < start_index + chunk_size; ++i) {
            thread_sum += numbers[i];
        }
        
        // Критическая секция для обновления глобальной суммы - необходимо для предотвращения гонок
        #pragma omp critical
        {
            total_sum += thread_sum;
        }
    }
    
    return total_sum / static_cast<double>(n);
}

/**
 * @brief Измеряет время выполнения функции с высокой точностью.
 * 
 * Эта вспомогательная функция измеряет время выполнения переданного callable-объекта
 * с использованием std::chrono для высокоточного замера времени.
 * 
 * @tparam Func Тип callable-объекта
 * @param func Callable-объект для измерения
 * @param iterations Количество итераций для запуска (по умолчанию: 1)
 * @return double Среднее время выполнения в секундах
 * 
 * @note Эта функция автоматически выполняет прогревочный запуск для заполнения кэша
 *       и применения JIT-оптимизаций
 */
template<typename Func>
double measure_execution_time(Func func, size_t iterations = 1) {
    if (iterations == 0) {
        throw std::invalid_argument("Количество итераций должно быть больше нуля");
    }

    // Прогревочный запуск для заполнения кэша и применения оптимизаций
    func();
    
    // Начало замера времени
    const auto start_time = std::chrono::high_resolution_clock::now();
    
    // Запускаем функцию несколько раз, если указано
    for (size_t i = 0; i < iterations; ++i) {
        func();
    }
    
    // Окончание замера времени
    const auto end_time = std::chrono::high_resolution_clock::now();
    
    // Вычисляем длительность в секундах
    const auto duration = std::chrono::duration_cast<std::chrono::duration<double>>(
        end_time - start_time
    );
    
    return duration.count() / static_cast<double>(iterations);
}

} // namespace benchmark

/**
 * @brief Основная точка входа для бенчмарка.
 * 
 * Эта функция:
 * 1. Инициализирует большой массив последовательными значениями
 * 2. Проводит бенчмаркинг трех различных алгоритмов вычисления среднего
 * 3. Выводит результаты производительности в форматированной таблице
 * 4. Проверяет результаты на корректность
 * 5. Освобождает ресурсы
 * 
 * @return int Код выхода (0 при успехе, ненулевой при ошибках)
 * 
 * @note Размер массива можно изменить, изменив DEFAULT_ARRAY_SIZE
 * @warning Требует достаточного объема памяти (примерно 1 ГБ для размера по умолчанию)
 */
int main() {
    try {
        std::cout << "=== Бенчмаркинг параллельного вычисления среднего значения ===" << std::endl;
        std::cout << "Размер массива: " << DEFAULT_ARRAY_SIZE << " элементов" << std::endl;
        std::cout << "Требуемая память: " << (DEFAULT_ARRAY_SIZE * sizeof(double) / (1024.0 * 1024.0)) 
                  << " МБ" << std::endl;
        std::cout << "Доступные потоки OpenMP: " << omp_get_max_threads() << std::endl;
        std::cout << std::string(50, '-') << std::endl;

        // Инициализация массива данных последовательными значениями
        std::vector<double> data(DEFAULT_ARRAY_SIZE);
        for (size_t i = 0; i < DEFAULT_ARRAY_SIZE; ++i) {
            data[i] = static_cast<double>(i);
        }

        // Бенчмаркинг последовательного подхода
        const double sequential_time = benchmark::measure_execution_time([&]() {
            benchmark::calculate_sequential_average(data.data(), DEFAULT_ARRAY_SIZE);
        });

        // Бенчмаркинг подхода с OpenMP reduction
        const double reduction_time = benchmark::measure_execution_time([&]() {
            benchmark::calculate_omp_reduction_average(data.data(), DEFAULT_ARRAY_SIZE);
        });

        // Бенчмаркинг ручного подхода с OpenMP
        const double manual_time = benchmark::measure_execution_time([&]() {
            benchmark::calculate_manual_omp_average(data.data(), DEFAULT_ARRAY_SIZE);
        });

        // Вычисление фактических средних значений для валидации
        const double sequential_avg = benchmark::calculate_sequential_average(data.data(), DEFAULT_ARRAY_SIZE);
        const double reduction_avg = benchmark::calculate_omp_reduction_average(data.data(), DEFAULT_ARRAY_SIZE);
        const double manual_avg = benchmark::calculate_manual_omp_average(data.data(), DEFAULT_ARRAY_SIZE);

        // Вывод результатов в форматированной таблице
        std::cout << "\nРезультаты бенчмарка:" << std::endl;
        std::cout << std::setw(25) << "Метод" 
                  << std::setw(15) << "Время (с)" 
                  << std::setw(15) << "Ускорение" 
                  << std::setw(15) << "Среднее" << std::endl;
        std::cout << std::string(70, '-') << std::endl;

        std::cout << std::setw(25) << "Последовательный" 
                  << std::setw(15) << std::fixed << std::setprecision(6) << sequential_time
                  << std::setw(15) << "1.00x"
                  << std::setw(15) << std::setprecision(2) << sequential_avg << std::endl;

        std::cout << std::setw(25) << "OpenMP Reduction" 
                  << std::setw(15) << std::fixed << std::setprecision(6) << reduction_time
                  << std::setw(15) << std::fixed << std::setprecision(2) << (sequential_time / reduction_time) << "x"
                  << std::setw(15) << std::setprecision(2) << reduction_avg << std::endl;

        std::cout << std::setw(25) << "Ручной OpenMP" 
                  << std::setw(15) << std::fixed << std::setprecision(6) << manual_time
                  << std::setw(15) << std::fixed << std::setprecision(2) << (sequential_time / manual_time) << "x"
                  << std::setw(15) << std::setprecision(2) << manual_avg << std::endl;

        // Валидация результатов
        std::cout << "\n" << std::string(50, '-') << std::endl;
        std::cout << "Валидация результатов:" << std::endl;
        
        const double expected_avg = (DEFAULT_ARRAY_SIZE - 1.0) / 2.0;
        const double tolerance = 1e-6;
        
        std::cout << "Ожидаемое среднее: " << std::fixed << std::setprecision(2) << expected_avg << std::endl;
        std::cout << "Последовательный результат: " << sequential_avg 
                  << " (ошибка: " << std::abs(sequential_avg - expected_avg) << ")" << std::endl;
        std::cout << "Reduction результат: " << reduction_avg 
                  << " (ошибка: " << std::abs(reduction_avg - expected_avg) << ")" << std::endl;
        std::cout << "Ручной результат: " << manual_avg 
                  << " (ошибка: " << std::abs(manual_avg - expected_avg) << ")" << std::endl;

        bool all_valid = (std::abs(sequential_avg - expected_avg) < tolerance) &&
                         (std::abs(reduction_avg - expected_avg) < tolerance) &&
                         (std::abs(manual_avg - expected_avg) < tolerance);

        std::cout << "Все результаты корректны: " << (all_valid ? "✓ ДА" : "✗ НЕТ") << std::endl;

        std::cout << "\n=== Бенчмаркинг завершен ===" << std::endl;
        return all_valid ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }
}