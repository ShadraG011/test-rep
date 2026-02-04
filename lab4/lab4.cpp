/**
 * @brief Параллельная реализация Дискретного Преобразования Фурье (DFT) и обратного DFT с OpenMP.
 * 
 * Данный файл содержит как последовательную, так и параллельную реализации прямого и обратного
 * Дискретного Преобразования Фурье. Программа сравнивает производительность обоих подходов,
 * сохраняет результаты в CSV файлы и выводит сравнительную таблицу.
 * 
 * Математические формулы:
 *   Прямое DFT:  X[k] = Σₙ₌₀ᴺ⁻¹ x[n] · e^(-2πi·k·n/N)
 *   Обратное DFT: x[n] = (1/N) · Σₖ₌₀ᴺ⁻¹ X[k] · e^(2πi·k·n/N)
 */

#include <complex>
#include <vector>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <random>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <chrono>
#include <omp.h>
#include <map>
#include <tuple>
#include <utility>

// Константа пи для точных вычислений
constexpr double PI = 3.14159265358979323846;

/**
 * @namespace signal_processing
 * @brief Пространство имен для операций обработки сигналов.
 * 
 * Содержит функции для выполнения преобразований Фурье, генерации сигналов,
 * измерения производительности и сохранения результатов.
 */
namespace signal_processing {

/**
 * @brief Выполняет прямое Дискретное Преобразование Фурье (DFT) последовательно.
 * 
 * @param input Вектор входного сигнала во временной области
 * @return std::vector<std::complex<double>> Спектр в частотной области
 */
std::vector<std::complex<double>> compute_dft_sequential(const std::vector<std::complex<double>>& input) {
    if (input.empty()) {
        throw std::invalid_argument("Входной вектор не может быть пустым");
    }

    const size_t N = input.size();
    std::vector<std::complex<double>> output(N);
    
    for (size_t k = 0; k < N; ++k) {
        std::complex<double> sum(0.0, 0.0);
        
        for (size_t n = 0; n < N; ++n) {
            const double angle = -2.0 * PI * static_cast<double>(k) * static_cast<double>(n) / static_cast<double>(N);
            const std::complex<double> twiddle(std::cos(angle), std::sin(angle));
            sum += input[n] * twiddle;
        }
        
        output[k] = sum;
    }
    
    return output;
}

/**
 * @brief Выполняет прямое Дискретное Преобразование Фурье (DFT) параллельно с OpenMP.
 * 
 * @param input Вектор входного сигнала во временной области
 * @return std::vector<std::complex<double>> Спектр в частотной области
 */
std::vector<std::complex<double>> compute_dft_parallel(const std::vector<std::complex<double>>& input) {
    if (input.empty()) {
        throw std::invalid_argument("Входной вектор не может быть пустым");
    }

    const size_t N = input.size();
    std::vector<std::complex<double>> output(N);
    
    #pragma omp parallel for
    for (size_t k = 0; k < N; ++k) {
        std::complex<double> sum(0.0, 0.0);
        
        for (size_t n = 0; n < N; ++n) {
            const double angle = -2.0 * PI * static_cast<double>(k) * static_cast<double>(n) / static_cast<double>(N);
            const std::complex<double> twiddle(std::cos(angle), std::sin(angle));
            sum += input[n] * twiddle;
        }
        
        output[k] = sum;
    }
    
    return output;
}

/**
 * @brief Выполняет обратное Дискретное Преобразование Фурье (IDFT) последовательно.
 * 
 * @param input Вектор спектра в частотной области
 * @return std::vector<std::complex<double>> Восстановленный сигнал во временной области
 */
std::vector<std::complex<double>> compute_idft_sequential(const std::vector<std::complex<double>>& input) {
    if (input.empty()) {
        throw std::invalid_argument("Входной вектор не может быть пустым");
    }

    const size_t N = input.size();
    std::vector<std::complex<double>> output(N);
    
    for (size_t n = 0; n < N; ++n) {
        std::complex<double> sum(0.0, 0.0);
        
        for (size_t k = 0; k < N; ++k) {
            const double angle = 2.0 * PI * static_cast<double>(k) * static_cast<double>(n) / static_cast<double>(N);
            const std::complex<double> twiddle(std::cos(angle), std::sin(angle));
            sum += input[k] * twiddle;
        }
        
        output[n] = sum / static_cast<double>(N);
    }
    
    return output;
}

/**
 * @brief Выполняет обратное Дискретное Преобразование Фурье (IDFT) параллельно с OpenMP.
 * 
 * @param input Вектор спектра в частотной области
 * @return std::vector<std::complex<double>> Восстановленный сигнал во временной области
 */
std::vector<std::complex<double>> compute_idft_parallel(const std::vector<std::complex<double>>& input) {
    if (input.empty()) {
        throw std::invalid_argument("Входной вектор не может быть пустым");
    }

    const size_t N = input.size();
    std::vector<std::complex<double>> output(N);
    
    #pragma omp parallel for
    for (size_t n = 0; n < N; ++n) {
        std::complex<double> sum(0.0, 0.0);
        
        for (size_t k = 0; k < N; ++k) {
            const double angle = 2.0 * PI * static_cast<double>(k) * static_cast<double>(n) / static_cast<double>(N);
            const std::complex<double> twiddle(std::cos(angle), std::sin(angle));
            sum += input[k] * twiddle;
        }
        
        output[n] = sum / static_cast<double>(N);
    }
    
    return output;
}

/**
 * @brief Генерирует тестовый сигнал для анализа.
 * 
 * @param size Количество точек в сигнале
 * @param sampling_rate Частота дискретизации (Гц)
 * @return std::vector<std::complex<double>> Сгенерированный тестовый сигнал
 */
std::vector<std::complex<double>> generate_test_signal(size_t size, double sampling_rate = 1000.0) {
    if (size == 0) {
        throw std::invalid_argument("Размер сигнала должен быть больше нуля");
    }

    std::vector<std::complex<double>> signal(size);
    const double dt = 1.0 / sampling_rate;
    
    // Генерируем сигнал: сумма двух синусоид (50 Гц и 120 Гц) с шумом
    for (size_t n = 0; n < size; ++n) {
        const double t = n * dt;
        const double noise = 0.1 * (static_cast<double>(rand()) / RAND_MAX - 0.5);
        const double value = 0.7 * std::sin(2.0 * PI * 50.0 * t) + 
                            0.5 * std::sin(2.0 * PI * 120.0 * t) + noise;
        signal[n] = std::complex<double>(value, 0.0);
    }
    
    return signal;
}

/**
 * @brief Измеряет время выполнения функции.
 * 
 * @tparam Func Тип функции
 * @param func Функция для измерения
 * @param iterations Количество итераций для усреднения
 * @return double Среднее время выполнения в миллисекундах
 */
template<typename Func>
double measure_execution_time(Func func, size_t iterations = 5) {
    if (iterations == 0) {
        throw std::invalid_argument("Количество итераций должно быть больше нуля");
    }
    
    // Прогревочный запуск
    func();
    
    double total_time = 0.0;
    
    for (size_t i = 0; i < iterations; ++i) {
        auto start_time = std::chrono::high_resolution_clock::now();
        func();
        auto end_time = std::chrono::high_resolution_clock::now();
        
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        total_time += duration.count() / 1000.0; // конвертация в миллисекунды
    }
    
    return total_time / static_cast<double>(iterations);
}

/**
 * @brief Сохраняет результаты производительности в CSV файл.
 * 
 * @param filename Имя файла для сохранения
 * @param results Вектор результатов измерений
 */
void save_performance_results(const std::string& filename, 
                             const std::vector<std::tuple<std::string, std::string, size_t, double, int>>& results) {
    std::ofstream file(filename);
    
    if (!file.is_open()) {
        std::cerr << "Ошибка: Не удалось открыть файл " << filename << " для записи\n";
        return;
    }
    
    // Заголовок
    file << "Метод,Тип,Размер,Время_мс,Потоки\n";
    
    // Данные
    for (const auto& result : results) {
        file << std::get<0>(result) << ","   // Метод
             << std::get<1>(result) << ","   // Тип (DFT/IDFT)
             << std::get<2>(result) << ","   // Размер
             << std::fixed << std::setprecision(6) << std::get<3>(result) << ","  // Время
             << std::get<4>(result) << "\n"; // Потоки
    }
    
    file.close();
    std::cout << "Результаты производительности сохранены в файл: " << filename << "\n";
}

/**
 * @brief Печатает сравнительную таблицу производительности.
 * 
 * @param results Вектор результатов измерений
 */
#include <map>        // ДОБАВЛЕНО: для std::map
#include <tuple>      // ДОБАВЛЕНО: для std::tuple
#include <utility>    // ДОБАВЛЕНО: для std::pair

/**
 * @brief Печатает сравнительную таблицу производительности.
 * 
 * @param results Вектор результатов измерений
 */
void print_performance_table(const std::vector<std::tuple<std::string, std::string, size_t, double, int>>& results) {
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "СРАВНИТЕЛЬНАЯ ТАБЛИЦА ПРОИЗВОДИТЕЛЬНОСТИ\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << std::setw(15) << "Метод" 
              << std::setw(10) << "Тип" 
              << std::setw(10) << "Размер" 
              << std::setw(15) << "Время (мс)" 
              << std::setw(10) << "Потоки"
              << std::setw(15) << "Ускорение\n";
    std::cout << std::string(80, '-') << "\n";
    
    // Находим последовательные версии для сравнения
    std::map<std::pair<std::string, size_t>, double> sequential_times;
    
    for (const auto& result : results) {
        if (std::get<0>(result) == "Последовательный") {
            sequential_times[{std::get<1>(result), std::get<2>(result)}] = std::get<3>(result);
        }
    }
    
    for (const auto& result : results) {
        double sequential_time = 0.0;
        auto key = std::make_pair(std::get<1>(result), std::get<2>(result));
        
        if (sequential_times.find(key) != sequential_times.end()) {
            sequential_time = sequential_times[key];
        }
        
        double acceleration = (sequential_time > 0 && std::get<3>(result) > 0) ? 
                              sequential_time / std::get<3>(result) : 0.0;
        
        std::cout << std::setw(15) << std::get<0>(result)
                  << std::setw(10) << std::get<1>(result)
                  << std::setw(10) << std::get<2>(result)
                  << std::setw(15) << std::fixed << std::setprecision(4) << std::get<3>(result)
                  << std::setw(10) << std::get<4>(result);
        
        if (std::get<0>(result) != "Последовательный" && acceleration > 0) {
            std::cout << std::setw(15) << std::fixed << std::setprecision(2) << acceleration << "x";
        } else {
            std::cout << std::setw(15) << "-";
        }
        
        std::cout << "\n";
    }
    
    std::cout << std::string(80, '=') << "\n\n";
}

} // namespace signal_processing

/**
 * @brief Точка входа в программу.
 * 
 * Программа выполняет следующие шаги:
 * 1. Генерирует тестовые сигналы разных размеров
 * 2. Измеряет время выполнения последовательных и параллельных версий DFT/IDFT
 * 3. Сохраняет результаты производительности в CSV файл
 * 4. Выводит сравнительную таблицу в консоль
 * 5. Сохраняет сигналы для одного из размеров в CSV файлы для визуализации
 * 
 * @return int Код возврата: 0 при успехе, ненулевой код при ошибке
 */
int main() {
    try {
        std::cout << "=== Параллельная реализация DFT/IDFT с OpenMP ===\n";

        // Параметры тестирования
        const std::vector<size_t> signal_sizes = {64, 128, 256, 512}; // Размеры для тестирования
        const size_t benchmark_iterations = 3; // Количество итераций для усреднения
        const size_t visualization_size = 256; // Размер для визуализации сигналов
        const double sampling_rate = 1000.0; // Частота дискретизации 1 кГц
        
        std::cout << "  Параметры тестирования:\n\n";
        std::cout << "- Размеры для тестирования: ";
        for (size_t size : signal_sizes) std::cout << size << " ";
        std::cout << "\n";
        std::cout << "- Количество итераций для усреднения: " << benchmark_iterations << "\n";
        std::cout << "- Размер для визуализации: "            << visualization_size   << "\n";
        std::cout << "- Частота дискретизации: "              << sampling_rate        << " Гц\n\n";

        // Вектор для хранения результатов производительности
        std::vector<std::tuple<std::string, std::string, size_t, double, int>> performance_results;

        // 1. Тестирование производительности для разных размеров
        std::cout << "Запуск тестов производительности...\n";
        
        for (size_t size : signal_sizes) {
            std::cout << "\nТестирование для размера N = " << size << "...\n";
            
            // Генерация тестового сигнала
            auto test_signal = signal_processing::generate_test_signal(size, sampling_rate);
            
            // Тестирование последовательного DFT
            double time_dft_seq = signal_processing::measure_execution_time([&]() {
                signal_processing::compute_dft_sequential(test_signal);
            }, benchmark_iterations);
            
            performance_results.emplace_back("Последовательный", "DFT", size, time_dft_seq, 1);
            
            // Тестирование параллельного DFT
            double time_dft_par = signal_processing::measure_execution_time([&]() {
                signal_processing::compute_dft_parallel(test_signal);
            }, benchmark_iterations);
            
            performance_results.emplace_back("Параллельный", "DFT", size, time_dft_par, omp_get_max_threads());
            
            // Тестирование последовательного IDFT (на спектре от последовательного DFT)
            auto spectrum_seq = signal_processing::compute_dft_sequential(test_signal);
            double time_idft_seq = signal_processing::measure_execution_time([&]() {
                signal_processing::compute_idft_sequential(spectrum_seq);
            }, benchmark_iterations);
            
            performance_results.emplace_back("Последовательный", "IDFT", size, time_idft_seq, 1);
            
            // Тестирование параллельного IDFT (на спектре от параллельного DFT)
            auto spectrum_par = signal_processing::compute_dft_parallel(test_signal);
            double time_idft_par = signal_processing::measure_execution_time([&]() {
                signal_processing::compute_idft_parallel(spectrum_par);
            }, benchmark_iterations);
            
            performance_results.emplace_back("Параллельный", "IDFT", size, time_idft_par, omp_get_max_threads());
            
            // Вывод промежуточных результатов
            std::cout << "  Последовательный DFT: "  << std::fixed << std::setprecision(4) << time_dft_seq <<  " мс\n";
            std::cout << "  Параллельный DFT:    "   << std::fixed << std::setprecision(4) << time_dft_par <<  " мс\n";
            std::cout << "  Последовательный IDFT: " << std::fixed << std::setprecision(4) << time_idft_seq << " мс\n";
            std::cout << "  Параллельный IDFT:    "  << std::fixed << std::setprecision(4) << time_idft_par << " мс\n";
            
            // Расчет ускорения
            double accel_dft = (time_dft_par > 0) ? time_dft_seq / time_dft_par : 0.0;
            double accel_idft = (time_idft_par > 0) ? time_idft_seq / time_idft_par : 0.0;
            
            std::cout << "  Ускорение DFT:   " << std::fixed << std::setprecision(2) << accel_dft  << "x\n";
            std::cout << "  Ускорение IDFT:  " << std::fixed << std::setprecision(2) << accel_idft << "x\n";
        }
        
        // 2. Сохранение результатов производительности
        std::string base_path = std::filesystem::current_path().string() + "/";
        signal_processing::save_performance_results(base_path + "performance_results.csv", performance_results);
        
        // 3. Вывод сравнительной таблицы
        signal_processing::print_performance_table(performance_results);
        
        // 4. Генерация и сохранение сигналов для визуализации
        std::cout << "\n Генерация сигналов для визуализации (размер = " << visualization_size << ")...\n";
        
        auto signal_vis = signal_processing::generate_test_signal(visualization_size, sampling_rate);
        auto spectrum_vis = signal_processing::compute_dft_parallel(signal_vis);
        auto reconstructed_vis = signal_processing::compute_idft_parallel(spectrum_vis);
        
        // Сохранение сигналов в CSV файлы
        auto save_signal_to_csv = [&](const std::string& filename, 
                                    const std::vector<std::complex<double>>& data,
                                    bool is_time_domain) {
            std::ofstream file(base_path + filename);
            if (!file.is_open()) {
                std::cerr << "Ошибка: Не удалось открыть файл " << filename << " для записи\n";
                return false;
            }
            
            if (is_time_domain) {
                file << "Индекс,Время_с,Значение,Амплитуда\n";
                const double dt = 1.0 / sampling_rate;
                for (size_t i = 0; i < data.size(); ++i) {
                    const double time = i * dt;
                    const double value = data[i].real();
                    const double amplitude = std::abs(data[i]);
                    file << i << "," << std::fixed << std::setprecision(6) << time
                         << "," << value << "," << amplitude << "\n";
                }
            } else {
                file << "Индекс,Частота_Гц,Вещественная,Мнимая,Амплитуда\n";
                const double df = sampling_rate / static_cast<double>(data.size());
                for (size_t i = 0; i < data.size(); ++i) {
                    double frequency;
                    if (i <= data.size()/2) {
                        frequency = i * df;
                    } else {
                        frequency = (i - data.size()) * df;
                    }
                    const double real = data[i].real();
                    const double imag = data[i].imag();
                    const double amplitude = std::sqrt(real*real + imag*imag);
                    file << i << "," << std::fixed << std::setprecision(2) << frequency
                         << "," << real << "," << imag << "," << amplitude << "\n";
                }
            }
            
            file.close();
            std::cout << filename << " сохранен\n";
            return true;
        };
        
        // Сохраняем все три сигнала
        save_signal_to_csv("original_signal.csv", signal_vis, true);
        save_signal_to_csv("frequency_spectrum.csv", spectrum_vis, false);
        save_signal_to_csv("reconstructed_signal.csv", reconstructed_vis, true);
        
        // 5. Валидация результатов
        std::cout << "\n Валидация результатов...\n";
        bool validation_passed = true;
        double max_error = 0.0;
        
        for (size_t i = 0; i < signal_vis.size(); ++i) {
            double error = std::abs(signal_vis[i] - reconstructed_vis[i]);
            if (error > max_error) max_error = error;
            if (error > 1e-10) { // Порог для проверки
                validation_passed = false;
            }
        }
        
        std::cout << "Максимальная ошибка восстановления: " << std::scientific << max_error << "\n";
        std::cout << (validation_passed ? "Валидация пройдена успешно" : "Валидация не пройдена") << "\n\n";
        
        // 6. Рекомендации по результатам
        std::cout << "Рекомендации по использованию:\n";
        std::cout << "- Для малых размеров (N < 128) последовательная версия может быть быстрее из-за накладных расходов на создание потоков\n";
        std::cout << "- Для больших размеров (N > 256) параллельная версия дает значительное ускорение\n";
        std::cout << "- Оптимальное количество потоков зависит от количества ядер процессора и размера задачи\n";
        std::cout << "- Для реальных приложений рекомендуется использовать FFT вместо DFT для больших N\n\n";
        
        std::cout << "Тестирование завершено успешно!\n";
        return 0;
        
    } catch (const std::exception& e) {
        std::cerr << "Критическая ошибка: " << e.what() << std::endl;
        return -1;
    }
}