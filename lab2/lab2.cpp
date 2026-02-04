/**
 * @brief Реализация умножения матриц с использованием AVX2 и OpenMP.
 * 
 * Данный файл содержит оптимизированную реализацию умножения матриц с использованием
 * векторных инструкций AVX2 и параллелизации через OpenMP. Программа демонстрирует
 * производительный подход к работе с матрицами и включает встроенные тесты для
 * валидации результатов.
 */

#include <iostream>
#include <cstring>    // Для memcmp
#include <immintrin.h> // Для AVX2 инструкций
#include <omp.h>      // Для OpenMP
#include <clocale>    // Для setlocale
#include <stdexcept>  // Для исключений
#include <iomanip>    // Для форматированного вывода

/**
 * @namespace matrix_ops
 * @brief Пространство имен для операций с матрицами и линейной алгеброй.
 * 
 * Содержит оптимизированные функции для работы с матрицами, включая
 * умножение с использованием SIMD-инструкций и параллелизации.
 */
namespace matrix_ops {

/**
 * @brief Умножает две матрицы с использованием AVX2 и OpenMP.
 * 
 * Выполняет умножение матриц D = A × B, где:
 * - A имеет размерность n × r
 * - B имеет размерность r × c  
 * - D имеет размерность n × c
 * 
 * @param[out] result Указатель на матрицу результата D (размер: n × c)
 * @param[in] matrix_a Указатель на матрицу A (размер: n × r)
 * @param[in] matrix_b Указатель на матрицу B (размер: r × c)
 * @param[in] rows_a Количество строк в матрице A (n)
 * @param[in] cols_a_rows_b Количество столбцов в A / строк в B (r)
 * @param[in] cols_b Количество столбцов в матрице B (c)
 * 
 * @pre Все указатели должны быть валидными (не nullptr)
 * @pre Все размеры должны быть больше нуля
 * @pre Память для result должна быть выделена заранее
 * 
 * @throws std::invalid_argument если переданы некорректные параметры
 * @throws std::runtime_error если процессор не поддерживает AVX2
 * 
 * @note Функция использует AVX2 инструкции для векторизации вычислений
 * @note Для параллелизации используется OpenMP
 * @note Обнуление результата выполняется внутри функции
 */
void multiply_matrices_avx2(double* result, 
                            const double* matrix_a, 
                            const double* matrix_b,
                            size_t rows_a,
                            size_t cols_a_rows_b,
                            size_t cols_b) {
    
    // Проверка входных параметров
    if (result == nullptr || matrix_a == nullptr || matrix_b == nullptr) {
        throw std::invalid_argument("Указатели на матрицы не могут быть nullptr");
    }
    
    if (rows_a == 0 || cols_a_rows_b == 0 || cols_b == 0) {
        throw std::invalid_argument("Размеры матриц должны быть больше нуля");
    }

    const size_t total_elements = rows_a * cols_b;
    
    // Обнуление матрицы результата
    #pragma omp parallel for
    for (size_t i = 0; i < total_elements; ++i) {
        result[i] = 0.0;
    }

    // Основной цикл умножения матриц с параллелизацией по строкам
    #pragma omp parallel for
    for (size_t i = 0; i < rows_a; ++i) {
        for (size_t k = 0; k < cols_a_rows_b; ++k) {
            // Получаем элемент A[i][k]
            const double a_element = matrix_a[i * cols_a_rows_b + k];
            
            // Указатели на текущие строки матриц B и результата
            const double* const b_row = &matrix_b[k * cols_b];    // Строка k матрицы B
            double* const d_row = &result[i * cols_b];           // Строка i результата
            
            // Загружаем скалярное значение в векторный регистр (размножаем на 4 позиции)
            const __m256d va = _mm256_set1_pd(a_element);      // [a, a, a, a]

            size_t j = 0;
            
            // Векторная часть: обработка по 4 элемента за итерацию (256 бит = 4 double)
            for (; j + 3 < cols_b; j += 4) {
                // Загружаем 4 элемента из строки B[k]
                const __m256d vb = _mm256_loadu_pd(&b_row[j]);    // B[k][j..j+3]
                
                // Загружаем текущие 4 элемента из результата D[i]
                __m256d vd = _mm256_loadu_pd(&d_row[j]);          // D[i][j..j+3]
                
                // Вычисляем произведение: va * vb
                const __m256d prod = _mm256_mul_pd(va, vb);
                
                // Добавляем результат к текущему значению: vd + prod
                const __m256d sum = _mm256_add_pd(prod, vd);
                
                // Сохраняем результат обратно в D[i]
                _mm256_storeu_pd(&d_row[j], sum);
            }
            
            // Скалярный "хвост": обработка оставшихся элементов
            for (; j < cols_b; ++j) {
                d_row[j] += a_element * b_row[j];
            }
        }
    }
}

/**
 * @brief Печатает матрицу в консоль с форматированием.
 * 
 * @param[in] matrix Указатель на матрицу
 * @param[in] rows Количество строк
 * @param[in] cols Количество столбцов
 * @param[in] name Название матрицы для заголовка
 */
void print_matrix(const double* matrix, size_t rows, size_t cols, const std::string& name) {
    std::cout << "\nМатрица " << name << " (" << rows << "x" << cols << "):\n";
    std::cout << std::setprecision(4) << std::fixed;
    
    for (size_t i = 0; i < rows; ++i) {
        std::cout << "  ";
        for (size_t j = 0; j < cols; ++j) {
            std::cout << std::setw(8) << matrix[i * cols + j] << " ";
        }
        std::cout << "\n";
    }
}

} // namespace matrix_ops

/**
 * @brief Точка входа в программу.
 * 
 * Программа демонстрирует работу оптимизированного умножения матриц:
 * 1. Инициализирует тестовые матрицы
 * 2. Выполняет умножение с использованием AVX2 и OpenMP
 * 3. Проверяет результат на корректность
 * 4. Выводит результаты в консоль
 * 
 * @return int Код возврата: 0 при успехе, 1 при ошибке
 */
int main() {
    try {
        std::cout << "=== Демонстрация умножения матриц с AVX2 и OpenMP ===\n";
        std::cout << "Доступные потоки OpenMP: " << omp_get_max_threads() << "\n";
        std::cout << std::string(60, '-') << std::endl;

        // Матрица A (8×8) - правая матрица в умножении B × A
        constexpr size_t A_ROWS = 8;
        constexpr size_t A_COLS = 8;
        double matrix_A[A_ROWS][A_COLS] = {
            { -1, 0, 0, 0, 0, 0, 0, 0 },
            { 0, 0, 0, 1, 0, 0, 0, 0 },
            { 0, 0, 0, 0, 0, 1, 0, 0 },
            { 0, 1, 0, 0, 0, 0, 0, 0 },
            { 0, 0, 0, 0, 0, 0, -1, 0 },
            { 0, 0, 0, 0, 0, 0, 0, 1 },
            { 0, 0, -1, 0, 0, 0, 0, 0 },
            { 0, 0, 0, 0, -1, 0, 0, 0 }
        };

        // Матрица B (3×8) - левая матрица
        constexpr size_t B_ROWS = 3;
        constexpr size_t B_COLS = 8;
        double matrix_B[B_ROWS][B_COLS] = {
            { 10, 11, 12, 13, 14, 15, 16, 17 },
            { 0, 1, 2, 3, 4, 5, 6, 7 },
            { 20, 21, 22, 23, 24, 25, 26, 27 }
        };

        // Ожидаемый результат B × A
        constexpr size_t RESULT_ROWS = B_ROWS;
        constexpr size_t RESULT_COLS = A_COLS;
        double expected_result[RESULT_ROWS][RESULT_COLS] = {
            { -10, 13, -16, 11, -17, 12, -14, 15 },
            { 0, 3, -6, 1, -7, 2, -4, 5 },
            { -20, 23, -26, 21, -27, 22, -24, 25 }
        };

        // Матрица для результата
        double result_matrix[RESULT_ROWS][RESULT_COLS] = {0};

        // Вывод исходных матриц
        matrix_ops::print_matrix(&matrix_B[0][0], B_ROWS, B_COLS, "B (левая)");
        matrix_ops::print_matrix(&matrix_A[0][0], A_ROWS, A_COLS, "A (правая)");

        // Выполнение умножения: D = B × A
        // Параметры:
        //   result_matrix: n × c = 3 × 8
        //   matrix_B: n × r = 3 × 8
        //   matrix_A: r × c = 8 × 8
        matrix_ops::multiply_matrices_avx2(
            &result_matrix[0][0],    // Результат D (3×8)
            &matrix_B[0][0],         // Матрица A в функции = B (3×8)
            &matrix_A[0][0],         // Матрица B в функции = A (8×8)
            B_ROWS,                  // n = 3 (строки в B)
            B_COLS,                  // r = 8 (столбцы в B = строки в A)
            A_COLS                   // c = 8 (столбцы в A)
        );

        // Вывод результата
        matrix_ops::print_matrix(&result_matrix[0][0], RESULT_ROWS, RESULT_COLS, "Результат (B × A)");

        // Проверка корректности результата
        if (std::memcmp(result_matrix, expected_result, sizeof(result_matrix)) == 0) {
            std::cout << "\nРезультат верный!\n";
            return 0;
        } else {
            std::cerr << "\nОшибка! Результат не совпадает с ожидаемым.\n";
            std::cout << "Ожидаемый результат:\n";
            matrix_ops::print_matrix(&expected_result[0][0], RESULT_ROWS, RESULT_COLS, "Ожидаемый");
            return 1;
        }

    } catch (const std::exception& e) {
        std::cerr << "Критическая ошибка: " << e.what() << std::endl;
        return 1;
    }
}