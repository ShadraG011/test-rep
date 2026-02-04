#include "vector_mod.h"
#include "mod_ops.h"
#include "num_threads.h"
#include <vector>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <iostream>

// Кастомный барьер (заменяем std::barrier из-за проблем с MinGW)
class custom_barrier {
    unsigned current_barrier_id = 0;
    const unsigned T_max;
    unsigned T;
    std::mutex mtx;
    std::condition_variable cv;
public:
    explicit custom_barrier(unsigned threads): T_max(threads), T(T_max) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock {mtx};
        if(--T) {
            auto inner_id = current_barrier_id;
            cv.wait(lock, [this, inner_id] { return inner_id != current_barrier_id; });
        }
        else {
            T = T_max;
            current_barrier_id++;
            cv.notify_all();
        }
    }
};

// Быстрое возведение в степень по модулю
IntegerWord pow_mod(IntegerWord base, IntegerWord power, IntegerWord mod) {
    if (mod == 1) return 0;
    IntegerWord result = 1;
    base = base % mod;
    while (power > 0) {
        if (power & 1) {
            result = mul_mod(result, base, mod);
        }
        power >>= 1;
        base = mul_mod(base, base, mod);
    }
    return result;
}

// Специальная версия для word_pow
IntegerWord word_pow_mod(size_t power, IntegerWord mod) {
    if (power == 0) return 1;
    if (mod == 0) return 0;
    
    // Вычисляем (-mod) % mod безопасно
    long long neg_mod = -static_cast<long long>(mod) % static_cast<long long>(mod);
    if (neg_mod < 0) neg_mod += mod;
    return pow_mod(static_cast<IntegerWord>(neg_mod), static_cast<IntegerWord>(power), mod);
}

// Структура для диапазона работы потока
struct thread_range {
    std::size_t start, end;
    thread_range(std::size_t s, std::size_t e) : start(s), end(e) {} // КОНСТРУКТОР ОБЯЗАТЕЛЕН!
};

// Вычисление диапазона для потока
thread_range vector_thread_range(size_t total_words, unsigned total_threads, unsigned thread_num) {
    if (total_threads == 0) total_threads = 1;
    
    size_t chunk_size = total_words / total_threads;
    size_t remainder = total_words % total_threads;
    
    size_t start, end;
    if (thread_num < remainder) {
        start = thread_num * (chunk_size + 1);
        end = start + chunk_size + 1;
    } else {
        start = thread_num * chunk_size + remainder;
        end = start + chunk_size;
    }
    
    return thread_range(start, end);
}

// Структура для результата потока
struct thread_result_t {
    alignas(std::hardware_destructive_interference_size) IntegerWord value = 0;
};

// Основная функция вычисления вектора по модулю
IntegerWord vector_mod(const IntegerWord* V, std::size_t N, IntegerWord mod) {
    if (N == 0) return 0;
    
    unsigned total_threads = get_num_threads();
    if (total_threads == 0) total_threads = 1;
    if (total_threads > N) total_threads = static_cast<unsigned>(N);
    
    std::vector<std::thread> threads;
    if (total_threads > 1) {
        threads.reserve(total_threads - 1);
    }
    
    std::vector<thread_result_t> results(total_threads);
    custom_barrier bar(total_threads);
    
    auto worker = [V, N, mod, &results, &bar](unsigned tid, unsigned total_threads) {
        thread_range range = vector_thread_range(N, total_threads, tid);
        std::size_t start = range.start;
        std::size_t end = range.end;
        
        IntegerWord local_sum = 0;
        for (std::size_t i = end; i > start;) {
            --i;
            local_sum = add_mod(times_word(local_sum, mod), V[i], mod);
        }
        
        IntegerWord shift = word_pow_mod(start, mod);
        results[tid].value = mul_mod(local_sum, shift, mod);
        
        // Параллельное суммирование по дереву
        for (size_t step = 1, round = 2; step < static_cast<size_t>(total_threads); step = round, round *= 2) {
            bar.arrive_and_wait();
            if (tid % round == 0 && tid + step < total_threads) {
                results[tid].value = add_mod(results[tid].value, results[tid + step].value, mod);
            }
        }
    };
    
    // Запускаем все потоки, кроме основного (tid=0)
    for (unsigned i = 1; i < total_threads; ++i) {
        threads.emplace_back(worker, i, total_threads);
    }
    
    // Выполняем работу первого потока в основном потоке
    worker(0, total_threads);
    
    // Ждем завершения всех потоков
    for (auto& thread : threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    
    return results[0].value;
}

// Точка входа в программу
int main() {
    // Инициализируем количество потоков
    set_num_threads(4); // Устанавливаем 4 потока
    
    // Тестовые данные
    IntegerWord test_vector[] = {1, 2, 3, 4, 5};
    std::size_t N = sizeof(test_vector) / sizeof(test_vector[0]);
    IntegerWord mod = 1000000007ULL;
    
    std::cout << "Vector: [1, 2, 3, 4, 5]" << std::endl;
    std::cout << "Interpreted as polynomial: 1 + 2*x + 3*x^2 + 4*x^3 + 5*x^4" << std::endl;
    std::cout << "Evaluating at x = " << mod << " mod " << mod << std::endl;
    
    IntegerWord result = vector_mod(test_vector, N, mod);
    std::cout << "Result: " << result << std::endl;
    
    return 0;
}