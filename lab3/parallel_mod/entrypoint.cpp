#include "vector_mod.h"
#include "test.h"
#include "performance.h"
#include <iostream>
#include <iomanip>
#include "num_threads.h"

int main(int argc, char** argv)
{
	auto measurements = run_experiments();
	std::cout << std::setfill(' ') << std::setw(2) << " T" << "  " << std::setw(3 + 2 * sizeof(IntegerWord)) << " value" << "   " << 
	             std::setw(14) << " time" << "   acceleration\n";
	for (std::size_t T = 1; T <= measurements.size(); ++T)
	{
		std::cout << std::setw(2) << T << "   0x" << std::setw(2 * sizeof(IntegerWord)) << std::setfill('0') << std::hex << measurements[T - 1].result;
		std::cout << "   " << std::setfill(' ') << std::setw(14) << std::dec << measurements[T - 1].time.count();
		std::cout << "   " << (static_cast<double>(measurements[0].time.count()) / measurements[T - 1].time.count()) << "\n";
	}

	return 0;
}