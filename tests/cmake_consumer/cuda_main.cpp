// The CUDA backend from an installed mymyr: explores a task's state space with the device BrFS and with the host BrFS,
// and exits 0 when they agree. Without a CUDA device it reports the build (the device code's library has loaded) and
// exits 0, so that a machine without a GPU checks that the program links and starts.
//   cuda_consumer <task.txt>
#include "mymyr/cuda/brfs.hpp"
#include "mymyr/search/brfs.hpp"
#include "mymyr/task/task.hpp"

#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char** argv)
{
    try
    {
        if (argc != 2)
        {
            std::fprintf(stderr, "usage: cuda_consumer <task.txt>\n");
            return 2;
        }
        const std::string build(mymyr::cuda::build_info());
        const auto task = mymyr::Task::from_text_file(argv[1]);
        if (mymyr::cuda::device_count() == 0)
        {
            std::printf("%s: no CUDA device, no device search\n", build.c_str());
            return 0;
        }
        mymyr::BrfsOptions host_options;
        host_options.stop_at_goal = false;
        host_options.fingerprint = true;
        const mymyr::BrfsResult host = mymyr::brfs(*task, host_options);

        mymyr::cuda::DeviceBrfsOptions options;
        options.stop_at_goal = false;
        options.fingerprint = true;
        const auto context = mymyr::cuda::DeviceContext::create(0);
        const mymyr::BrfsResult device = mymyr::cuda::brfs(context, task, options).result;

        std::printf("%s: device BrFS %llu states, host BrFS %llu\n", build.c_str(),
                    static_cast<unsigned long long>(device.states), static_cast<unsigned long long>(host.states));
        return device.states == host.states && device.fingerprint == host.fingerprint ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
