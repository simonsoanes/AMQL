// The process's share of the device as the operating system sees it.
//
// Under Windows' WDDM a process's device allocations are paged by the OS: once
// the process uses more local video memory than the budget the OS gives it, the
// OS moves allocations to system memory and every kernel that touches them reads
// over the bus. The budget is less than the device's free memory when other
// programs hold video memory, so cudaMemGetInfo alone does not show when that
// starts. DXGI reports both the budget and the process's usage for the adapter
// whose LUID the CUDA device carries.

#include <cstddef>

#if defined(_WIN32) && !defined(AMQL_HIP)

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <cuda_runtime.h>
#include <cstring>
#include <mutex>

#pragma comment(lib, "dxgi.lib")

static std::mutex gWddmMutex;
static IDXGIAdapter3* gWddmAdapter[16] = {};
static bool gWddmTried[16] = {};

// The current device's local segment: the process's usage and the OS's budget for it, in
// bytes. False when the device is not a WDDM adapter (TCC, or no DXGI match), or the query fails.
bool amql_wddm_memory(size_t* usage, size_t* budget)
{
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { cudaGetLastError(); return false; }
    if (device < 0 || device >= 16) return false;
    IDXGIAdapter3* adapter = nullptr;
    {
        std::lock_guard<std::mutex> lock(gWddmMutex);
        if (!gWddmTried[device])
        {
            gWddmTried[device] = true;
            cudaDeviceProp prop;
            if (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.tccDriver == 0)
            {
                LUID luid;
                std::memcpy(&luid, prop.luid, sizeof(luid));
                IDXGIFactory4* factory = nullptr;
                if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))))
                {
                    IDXGIAdapter3* a = nullptr;
                    if (SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a))))
                        gWddmAdapter[device] = a;
                    factory->Release();
                }
            }
            else cudaGetLastError();
        }
        adapter = gWddmAdapter[device];
    }
    if (!adapter) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
    if (FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return false;
    *usage = (size_t)info.CurrentUsage;
    *budget = (size_t)info.Budget;
    return true;
}

#else

bool amql_wddm_memory(size_t* usage, size_t* budget) { (void)usage; (void)budget; return false; }

#endif
