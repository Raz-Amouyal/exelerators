/* This file should be almost identical to ex2.cu from homework 2. */
/* once the TODOs in this file are complete, the RPC version of the server/client should work correctly. */

#include "ex3.h"
#include "ex2.h"
#include <cuda/atomic>
#include <new>          
#include <algorithm>    

#define HIST_SIZE   256

__device__ void prefix_sum(int arr[], int arr_size) {
    //TODO complete according to HW2
    //(This file should be almost identical to ex2.cu from homework 2.)
    int tid       = threadIdx.x;
    int nthreads  = blockDim.x;
    int local_buf[8];

    for (int stride = 1; stride < arr_size; stride *= 2) {
        int cnt = 0;
        for (int i = tid; i < arr_size; i += nthreads) {
            local_buf[cnt++] = (i >= stride) ? arr[i - stride] : 0;
        }
        __syncthreads();
        cnt = 0;
        for (int i = tid; i < arr_size; i += nthreads) {
            if (i >= stride)
                arr[i] += local_buf[cnt];
            cnt++;
        }
        __syncthreads();
    }
}


/**
 * Perform interpolation on a single image
 *
 * @param maps 3D array ([TILES_COUNT][TILES_COUNT][256]) of    
 *             the tilesâ€™ maps, in global memory.
 * @param in_img single input image, in global memory.
 * @param out_img single output buffer, in global memory.
 */
__device__ void interpolate_device(uchar* maps ,uchar *in_img, uchar* out_img);


__device__ void process_image(uchar *all_in, uchar *all_out, uchar* maps) {
    //TODO complete according to HW2
    //(This file should be almost identical to ex2.cu from homework 2.)
    __shared__ int s_hist[HIST_SIZE];

    int tid          = threadIdx.x;
    int nthreads     = blockDim.x;
    const int TPIX   = TILE_WIDTH * TILE_WIDTH;   // pixels per tile

    for (int ty = 0; ty < TILE_COUNT; ty++) {
        for (int tx = 0; tx < TILE_COUNT; tx++) {

            for (int i = tid; i < HIST_SIZE; i += nthreads)
                s_hist[i] = 0;
            __syncthreads();

            for (int p = tid; p < TPIX; p += nthreads) {
                int y = ty * TILE_WIDTH + p / TILE_WIDTH;
                int x = tx * TILE_WIDTH + p % TILE_WIDTH;
                atomicAdd(&s_hist[all_in[y * IMG_WIDTH + x]], 1);
            }
            __syncthreads();

            prefix_sum(s_hist, HIST_SIZE);

            uchar *map = maps + 256 * (ty * TILE_COUNT + tx);
            for (int i = tid; i < 256; i += nthreads)
                map[i] = (uchar)((s_hist[i] * 255) / TPIX);
            __syncthreads();
        }
    }

    interpolate_device(maps, all_in, all_out);
}


// TODO complete according to HW2:
//          implement a lock,
class ttas_lock {
public:
    cuda::atomic<int> state;   // 0 = free, 1 = held
    __device__ void lock() {
        while (true) {
            while (state.load(cuda::memory_order_relaxed) != 0) {}
            if (state.exchange(1, cuda::memory_order_acquire) == 0)
                return;
        }
    }
    __device__ void unlock() {
        state.store(0, cuda::memory_order_release);
    }
};

//          implement a MPMC queue,
struct request_slot  { int img_id; uchar *in_img; uchar *out_img; };
struct response_slot { int img_id; };


template<typename T>
struct cpu_gpu_ring {
    int               capacity;   // power of two
    int               mask;       // capacity - 1
    cuda::atomic<int> head;       // next slot to pop
    cuda::atomic<int> tail;       // next slot to push
    T                *slots;      // points to slots[capacity]
};

//          implement the persistent kernel,
__global__ void persistent_kernel(cpu_gpu_ring<request_slot>  *req_q,
                       cpu_gpu_ring<response_slot> *resp_q,
                       ttas_lock                   *req_pop_lock,
                       ttas_lock                   *resp_push_lock,
                       cuda::atomic<int>           *stop_flag)
{
    __shared__ request_slot task;
    __shared__ int          task_state;       // 0 = none, 1 = task, 2 = stop
    __shared__ uchar        maps[TILE_COUNT * TILE_COUNT * 256];

    while (true) {
        // ---- pop a request (thread 0 only, to avoid divergent lock ops) ----
        if (threadIdx.x == 0) {
            task_state = 0;
            while (task_state == 0) {
                req_pop_lock->lock();
                int h = req_q->head.load(cuda::memory_order_relaxed);
                int t = req_q->tail.load(cuda::memory_order_acquire);
                if (h < t) {
                    task = req_q->slots[h & req_q->mask];
                    req_q->head.store(h + 1, cuda::memory_order_release);
                    task_state = 1;
                }
                req_pop_lock->unlock();
                if (task_state == 1) break;

                if (stop_flag->load(cuda::memory_order_acquire)) {
                    task_state = 2;
                    break;
                }
            }
        }
        __syncthreads();

        if (task_state == 2) return;

        process_image(task.in_img, task.out_img, maps);
        __syncthreads();

        // ---- push the response (thread 0 only) ----
        if (threadIdx.x == 0) {
            while (true) {
                resp_push_lock->lock();
                int t = resp_q->tail.load(cuda::memory_order_relaxed);
                int h = resp_q->head.load(cuda::memory_order_acquire);
                if (t - h < resp_q->capacity) {
                    resp_q->slots[t & resp_q->mask].img_id = task.img_id;
                    resp_q->tail.store(t + 1, cuda::memory_order_release);
                    resp_push_lock->unlock();
                    break;
                }
                resp_push_lock->unlock();
            }
        }
        __syncthreads();
    }
}

//          implement a function for calculating the threadblocks count
static int calc_threadblocks(int threads_per_block)
{
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    const size_t shmem_per_block =
            sizeof(int) * 256                       // histogram
          + TILE_COUNT * TILE_COUNT * 256           // maps
          + 1024                                    // interpolate_device internal
          + sizeof(request_slot)                    // shared task
          + sizeof(int);                            // shared task_state

    const int regs_per_thread = 32;                 // -maxrregcount=32
    const int regs_per_block  = regs_per_thread * threads_per_block;

    int blocks_by_threads = prop.maxThreadsPerMultiProcessor / threads_per_block;
    int blocks_by_regs    = prop.regsPerMultiprocessor       / regs_per_block;
    int blocks_by_shmem   = prop.sharedMemPerMultiprocessor  / shmem_per_block;

    int blocks_per_sm = std::min({blocks_by_threads, blocks_by_regs, blocks_by_shmem});
    if (blocks_per_sm < 1) blocks_per_sm = 1;
    return blocks_per_sm * prop.multiProcessorCount;
}


static int next_pow2(int x)
{
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}


// (This file should be almost identical to ex2.cu from homework 2.)


class queue_server : public image_processing_server
{
public:
    //TODO complete according to HW2
    //(This file should be almost identical to ex2.cu from homework 2.)
    int                            num_blocks;
    int                            queue_capacity;

    void                          *req_q_buf;
    void                          *resp_q_buf;
    size_t                         req_bytes;
    size_t                         resp_bytes;
    cuda::atomic<int>             *stop_flag;

    cpu_gpu_ring<request_slot>    *req_q;
    cpu_gpu_ring<response_slot>   *resp_q;

    ttas_lock                     *d_req_pop_lock;
    ttas_lock                     *d_resp_push_lock;

    queue_server(int threads)
    {
        //TODO complete according to HW2
        //(This file should be almost identical to ex2.cu from homework 2.)
        num_blocks     = calc_threadblocks(threads);
        queue_capacity = next_pow2(16 * num_blocks); // queue size = 2^ceil(log2(16 * #threadblocks))

        // ---- Request queue (CPU -> GPU): pinned host memory ----
        req_bytes  = sizeof(cpu_gpu_ring<request_slot>) + queue_capacity * sizeof(request_slot);
        CUDA_CHECK(cudaMallocHost(&req_q_buf, req_bytes));
        req_q = new (req_q_buf) cpu_gpu_ring<request_slot>();
        req_q->capacity = queue_capacity;
        req_q->mask     = queue_capacity - 1;
        req_q->head.store(0);
        req_q->tail.store(0);
        req_q->slots = reinterpret_cast<request_slot*>(static_cast<char*>(req_q_buf) + sizeof(cpu_gpu_ring<request_slot>));

        // ---- Response queue (GPU -> CPU): pinned host memory ----
        resp_bytes = sizeof(cpu_gpu_ring<response_slot>) + queue_capacity * sizeof(response_slot);
        CUDA_CHECK(cudaMallocHost(&resp_q_buf, resp_bytes));
        resp_q = new (resp_q_buf) cpu_gpu_ring<response_slot>();
        resp_q->capacity = queue_capacity;
        resp_q->mask     = queue_capacity - 1;
        resp_q->head.store(0);
        resp_q->tail.store(0);
        resp_q->slots = reinterpret_cast<response_slot*>(static_cast<char*>(resp_q_buf) + sizeof(cpu_gpu_ring<response_slot>));

        // ---- Stop flag: pinned host memory (load-only on GPU, store on CPU) ----
        CUDA_CHECK(cudaMallocHost(&stop_flag, sizeof(cuda::atomic<int>)));
        new (stop_flag) cuda::atomic<int>(0);

        // ---- Locks: device memory (PCIe RMW is not atomic) ----
        CUDA_CHECK(cudaMalloc(&d_req_pop_lock,    sizeof(ttas_lock)));
        CUDA_CHECK(cudaMalloc(&d_resp_push_lock,  sizeof(ttas_lock)));
        CUDA_CHECK(cudaMemset(d_req_pop_lock,   0, sizeof(ttas_lock)));
        CUDA_CHECK(cudaMemset(d_resp_push_lock, 0, sizeof(ttas_lock)));

        // ---- Launch the persistent kernel ----
        persistent_kernel<<<num_blocks, threads>>>(req_q, resp_q, d_req_pop_lock, d_resp_push_lock, stop_flag);
    }

    ~queue_server() override
    {
        //TODO complete according to HW2
        //(This file should be almost identical to ex2.cu from homework 2.)
        stop_flag->store(1, cuda::memory_order_release);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaFree(d_req_pop_lock));
        CUDA_CHECK(cudaFree(d_resp_push_lock));
        CUDA_CHECK(cudaFreeHost(stop_flag));
        CUDA_CHECK(cudaFreeHost(req_q_buf));
        CUDA_CHECK(cudaFreeHost(resp_q_buf));
    }

    bool enqueue(int img_id, uchar *img_in, uchar *img_out) override
    {
        //TODO complete according to HW2
        //(This file should be almost identical to ex2.cu from homework 2.)
        int t = req_q->tail.load(cuda::memory_order_relaxed);
        int h = req_q->head.load(cuda::memory_order_acquire);
        if (t - h >= req_q->capacity)
            return false;

        request_slot slot = { img_id, img_in, img_out };
        req_q->slots[t & req_q->mask] = slot;
        req_q->tail.store(t + 1, cuda::memory_order_release);
        return true;
    }

    bool dequeue(int *img_id) override
    {
        //TODO complete according to HW2
        //(This file should be almost identical to ex2.cu from homework 2.)
        int h = resp_q->head.load(cuda::memory_order_relaxed);
        int t = resp_q->tail.load(cuda::memory_order_acquire);
        if (h >= t)
            return false;

        *img_id = resp_q->slots[h & resp_q->mask].img_id;
        resp_q->head.store(h + 1, cuda::memory_order_release);
        return true;    
    }
};


std::unique_ptr<queue_server> create_queues_server(int threads)
{
    return std::make_unique<queue_server>(threads);
}
