#define EIGEN_USE_GPU
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/resource_mgr.h"
#include "tensorflow/core/framework/resource_var.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

using namespace tensorflow;
using GPUDevice = Eigen::GpuDevice;

// Spiking rows longer than this many edges keep their first chunk; the remaining chunks go to a
// device queue that a second, full-occupancy launch walks, so a few long rows (e.g. a background
// input with thousands of targets per source) do not serialize on single warps.
constexpr int64_t kCompactRowChunk = 1024;

// One warp per 32 consecutive (sample, delayed-source row) items: a ballot finds the spiking
// items and the whole warp walks each spiking row's edges (coalesced), adding spike * weight
// into the FP32 (target, synapse type) pair sums with one atomic per edge.
template <typename T>
__global__ void CompactPairCurrents(const T* spikes, const int64_t* ptr, const uint32_t* targets,
    const T* weights, int64_t rows, int64_t batch, int64_t pairs, int64_t edges, float* sums,
    int64_t* queue, unsigned long long* queue_count, int64_t capacity) {
  // Connectivity is validated on the host when the cell is built. Out-of-range rows or
  // targets in directly supplied tensors are skipped so no access leaves the buffers.
  const int lane = threadIdx.x & 31;
  const int64_t total = rows * batch;
  const int64_t stride = ((static_cast<int64_t>(blockDim.x) * gridDim.x) >> 5) * 32;
  for (int64_t base = ((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5) * 32;
       base < total; base += stride) {
    const int64_t index = base + lane;
    const float spike = index < total ? static_cast<float>(spikes[index]) : 0.0f;
    unsigned active = __ballot_sync(0xffffffffu, spike != 0.0f);
    while (active) {
      const int source = __ffs(active) - 1;
      active &= active - 1;
      const float amplitude = __shfl_sync(0xffffffffu, spike, source);
      const int64_t item = base + source, row = item % rows, slot = item / rows;
      const int64_t begin = ptr[row], end = ptr[row + 1];
      if (begin < 0 || begin > end || end > edges) continue;
      // Edges [begin, stop) and [tail, end) are walked here, the chunks between them are queued.
      int64_t stop = end, tail = end;
      if (queue != nullptr && end - begin > kCompactRowChunk) {
        const int64_t extra = (end - begin - 1) / kCompactRowChunk;
        unsigned long long position = 0;
        if (lane == 0) position = atomicAdd(queue_count, static_cast<unsigned long long>(extra));
        position = __shfl_sync(0xffffffffu, position, 0);
        // capacity bounds the sum of extras for valid rows (see LaunchCompactCurrents). Rows
        // that overlap in directly supplied tensors can exceed it: every entry below capacity
        // is still written by the row that reserved it, and the rest is walked here.
        const int64_t room = capacity - static_cast<int64_t>(position);
        const int64_t fit = room < 0 ? 0 : min(room, extra);
        for (int64_t j = lane; j < fit; j += 32) {
          queue[2 * (position + j)] = item;
          queue[2 * (position + j) + 1] = begin + (j + 1) * kCompactRowChunk;
        }
        stop = begin + kCompactRowChunk;
        tail = min(end, stop + fit * kCompactRowChunk);
      }
      float* out = sums + slot * pairs;
      for (int64_t edge = begin + lane; edge < end; edge += 32) {
        if (edge >= stop) {
          edge += tail - stop;
          stop = end;
          if (edge >= end) break;
        }
        const uint32_t pair = targets[edge];
        if (pair < static_cast<uint64_t>(pairs))
          atomicAdd(out + pair, amplitude * static_cast<float>(weights[edge]));
      }
    }
  }
}

// One warp per queued (item, first edge) chunk of a long spiking row.
template <typename T>
__global__ void CompactPairChunks(const T* spikes, const int64_t* ptr, const uint32_t* targets,
    const T* weights, int64_t rows, int64_t pairs, float* sums, const int64_t* queue,
    const unsigned long long* queue_count, int64_t capacity) {
  const int lane = threadIdx.x & 31;
  const int64_t warps = (static_cast<int64_t>(blockDim.x) * gridDim.x) >> 5;
  const int64_t count = min(static_cast<int64_t>(*queue_count), capacity);
  for (int64_t entry = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
       entry < count; entry += warps) {
    const int64_t item = queue[2 * entry], start = queue[2 * entry + 1];
    const int64_t row = item % rows, slot = item / rows;
    const float amplitude = static_cast<float>(spikes[item]);
    const int64_t end = min(start + kCompactRowChunk, ptr[row + 1]);
    float* out = sums + slot * pairs;
    for (int64_t edge = start + lane; edge < end; edge += 32) {
      const uint32_t pair = targets[edge];
      if (pair < static_cast<uint64_t>(pairs))
        atomicAdd(out + pair, amplitude * static_cast<float>(weights[edge]));
    }
  }
}

// currents[(sample * neurons + target) * bases + r] = sum over types of
// pair_sums[(sample * neurons + target) * types + type] * basis[type, r].
template <typename T>
__global__ void CompactPairProject(const float* sums, const T* basis, int64_t outputs,
    int64_t types, int64_t bases, float* currents) {
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < outputs; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t receptor = index % bases;
    const float* pair = sums + (index / bases) * types;
    float total = 0.0f;
    for (int64_t type = 0; type < types; ++type) {
      const float factor = static_cast<float>(basis[type * bases + receptor]);
      if (factor != 0.0f) total += pair[type] * factor;
    }
    currents[index] = total;
  }
}

// FP32 [batch * neurons, bases] currents of one compact population (every entry written).
template <typename T>
absl::Status LaunchCompactCurrents(OpKernelContext* c, const GPUDevice& device, const T* spikes,
    const int64_t* ptr, const uint32_t* targets, const T* weights, const T* basis, int64_t rows,
    int64_t batch, int64_t neurons, int64_t types, int64_t bases, int64_t edges, float* currents) {
  const int64_t pairs = neurons * types, outputs = batch * neurons * bases;
  if (outputs == 0) return absl::OkStatus();
  Tensor pair_sums;
  TF_RETURN_IF_ERROR(c->allocate_temp(DT_FLOAT, TensorShape({batch * pairs}), &pair_sums));
  float* sums = pair_sums.flat<float>().data();
  if (cudaMemsetAsync(sums, 0, batch * pairs * sizeof(float), device.stream()) != cudaSuccess)
    return errors::Internal("Compact pair-current reset failed.");
  const int64_t warps = (rows * batch + 31) / 32;
  if (warps > 0) {
    // Each long row queues ceil(len / chunk) - 1 <= len / chunk chunks, so one sample queues at
    // most edges / chunk of them.
    const bool queued = edges > kCompactRowChunk;
    const int64_t capacity = queued ? batch * (edges / kCompactRowChunk) : 0;
    Tensor queue_storage, count_storage;
    int64_t* queue = nullptr;
    unsigned long long* count = nullptr;
    if (queued) {
      TF_RETURN_IF_ERROR(c->allocate_temp(DT_INT64, TensorShape({2 * capacity}), &queue_storage));
      TF_RETURN_IF_ERROR(c->allocate_temp(DT_INT64, TensorShape({1}), &count_storage));
      queue = queue_storage.flat<int64_t>().data();
      count = reinterpret_cast<unsigned long long*>(count_storage.flat<int64_t>().data());
      if (cudaMemsetAsync(count, 0, sizeof(unsigned long long), device.stream()) != cudaSuccess)
        return errors::Internal("Compact chunk-queue reset failed.");
    }
    TF_RETURN_IF_ERROR(GpuLaunchKernel(CompactPairCurrents<T>,
        static_cast<int>(std::min<int64_t>((warps + 7) / 8, 1 << 20)), 256, 0, device.stream(),
        spikes, ptr, targets, weights, rows, batch, pairs, edges, sums, queue, count, capacity));
    if (queued) {
      int device_id = 0, processors = 80;
      if (cudaGetDevice(&device_id) != cudaSuccess ||
          cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device_id) != cudaSuccess) {
        cudaGetLastError();
        processors = 80;
      }
      TF_RETURN_IF_ERROR(GpuLaunchKernel(CompactPairChunks<T>,
          static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(processors * 8, (capacity + 7) / 8))),
          256, 0, device.stream(), spikes, ptr, targets, weights, rows, pairs, sums, queue, count,
          capacity));
    }
  }
  return GpuLaunchKernel(CompactPairProject<T>,
      static_cast<int>(std::min<int64_t>((outputs + 255) / 256, 65535)), 256, 0, device.stream(),
      sums, basis, outputs, types, bases, currents);
}

template <typename T>
class CompactInferenceGPU : public OpKernel {
 public:
  explicit CompactInferenceGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_neurons", &neurons_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &spikes = c->input(0), &ptr = c->input(1),
                 &targets = c->input(2), &weights = c->input(3), &basis = c->input(4);
    OP_REQUIRES(c, spikes.dims() == 2 && ptr.dims() == 1 &&
        targets.dims() == 1 && weights.dims() == 1 && basis.dims() == 2 &&
        basis.dim_size(0) > 0 && basis.dim_size(1) > 0 &&
        spikes.dim_size(1) % neurons_ == 0 &&
        ptr.NumElements() == spikes.dim_size(1) + 1 &&
        targets.NumElements() == weights.NumElements(),
        errors::InvalidArgument("Invalid compact inference dimensions"));
    Tensor* out;
    OP_REQUIRES_OK(c, c->allocate_output(0,
        {spikes.dim_size(0) * neurons_, basis.dim_size(1)}, &out));
    Tensor accumulator;
    OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, out->shape(), &accumulator));
    auto device = c->eigen_device<GPUDevice>();
    OP_REQUIRES_OK(c, LaunchCompactCurrents<T>(c, device, spikes.flat<T>().data(),
        ptr.flat<int64_t>().data(), targets.flat<uint32>().data(), weights.flat<T>().data(),
        basis.flat<T>().data(), spikes.dim_size(1), spikes.dim_size(0), neurons_,
        basis.dim_size(0), basis.dim_size(1), weights.NumElements(), accumulator.flat<float>().data()));
    out->flat<T>().device(device) = accumulator.flat<float>().cast<T>();
  }
 private:
  int64_t neurons_;
};

REGISTER_KERNEL_BUILDER(Name("CompactInferenceCurrents").Device(DEVICE_GPU)
    .TypeConstraint<float>("T"), CompactInferenceGPU<float>);
REGISTER_KERNEL_BUILDER(Name("CompactInferenceCurrents").Device(DEVICE_GPU)
    .TypeConstraint<Eigen::half>("T"), CompactInferenceGPU<Eigen::half>);

// projected[pair * batch + sample] (pair-major): the samples of one edge's pair share a memory
// sector, so a reverse chunk gathers them together instead of from batch separate regions.
template <typename T>
__global__ void CompactProjectGradient(const T* grad, const T* basis, int64_t batch,
    int64_t neurons, int64_t types, int64_t bases, float* projected) {
  const int64_t pairs = neurons * types;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < batch * pairs; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t pair = index / batch, slot = index % batch;
    const int64_t target = pair / types, type = pair % types;
    const T* row = grad + (slot * neurons + target) * bases;
    float sum = 0.0f;
    for (int64_t receptor = 0; receptor < bases; ++receptor)
      sum += static_cast<float>(basis[type * bases + receptor]) * static_cast<float>(row[receptor]);
    projected[index] = sum;
  }
}

// One warp per delayed-source row (narrower row groups measured slower on 12-area rows averaging
// 26 edges); samples in chunks of kChunk so the edges of a row are read once per chunk. Each edge
// is owned by one lane, so the weight accumulator needs no atomics.
template <typename T, int kChunk>
__global__ void CompactReverseRows(const T* spikes, const int64_t* ptr, const uint32_t* targets,
    const float* weights, const float* projected, const T* scale, int64_t rows, int64_t batch,
    int64_t pairs, int64_t edges, T* spike_grad, float* weight_grad) {
  const int lane = threadIdx.x & 31;
  const int64_t warps = (static_cast<int64_t>(blockDim.x) * gridDim.x) >> 5;
  const float factor = static_cast<float>(*scale);
  for (int64_t row = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
       row < rows; row += warps) {
    const int64_t begin = ptr[row], end = ptr[row + 1];
    const bool valid = begin >= 0 && begin <= end && end <= edges;
    for (int64_t first = 0; first < batch; first += kChunk) {
      float spike[kChunk], credit[kChunk];
      bool active = false;
#pragma unroll
      for (int k = 0; k < kChunk; ++k) {
        const int64_t slot = first + k;
        spike[k] = slot < batch ? static_cast<float>(spikes[slot * rows + row]) : 0.0f;
        credit[k] = 0.0f;
        active = active || spike[k] > 0.0f;
      }
      if (valid) {
        for (int64_t edge = begin + lane; edge < end; edge += 32) {
          const uint32_t pair = targets[edge];
          if (pair >= pairs) continue;
          const float weight = weights[edge];
          float delta = 0.0f;
#pragma unroll
          for (int k = 0; k < kChunk; ++k) {
            const int64_t slot = first + k;
            if (slot >= batch) break;
            const float value = projected[pair * batch + slot];
            credit[k] += weight * value;
            if (spike[k] > 0.0f) delta += spike[k] * value;
          }
          if (active && weight_grad != nullptr) weight_grad[edge] += delta;
        }
      }
#pragma unroll
      for (int k = 0; k < kChunk; ++k) {
        float total = credit[k];
        for (int offset = 16; offset > 0; offset >>= 1)
          total += __shfl_xor_sync(0xffffffffu, total, offset);
        const int64_t slot = first + k;
        if (lane == 0 && slot < batch) spike_grad[slot * rows + row] = static_cast<T>(total * factor);
      }
    }
  }
}

// Batches above 4: kSlice / 4 lanes share an edge and each owns 4 consecutive samples, so the
// kSlice samples of an edge's pair are one coalesced read (as the standard spike-gradient kernel
// maps lanes); 32 / (kSlice / 4) edges are in flight per warp. The weight gradient of rows that
// spiked in the chunk is summed across the edge's lanes before one lane adds it.
template <typename T, int kSlice>
__global__ void CompactReverseRowsWide(const T* spikes, const int64_t* ptr, const uint32_t* targets,
    const float* weights, const float* projected, const T* scale, int64_t rows, int64_t batch,
    int64_t pairs, int64_t edges, T* spike_grad, float* weight_grad) {
  constexpr int kPack = 4, kLanesPerEdge = kSlice / kPack, kSlots = 32 / kLanesPerEdge;
  const int lane = threadIdx.x & 31, slot = lane / kLanesPerEdge, part = lane % kLanesPerEdge;
  const int64_t warps = (static_cast<int64_t>(blockDim.x) * gridDim.x) >> 5;
  const float factor = static_cast<float>(*scale);
  for (int64_t row = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
       row < rows; row += warps) {
    const int64_t begin = ptr[row], end = ptr[row + 1];
    const bool valid = begin >= 0 && begin <= end && end <= edges;
    for (int64_t first = 0; first < batch; first += kSlice) {
      const int64_t base = first + part * kPack;
      float spike[kPack], credit[kPack];
      bool spiking = false;
#pragma unroll
      for (int k = 0; k < kPack; ++k) {
        spike[k] = base + k < batch ? static_cast<float>(spikes[(base + k) * rows + row]) : 0.0f;
        credit[k] = 0.0f;
        spiking = spiking || spike[k] > 0.0f;
      }
      const bool active = __any_sync(0xffffffffu, spiking) && weight_grad != nullptr;
      if (valid) {
        for (int64_t group = begin; group < end; group += kSlots) {
          const int64_t edge = group + slot;
          const uint32_t pair = edge < end ? targets[edge] : 0u;
          const bool owned = edge < end && pair < static_cast<uint64_t>(pairs);
          const float weight = owned ? weights[edge] : 0.0f;
          float delta = 0.0f;
          if (owned) {
            const float* values = projected + static_cast<int64_t>(pair) * batch;
#pragma unroll
            for (int k = 0; k < kPack; ++k) {
              if (base + k < batch) {
                const float value = values[base + k];
                credit[k] += weight * value;
                if (spike[k] > 0.0f) delta += spike[k] * value;
              }
            }
          }
          if (active) {
#pragma unroll
            for (int offset = kLanesPerEdge / 2; offset > 0; offset >>= 1)
              delta += __shfl_xor_sync(0xffffffffu, delta, offset);
            if (part == 0 && owned) weight_grad[edge] += delta;
          }
        }
      }
#pragma unroll
      for (int k = 0; k < kPack; ++k) {
        float total = credit[k];
#pragma unroll
        for (int offset = kLanesPerEdge; offset < 32; offset <<= 1)
          total += __shfl_xor_sync(0xffffffffu, total, offset);
        if (slot == 0 && base + k < batch)
          spike_grad[(base + k) * rows + row] = static_cast<T>(total * factor);
      }
    }
  }
}

// Samples per chunk follow the batch: an 8-wide chunk at batch 1 costs eight warp reductions
// and eight-wide register arrays per row for one useful sample; above 4 samples, lanes share
// edges (CompactReverseRowsWide).
template <typename T>
absl::Status LaunchReverseRows(const GPUDevice& device, const T* spikes, const int64_t* ptr,
    const uint32_t* targets, const float* weights, const float* projected, const T* scale, int64_t rows,
    int64_t batch, int64_t pairs, int64_t edges, T* spike_grad, float* weight_grad) {
  const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((rows + 7) / 8, 1 << 20)));
#define COMPACT_REVERSE(K) GpuLaunchKernel(CompactReverseRows<T, K>, blocks, 256, 0, device.stream(), \
    spikes, ptr, targets, weights, projected, scale, rows, batch, pairs, edges, spike_grad, weight_grad)
#define COMPACT_REVERSE_WIDE(S) GpuLaunchKernel(CompactReverseRowsWide<T, S>, blocks, 256, 0, \
    device.stream(), spikes, ptr, targets, weights, projected, scale, rows, batch, pairs, edges, \
    spike_grad, weight_grad)
  if (batch <= 1) return COMPACT_REVERSE(1);
  if (batch <= 2) return COMPACT_REVERSE(2);
  if (batch <= 4) return COMPACT_REVERSE(4);
  if (batch <= 8) return COMPACT_REVERSE_WIDE(8);
  if (batch <= 16) return COMPACT_REVERSE_WIDE(16);
  return COMPACT_REVERSE_WIDE(32);
#undef COMPACT_REVERSE_WIDE
#undef COMPACT_REVERSE
}

template <typename T>
class CompactTrainingReverseGPU : public OpKernel {
 public:
  explicit CompactTrainingReverseGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_neurons", &neurons_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &spikes = c->input(0), &ptr = c->input(1), &targets = c->input(2),
                 &weights = c->input(3), &basis = c->input(4), &grad = c->input(5),
                 &scale = c->input(6), &accumulator = c->input(7);
    OP_REQUIRES(c, spikes.dims() == 2 && ptr.dims() == 1 && targets.dims() == 1 &&
        weights.dims() == 1 && basis.dims() == 2 && grad.dims() == 2 &&
        scale.dims() == 0 && accumulator.dims() == 1 &&
        basis.dim_size(0) > 0 && basis.dim_size(1) > 0 &&
        ptr.NumElements() == spikes.dim_size(1) + 1 &&
        targets.NumElements() == weights.NumElements() &&
        accumulator.NumElements() == weights.NumElements() &&
        grad.dim_size(0) == spikes.dim_size(0) * neurons_ &&
        grad.dim_size(1) == basis.dim_size(1),
        errors::InvalidArgument("Invalid compact training reverse dimensions"));
    const int64_t rows = spikes.dim_size(1), batch = spikes.dim_size(0),
                  types = basis.dim_size(0), bases = basis.dim_size(1),
                  edges = weights.NumElements(), pairs = neurons_ * types;
    OP_REQUIRES(c, pairs <= static_cast<int64_t>(UINT32_MAX) + 1,
                errors::InvalidArgument("Compact target/type packing exceeds uint32"));
    Tensor* spike_grad;
    OP_REQUIRES_OK(c, c->allocate_output(0, spikes.shape(), &spike_grad));
    Tensor* weight_grad;
    OP_REQUIRES_OK(c, c->forward_input_or_allocate_output({7}, 1, weights.shape(), &weight_grad));
    auto device = c->eigen_device<GPUDevice>();
    float* accumulated = weight_grad->flat<float>().data();
    const float* previous = accumulator.flat<float>().data();
    if (accumulated != previous && edges > 0) {
      OP_REQUIRES(c, cudaMemcpyAsync(accumulated, previous, edges * sizeof(float),
                                     cudaMemcpyDeviceToDevice, device.stream()) == cudaSuccess,
                  errors::Internal("Compact accumulator copy failed"));
    }
    if (spikes.NumElements() == 0) return;
    Tensor projected;
    OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, TensorShape({batch * pairs}), &projected));
    const int64_t work = batch * pairs;
    OP_REQUIRES_OK(c, GpuLaunchKernel(CompactProjectGradient<T>,
        static_cast<int>(std::min<int64_t>((work + 255) / 256, 65535)), 256, 0, device.stream(),
        grad.flat<T>().data(), basis.flat<T>().data(), batch, neurons_, types, bases,
        projected.flat<float>().data()));
    OP_REQUIRES_OK(c, LaunchReverseRows<T>(device,
        spikes.flat<T>().data(), ptr.flat<int64_t>().data(), targets.flat<uint32>().data(),
        weights.flat<float>().data(), projected.flat<float>().data(), scale.flat<T>().data(),
        rows, batch, pairs, edges, spike_grad->flat<T>().data(), accumulated));
  }
 private:
  int64_t neurons_;
};

REGISTER_KERNEL_BUILDER(Name("CompactTrainingReverse").Device(DEVICE_GPU)
    .TypeConstraint<float>("T"), CompactTrainingReverseGPU<float>);
REGISTER_KERNEL_BUILDER(Name("CompactTrainingReverse").Device(DEVICE_GPU)
    .TypeConstraint<Eigen::half>("T"), CompactTrainingReverseGPU<Eigen::half>);


// -- resource-variable forms for training (see compact_inference_ops.cc) --------------------

namespace {

absl::Status LookupCompactVariable(OpKernelContext* c, int input, int64_t n, core::RefCountPtr<Var>* var) {
  TF_RETURN_IF_ERROR(LookupResource(c, HandleFromInput(c, input), var));
  if (!(*var)->is_initialized)
    return errors::FailedPrecondition("Compact variable is uninitialized.");
  const Tensor* t = (*var)->tensor();
  if (t->dtype() != DT_FLOAT || t->dims() != 1 || t->NumElements() != n)
    return errors::InvalidArgument("Compact variable must be a float vector of ", n,
                                   " elements, got ", t->DebugString());
  return absl::OkStatus();
}

// The variable's buffer for an in-place write; copies first if a tensor still shares it.
absl::Status ExclusiveBuffer(OpKernelContext* c, Var* var, float** data) {
  Tensor* t = var->tensor();
  if (!t->RefCountIsOne()) {
    Tensor copy;
    TF_RETURN_IF_ERROR(c->allocate_temp(DT_FLOAT, t->shape(), &copy));
    if (t->NumElements() > 0 &&
        cudaMemcpyAsync(copy.flat<float>().data(), t->flat<float>().data(), t->NumElements() * sizeof(float),
                        cudaMemcpyDeviceToDevice, c->eigen_device<GPUDevice>().stream()) != cudaSuccess)
      return errors::Internal("Compact variable copy-on-write failed.");
    *t = copy;
  }
  *data = t->flat<float>().data();
  return absl::OkStatus();
}

__global__ void CompactScatterAddKernel(const int64_t* rows, const float* values, int64_t count,
                                        int64_t edges, float* target) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t row = rows[i];
    if (row >= 0 && row < edges) atomicAdd(target + row, values[i]);
  }
}

int Blocks(int64_t work, int64_t limit = 1 << 20) {
  return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, limit)));
}

}  // namespace

class CompactTrainingCurrentsResourceGPU : public OpKernel {
 public:
  explicit CompactTrainingCurrentsResourceGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_neurons", &neurons_));
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &spikes = c->input(0), &ptr = c->input(1), &targets = c->input(2), &basis = c->input(4);
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, LookupCompactVariable(c, 3, edges_, &var));
    tf_shared_lock lock(*var->mu());
    OP_REQUIRES(c, spikes.dims() == 2 &&
        ptr.NumElements() == spikes.dim_size(1) + 1 && targets.NumElements() == edges_ &&
        basis.dims() == 2 && basis.dim_size(0) > 0 && basis.dim_size(1) > 0,
        errors::InvalidArgument("Invalid compact training forward dimensions"));
    Tensor* out;
    OP_REQUIRES_OK(c, c->allocate_output(0, {spikes.dim_size(0) * neurons_, basis.dim_size(1)}, &out));
    auto device = c->eigen_device<GPUDevice>();
    OP_REQUIRES_OK(c, LaunchCompactCurrents<float>(c, device, spikes.flat<float>().data(),
        ptr.flat<int64_t>().data(), targets.flat<uint32>().data(), var->tensor()->flat<float>().data(),
        basis.flat<float>().data(), spikes.dim_size(1), spikes.dim_size(0), neurons_, basis.dim_size(0),
        basis.dim_size(1), edges_, out->flat<float>().data()));
  }
 private:
  int64_t neurons_, edges_;
};

class CompactTrainingReverseResourceGPU : public OpKernel {
 public:
  explicit CompactTrainingReverseResourceGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_neurons", &neurons_));
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
    OP_REQUIRES_OK(c, c->GetAttr("accumulate", &accumulate_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &spikes = c->input(0), &ptr = c->input(1), &targets = c->input(2),
                 &basis = c->input(4), &grad = c->input(5), &scale = c->input(6);
    core::RefCountPtr<Var> weights_var, acc_var;
    OP_REQUIRES_OK(c, LookupCompactVariable(c, 3, edges_, &weights_var));
    if (accumulate_) {
      OP_REQUIRES_OK(c, LookupCompactVariable(c, 7, edges_, &acc_var));
      OP_REQUIRES(c, acc_var.get() != weights_var.get(),
                  errors::InvalidArgument("The accumulator must differ from the weights"));
    }
    OP_REQUIRES(c, spikes.dims() == 2 &&
        ptr.NumElements() == spikes.dim_size(1) + 1 && targets.NumElements() == edges_ &&
        basis.dims() == 2 && basis.dim_size(0) > 0 && basis.dim_size(1) > 0 && grad.dims() == 2 &&
        grad.dim_size(0) == spikes.dim_size(0) * neurons_ && grad.dim_size(1) == basis.dim_size(1) &&
        scale.dims() == 0,
        errors::InvalidArgument("Invalid compact training reverse dimensions"));
    const int64_t rows = spikes.dim_size(1), batch = spikes.dim_size(0),
                  types = basis.dim_size(0), bases = basis.dim_size(1), pairs = neurons_ * types;
    OP_REQUIRES(c, pairs <= static_cast<int64_t>(UINT32_MAX) + 1,
                errors::InvalidArgument("Compact target/type packing exceeds uint32"));
    tf_shared_lock weights_lock(*weights_var->mu());
    std::unique_ptr<mutex_lock> acc_lock;
    float* accumulated = nullptr;
    if (accumulate_) {
      acc_lock.reset(new (mutex_lock)(*acc_var->mu()));
      OP_REQUIRES_OK(c, ExclusiveBuffer(c, acc_var.get(), &accumulated));
    }
    Tensor* spike_grad;
    OP_REQUIRES_OK(c, c->allocate_output(0, spikes.shape(), &spike_grad));
    if (spikes.NumElements() == 0) return;
    auto device = c->eigen_device<GPUDevice>();
    Tensor projected;
    OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, TensorShape({batch * pairs}), &projected));
    OP_REQUIRES_OK(c, GpuLaunchKernel(CompactProjectGradient<float>, Blocks(batch * pairs, 65535), 256, 0,
        device.stream(), grad.flat<float>().data(), basis.flat<float>().data(), batch, neurons_, types, bases,
        projected.flat<float>().data()));
    OP_REQUIRES_OK(c, LaunchReverseRows<float>(device,
        spikes.flat<float>().data(), ptr.flat<int64_t>().data(), targets.flat<uint32>().data(),
        weights_var->tensor()->flat<float>().data(), projected.flat<float>().data(), scale.flat<float>().data(),
        rows, batch, pairs, edges_, spike_grad->flat<float>().data(), accumulated));
  }
 private:
  int64_t neurons_, edges_;
  bool accumulate_;
};

class CompactResourceZeroGPU : public OpKernel {
 public:
  explicit CompactResourceZeroGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, LookupResource(c, HandleFromInput(c, 0), &var));
    mutex_lock lock(*var->mu());
    Tensor* t = var->tensor();
    if (!var->is_initialized || t->dtype() != DT_FLOAT || t->NumElements() != edges_ || !t->RefCountIsOne()) {
      // Release the old buffer before allocating, so resizing never holds both.
      *t = Tensor();
      Tensor fresh;
      OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, TensorShape({edges_}), &fresh));
      *t = fresh;
      var->is_initialized = true;
    }
    if (edges_ > 0)
      OP_REQUIRES(c, cudaMemsetAsync(t->flat<float>().data(), 0, edges_ * sizeof(float),
                                     c->eigen_device<GPUDevice>().stream()) == cudaSuccess,
                  errors::Internal("Compact accumulator reset failed."));
  }
 private:
  int64_t edges_;
};

class CompactResourceScatterAddGPU : public OpKernel {
 public:
  explicit CompactResourceScatterAddGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &rows = c->input(1), &values = c->input(2);
    OP_REQUIRES(c, rows.dims() == 1 && values.dims() == 1 && rows.NumElements() == values.NumElements(),
                errors::InvalidArgument("rows and values must be vectors of equal length"));
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, LookupCompactVariable(c, 0, edges_, &var));
    mutex_lock lock(*var->mu());
    float* target = nullptr;
    OP_REQUIRES_OK(c, ExclusiveBuffer(c, var.get(), &target));
    const int64_t count = rows.NumElements();
    if (count == 0) return;
    auto device = c->eigen_device<GPUDevice>();
    OP_REQUIRES_OK(c, GpuLaunchKernel(CompactScatterAddKernel, Blocks(count), 256, 0, device.stream(),
        rows.flat<int64_t>().data(), values.flat<float>().data(), count, edges_, target));
  }
 private:
  int64_t edges_;
};

REGISTER_KERNEL_BUILDER(Name("CompactTrainingCurrentsResource").Device(DEVICE_GPU)
    .TypeConstraint<float>("T").HostMemory("weights"), CompactTrainingCurrentsResourceGPU);
REGISTER_KERNEL_BUILDER(Name("CompactTrainingReverseResource").Device(DEVICE_GPU)
    .TypeConstraint<float>("T").HostMemory("weights").HostMemory("accumulator"),
    CompactTrainingReverseResourceGPU);
REGISTER_KERNEL_BUILDER(Name("CompactResourceZero").Device(DEVICE_GPU).HostMemory("accumulator"),
    CompactResourceZeroGPU);
REGISTER_KERNEL_BUILDER(Name("CompactResourceScatterAdd").Device(DEVICE_GPU).HostMemory("accumulator"),
    CompactResourceScatterAddGPU);


namespace {
__global__ void CompactGatherKernel(const float* source, const int64_t* indices, int64_t count, int64_t edges,
                                    float* values) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t index = indices[i];
    // Indices are produced by the caller's own tables; an invalid one reads as NaN, never out of bounds.
    values[i] = (index >= 0 && index < edges) ? source[index] : __int_as_float(0x7fc00000);
  }
}
}  // namespace

class CompactResourceGatherGPU : public OpKernel {
 public:
  explicit CompactResourceGatherGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor& indices = c->input(1);
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, LookupCompactVariable(c, 0, edges_, &var));
    tf_shared_lock lock(*var->mu());
    Tensor* out;
    OP_REQUIRES_OK(c, c->allocate_output(0, indices.shape(), &out));
    const int64_t count = indices.NumElements();
    if (count == 0) return;
    auto device = c->eigen_device<GPUDevice>();
    OP_REQUIRES_OK(c, GpuLaunchKernel(CompactGatherKernel, Blocks(count), 256, 0, device.stream(),
        var->tensor()->flat<float>().data(), indices.flat<int64_t>().data(), count, edges_,
        out->flat<float>().data()));
  }
 private:
  int64_t edges_;
};

REGISTER_KERNEL_BUILDER(Name("CompactResourceGather").Device(DEVICE_GPU).HostMemory("variable"),
    CompactResourceGatherGPU);


class CompactResourceAssignSliceGPU : public OpKernel {
 public:
  explicit CompactResourceAssignSliceGPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &start_tensor = c->input(1), &values = c->input(2);
    OP_REQUIRES(c, start_tensor.dims() == 0 && values.dims() == 1,
                errors::InvalidArgument("start must be a scalar and values a vector"));
    const int64_t start = start_tensor.scalar<int64_t>()(), count = values.NumElements();
    OP_REQUIRES(c, start >= 0 && start + count <= edges_, errors::InvalidArgument("Slice out of range"));
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, LookupCompactVariable(c, 0, edges_, &var));
    mutex_lock lock(*var->mu());
    float* target = nullptr;
    OP_REQUIRES_OK(c, ExclusiveBuffer(c, var.get(), &target));
    if (count == 0) return;
    OP_REQUIRES(c, cudaMemcpyAsync(target + start, values.flat<float>().data(), count * sizeof(float),
                                   cudaMemcpyDeviceToDevice, c->eigen_device<GPUDevice>().stream()) == cudaSuccess,
                errors::Internal("Compact slice assignment failed."));
  }
 private:
  int64_t edges_;
};

REGISTER_KERNEL_BUILDER(Name("CompactResourceAssignSlice").Device(DEVICE_GPU)
    .HostMemory("variable").HostMemory("start"), CompactResourceAssignSliceGPU);
