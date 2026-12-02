#define EIGEN_USE_GPU
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/resource_mgr.h"
#include "tensorflow/core/framework/resource_var.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

using namespace tensorflow;
using GPUDevice = Eigen::GpuDevice;

template <typename T>
__global__ void CompactProject(const T* spikes, const int64_t* ptr,
    const uint32_t* targets, const T* weights, const T* basis,
    int64_t rows, int64_t batch, int64_t neurons, int64_t types, int64_t bases, int64_t edges,
    float* out) {
  // Connectivity is validated on the host when the cell is built. Out-of-range rows or
  // targets in directly supplied tensors are skipped so no access leaves the buffers.
  const uint64_t packed_limit = static_cast<uint64_t>(neurons) * types;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < rows * batch; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const float spike = static_cast<float>(spikes[index]);
    if (spike == 0.0f) continue;
    const int64_t row = index % rows, slot = index / rows;
    const int64_t begin = ptr[row], end = ptr[row + 1];
    if (begin < 0 || begin > end || end > edges) continue;
    for (int64_t edge = begin; edge < end; ++edge) {
      if (targets[edge] >= packed_limit) continue;
      const int64_t target = targets[edge] / types, type = targets[edge] % types;
      for (int64_t receptor = 0; receptor < bases; ++receptor) {
        const float factor = static_cast<float>(basis[type * bases + receptor]);
        if (factor != 0.0f)
          atomicAdd(out + (slot * neurons + target) * bases + receptor,
              spike * static_cast<float>(weights[edge]) * factor);
      }
    }
  }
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
    accumulator.flat<float>().device(device) = accumulator.flat<float>().constant(0);
    const int64_t work = spikes.NumElements();
    if (work > 0) {
      const int blocks = static_cast<int>(std::min<int64_t>((work + 255) / 256, 4096));
      OP_REQUIRES_OK(c, GpuLaunchKernel(CompactProject<T>, blocks, 256, 0, device.stream(),
          spikes.flat<T>().data(), ptr.flat<int64_t>().data(), targets.flat<uint32>().data(),
          weights.flat<T>().data(), basis.flat<T>().data(), spikes.dim_size(1),
          spikes.dim_size(0), neurons_, basis.dim_size(0), basis.dim_size(1),
          weights.NumElements(), accumulator.flat<float>().data()));
    }
    out->flat<T>().device(device) = accumulator.flat<float>().cast<T>();
  }
 private:
  int64_t neurons_;
};

REGISTER_KERNEL_BUILDER(Name("CompactInferenceCurrents").Device(DEVICE_GPU)
    .TypeConstraint<float>("T"), CompactInferenceGPU<float>);
REGISTER_KERNEL_BUILDER(Name("CompactInferenceCurrents").Device(DEVICE_GPU)
    .TypeConstraint<Eigen::half>("T"), CompactInferenceGPU<Eigen::half>);

template <typename T>
__global__ void CompactProjectGradient(const T* grad, const T* basis, int64_t batch,
    int64_t neurons, int64_t types, int64_t bases, float* projected) {
  const int64_t pairs = neurons * types;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < batch * pairs; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t slot = index / pairs, pair = index % pairs;
    const int64_t target = pair / types, type = pair % types;
    const T* row = grad + (slot * neurons + target) * bases;
    float sum = 0.0f;
    for (int64_t receptor = 0; receptor < bases; ++receptor)
      sum += static_cast<float>(basis[type * bases + receptor]) * static_cast<float>(row[receptor]);
    projected[index] = sum;
  }
}

// One warp per delayed-source row; samples in chunks of kChunk so the edges of a
// row are read once per chunk. Each edge is owned by one lane, so the weight
// accumulator needs no atomics.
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
            const float value = projected[slot * pairs + pair];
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
          total += __shfl_xor_sync(0xffffffff, total, offset);
        const int64_t slot = first + k;
        if (lane == 0 && slot < batch) spike_grad[slot * rows + row] = static_cast<T>(total * factor);
      }
    }
  }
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
    const int64_t warps_needed = rows;
    const int blocks = static_cast<int>(std::min<int64_t>((warps_needed + 7) / 8, 1 << 20));
    OP_REQUIRES_OK(c, GpuLaunchKernel(CompactReverseRows<T, 8>, blocks, 256, 0, device.stream(),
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
    out->flat<float>().device(device) = out->flat<float>().constant(0.0f);
    const int64_t work = spikes.NumElements();
    if (work == 0) return;
    OP_REQUIRES_OK(c, GpuLaunchKernel(CompactProject<float>, Blocks(work, 4096), 256, 0, device.stream(),
        spikes.flat<float>().data(), ptr.flat<int64_t>().data(), targets.flat<uint32>().data(),
        var->tensor()->flat<float>().data(), basis.flat<float>().data(), spikes.dim_size(1),
        spikes.dim_size(0), neurons_, basis.dim_size(0), basis.dim_size(1), edges_,
        out->flat<float>().data()));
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
    OP_REQUIRES_OK(c, GpuLaunchKernel(CompactReverseRows<float, 8>, Blocks(rows * 32), 256, 0, device.stream(),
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
