#include <vector>
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/resource_mgr.h"
#include "tensorflow/core/framework/resource_var.h"
#include "tensorflow/core/framework/shape_inference.h"

using namespace tensorflow;

REGISTER_OP("CompactInferenceCurrents")
    .Input("spikes: T")
    .Input("row_ptr: int64")
    .Input("targets: uint32")
    .Input("weights: T")
    .Input("basis: T")
    .Output("currents: T")
    .Attr("T: {float, half}")
    .Attr("n_neurons: int >= 1")
    .SetShapeFn([](shape_inference::InferenceContext* c) {
      shape_inference::ShapeHandle spikes, basis, vector;
      TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 2, &spikes));
      for (int i = 1; i < 4; ++i)
        TF_RETURN_IF_ERROR(c->WithRank(c->input(i), 1, &vector));
      TF_RETURN_IF_ERROR(c->WithRank(c->input(4), 2, &basis));
      int64_t neurons;
      TF_RETURN_IF_ERROR(c->GetAttr("n_neurons", &neurons));
      shape_inference::DimensionHandle rows;
      TF_RETURN_IF_ERROR(c->Multiply(c->Dim(spikes, 0), neurons, &rows));
      c->set_output(0, c->Matrix(rows, c->Dim(basis, 1)));
      return absl::OkStatus();
    });

template <typename T>
class CompactInferenceCPU : public OpKernel {
 public:
  explicit CompactInferenceCPU(OpKernelConstruction* c) : OpKernel(c) {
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
    const int64_t rows = spikes.dim_size(1), batch = spikes.dim_size(0),
                  types = basis.dim_size(0), bases = basis.dim_size(1),
                  edges = weights.NumElements(), out_size = neurons_ * bases;
    auto offsets = ptr.flat<int64_t>();
    auto packed = targets.flat<uint32>();
    // Connectivity is validated once when the cell is built; per call, only the rows
    // and edges an active source visits are checked, so frozen inference never scans
    // every edge at every step.
    OP_REQUIRES(c, offsets(0) == 0 && offsets(rows) == edges,
                errors::InvalidArgument("Invalid compact row endpoints"));
    const uint64_t packed_limit = static_cast<uint64_t>(neurons_) * types;
    Tensor* out;
    OP_REQUIRES_OK(c, c->allocate_output(0, {batch * neurons_, bases}, &out));
    std::vector<float> accumulated(batch * out_size, 0.0f);
    auto input = spikes.flat<T>();
    auto values = weights.flat<T>();
    auto factors = basis.flat<T>();
    for (int64_t slot = 0; slot < batch; ++slot)
      for (int64_t row = 0; row < rows; ++row) {
        const float spike = static_cast<float>(input(slot * rows + row));
        if (spike == 0.0f) continue;
        const int64_t begin = offsets(row), end = offsets(row + 1);
        OP_REQUIRES(c, begin >= 0 && begin <= end && end <= edges,
                    errors::InvalidArgument("Invalid compact row offsets"));
        for (int64_t edge = begin; edge < end; ++edge) {
          OP_REQUIRES(c, packed(edge) < packed_limit,
                      errors::InvalidArgument("Invalid compact target/type"));
          const int64_t target = packed(edge) / types, type = packed(edge) % types;
          for (int64_t receptor = 0; receptor < bases; ++receptor)
            accumulated[slot * out_size + target * bases + receptor] +=
                spike * static_cast<float>(values(edge)) *
                static_cast<float>(factors(type * bases + receptor));
        }
      }
    auto output = out->flat<T>();
    for (int64_t i = 0; i < output.size(); ++i) output(i) = static_cast<T>(accumulated[i]);
  }
 private:
  int64_t neurons_;
};

REGISTER_KERNEL_BUILDER(Name("CompactInferenceCurrents").Device(DEVICE_CPU)
    .TypeConstraint<float>("T"), CompactInferenceCPU<float>);
REGISTER_KERNEL_BUILDER(Name("CompactInferenceCurrents").Device(DEVICE_CPU)
    .TypeConstraint<Eigen::half>("T"), CompactInferenceCPU<Eigen::half>);

// Reverse of the recurrent projection on the compact layout. With
// H[b, t * types + s] = sum_r basis[s, r] * current_grad[b * n + t, r], each row
// (delayed source) receives spike_grad[b, row] = scale * sum_e w_e * H[b, packed_e]
// for every row, silent ones included; the FP32 weight accumulator adds
// sum_b spike[b, row] * H[b, packed_e] on rows with a positive spike (the gate of
// the standard FP32 CSR-master backward) and is unchanged elsewhere.
REGISTER_OP("CompactTrainingReverse")
    .Input("spikes: T")
    .Input("row_ptr: int64")
    .Input("targets: uint32")
    .Input("weights: float")
    .Input("basis: T")
    .Input("current_grad: T")
    .Input("spike_gradient_scale: T")
    .Input("accumulator: float")
    .Output("spike_grad: T")
    .Output("weight_grad: float")
    .Attr("T: {float, half}")
    .Attr("n_neurons: int >= 1")
    .SetShapeFn([](shape_inference::InferenceContext* c) {
      shape_inference::ShapeHandle spikes, matrix, vector, scalar, weights, accumulator;
      TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 2, &spikes));
      for (int i : {1, 2})
        TF_RETURN_IF_ERROR(c->WithRank(c->input(i), 1, &vector));
      TF_RETURN_IF_ERROR(c->WithRank(c->input(3), 1, &weights));
      TF_RETURN_IF_ERROR(c->WithRank(c->input(4), 2, &matrix));
      TF_RETURN_IF_ERROR(c->WithRank(c->input(5), 2, &matrix));
      TF_RETURN_IF_ERROR(c->WithRank(c->input(6), 0, &scalar));
      TF_RETURN_IF_ERROR(c->WithRank(c->input(7), 1, &accumulator));
      TF_RETURN_IF_ERROR(c->Merge(weights, accumulator, &weights));
      c->set_output(0, spikes);
      c->set_output(1, weights);
      return absl::OkStatus();
    });

template <typename T>
class CompactTrainingReverseCPU : public OpKernel {
 public:
  explicit CompactTrainingReverseCPU(OpKernelConstruction* c) : OpKernel(c) {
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
    auto offsets = ptr.flat<int64_t>();
    auto packed = targets.flat<uint32>();
    OP_REQUIRES(c, offsets(0) == 0 && offsets(rows) == edges,
                errors::InvalidArgument("Invalid compact row endpoints"));
    Tensor* spike_grad;
    OP_REQUIRES_OK(c, c->allocate_output(0, spikes.shape(), &spike_grad));
    Tensor* weight_grad;
    OP_REQUIRES_OK(c, c->forward_input_or_allocate_output({7}, 1, weights.shape(), &weight_grad));
    auto input = spikes.flat<T>();
    auto factors = basis.flat<T>();
    auto dcurrents = grad.flat<T>();
    auto values = weights.flat<float>();
    auto accumulated = weight_grad->flat<float>();
    if (weight_grad->flat<float>().data() != accumulator.flat<float>().data()) {
      auto previous = accumulator.flat<float>();
      for (int64_t e = 0; e < edges; ++e) accumulated(e) = previous(e);
    }
    std::vector<float> projected(batch * pairs);
    for (int64_t slot = 0; slot < batch; ++slot)
      for (int64_t target = 0; target < neurons_; ++target)
        for (int64_t type = 0; type < types; ++type) {
          float sum = 0.0f;
          for (int64_t receptor = 0; receptor < bases; ++receptor)
            sum += static_cast<float>(factors(type * bases + receptor)) *
                   static_cast<float>(dcurrents((slot * neurons_ + target) * bases + receptor));
          projected[slot * pairs + target * types + type] = sum;
        }
    const float factor = static_cast<float>(scale.scalar<T>()());
    auto output = spike_grad->flat<T>();
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t begin = offsets(row), end = offsets(row + 1);
      OP_REQUIRES(c, begin >= 0 && begin <= end && end <= edges,
                  errors::InvalidArgument("Invalid compact row offsets"));
      for (int64_t slot = 0; slot < batch; ++slot) {
        const float spike = static_cast<float>(input(slot * rows + row));
        float credit = 0.0f;
        for (int64_t edge = begin; edge < end; ++edge) {
          OP_REQUIRES(c, packed(edge) < static_cast<uint64_t>(pairs),
                      errors::InvalidArgument("Invalid compact target/type"));
          const float value = projected[slot * pairs + packed(edge)];
          credit += values(edge) * value;
          if (spike > 0.0f) accumulated(edge) += spike * value;
        }
        output(slot * rows + row) = static_cast<T>(credit * factor);
      }
    }
  }
 private:
  int64_t neurons_;
};

REGISTER_KERNEL_BUILDER(Name("CompactTrainingReverse").Device(DEVICE_CPU)
    .TypeConstraint<float>("T"), CompactTrainingReverseCPU<float>);
REGISTER_KERNEL_BUILDER(Name("CompactTrainingReverse").Device(DEVICE_CPU)
    .TypeConstraint<Eigen::half>("T"), CompactTrainingReverseCPU<Eigen::half>);


// -- resource-variable forms for training --------------------------------------------------
// Edge-sized FP32 masters and weight-gradient accumulators are read and written through their
// resource handles: no dense ReadVariableOp copy (masters may be copy-on-read after chunked
// optimizer gathers) and no loop-carried edge-sized tensor (TensorFlow does not keep those in
// place reliably). Writes copy first only if another tensor still shares the buffer.

REGISTER_OP("CompactTrainingCurrentsResource")
    .Input("spikes: T")
    .Input("row_ptr: int64")
    .Input("targets: uint32")
    .Input("weights: resource")
    .Input("basis: T")
    .Output("currents: T")
    .Attr("T: {float}")
    .Attr("n_neurons: int >= 1")
    .Attr("n_edges: int >= 0")
    .SetIsStateful()
    .SetShapeFn([](shape_inference::InferenceContext* c) {
      shape_inference::ShapeHandle spikes, basis;
      TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 2, &spikes));
      TF_RETURN_IF_ERROR(c->WithRank(c->input(4), 2, &basis));
      int64_t neurons;
      TF_RETURN_IF_ERROR(c->GetAttr("n_neurons", &neurons));
      shape_inference::DimensionHandle rows;
      TF_RETURN_IF_ERROR(c->Multiply(c->Dim(spikes, 0), neurons, &rows));
      c->set_output(0, c->Matrix(rows, c->Dim(basis, 1)));
      return absl::OkStatus();
    });

REGISTER_OP("CompactTrainingReverseResource")
    .Input("spikes: T")
    .Input("row_ptr: int64")
    .Input("targets: uint32")
    .Input("weights: resource")
    .Input("basis: T")
    .Input("current_grad: T")
    .Input("spike_gradient_scale: T")
    .Input("accumulator: resource")
    .Output("spike_grad: T")
    .Attr("T: {float}")
    .Attr("n_neurons: int >= 1")
    .Attr("n_edges: int >= 0")
    .Attr("accumulate: bool = true")
    .SetIsStateful()
    .SetShapeFn([](shape_inference::InferenceContext* c) {
      shape_inference::ShapeHandle spikes;
      TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 2, &spikes));
      c->set_output(0, spikes);
      return absl::OkStatus();
    });

// Sets the variable to n_edges FP32 zeros, allocating it once at that size.
REGISTER_OP("CompactResourceZero")
    .Input("accumulator: resource")
    .Attr("n_edges: int >= 0")
    .SetIsStateful()
    .SetShapeFn(shape_inference::NoOutputs);

// accumulator[rows[i]] += values[i] (rows need not be unique).
REGISTER_OP("CompactResourceScatterAdd")
    .Input("accumulator: resource")
    .Input("rows: int64")
    .Input("values: float")
    .Attr("n_edges: int >= 0")
    .SetIsStateful()
    .SetShapeFn(shape_inference::NoOutputs);

namespace compact_resource {

// Row offsets must start at 0, end at n_edges and never decrease.
absl::Status CheckOffsets(const Tensor& ptr, int64_t edges) {
  auto offsets = ptr.flat<int64_t>();
  const int64_t rows = ptr.NumElements() - 1;
  if (rows < 0 || offsets(0) != 0 || offsets(rows) != edges)
    return errors::InvalidArgument("Invalid compact row endpoints");
  for (int64_t row = 0; row < rows; ++row)
    if (offsets(row) > offsets(row + 1))
      return errors::InvalidArgument("Invalid compact row offsets");
  return absl::OkStatus();
}

absl::Status Lookup(OpKernelContext* c, int input, int64_t n, core::RefCountPtr<Var>* var) {
  TF_RETURN_IF_ERROR(LookupResource(c, HandleFromInput(c, input), var));
  if (!(*var)->is_initialized)
    return errors::FailedPrecondition("Compact variable is uninitialized.");
  const Tensor* t = (*var)->tensor();
  if (t->dtype() != DT_FLOAT || t->dims() != 1 || t->NumElements() != n)
    return errors::InvalidArgument("Compact variable must be a float vector of ", n,
                                   " elements, got ", t->DebugString());
  return absl::OkStatus();
}

}  // namespace compact_resource

class CompactTrainingCurrentsResourceCPU : public OpKernel {
 public:
  explicit CompactTrainingCurrentsResourceCPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_neurons", &neurons_));
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &spikes = c->input(0), &ptr = c->input(1), &targets = c->input(2), &basis = c->input(4);
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, compact_resource::Lookup(c, 3, edges_, &var));
    tf_shared_lock lock(*var->mu());
    const Tensor& weights = *var->tensor();
    OP_REQUIRES(c, spikes.dims() == 2 &&
        ptr.NumElements() == spikes.dim_size(1) + 1 && targets.NumElements() == edges_ &&
        basis.dims() == 2 && basis.dim_size(0) > 0,
        errors::InvalidArgument("Invalid compact training forward dimensions"));
    OP_REQUIRES_OK(c, compact_resource::CheckOffsets(ptr, edges_));
    const int64_t rows = spikes.dim_size(1), batch = spikes.dim_size(0),
                  types = basis.dim_size(0), bases = basis.dim_size(1);
    auto offsets = ptr.flat<int64_t>();
    auto packed = targets.flat<uint32>();
    auto values = weights.flat<float>();
    auto input = spikes.flat<float>();
    auto factors = basis.flat<float>();
    Tensor* out;
    OP_REQUIRES_OK(c, c->allocate_output(0, {batch * neurons_, bases}, &out));
    auto output = out->flat<float>();
    output.setZero();
    for (int64_t slot = 0; slot < batch; ++slot)
      for (int64_t row = 0; row < rows; ++row) {
        const float spike = input(slot * rows + row);
        if (spike == 0.0f) continue;
        for (int64_t edge = offsets(row); edge < offsets(row + 1); ++edge) {
          OP_REQUIRES(c, packed(edge) < static_cast<uint64_t>(neurons_ * types),
                      errors::InvalidArgument("Invalid compact target/type"));
          const int64_t target = packed(edge) / types, type = packed(edge) % types;
          for (int64_t r = 0; r < bases; ++r)
            output((slot * neurons_ + target) * bases + r) += spike * values(edge) * factors(type * bases + r);
        }
      }
  }
 private:
  int64_t neurons_, edges_;
};

class CompactTrainingReverseResourceCPU : public OpKernel {
 public:
  explicit CompactTrainingReverseResourceCPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_neurons", &neurons_));
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
    OP_REQUIRES_OK(c, c->GetAttr("accumulate", &accumulate_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &spikes = c->input(0), &ptr = c->input(1), &targets = c->input(2),
                 &basis = c->input(4), &grad = c->input(5), &scale = c->input(6);
    core::RefCountPtr<Var> weights_var, acc_var;
    OP_REQUIRES_OK(c, compact_resource::Lookup(c, 3, edges_, &weights_var));
    if (accumulate_) OP_REQUIRES_OK(c, compact_resource::Lookup(c, 7, edges_, &acc_var));
    OP_REQUIRES(c, !accumulate_ || acc_var.get() != weights_var.get(),
                errors::InvalidArgument("The accumulator must differ from the weights"));
    tf_shared_lock weights_lock(*weights_var->mu());
    std::unique_ptr<mutex_lock> acc_lock;
    float* accumulated = nullptr;
    if (accumulate_) {
      acc_lock.reset(new (mutex_lock)(*acc_var->mu()));
      Tensor* t = acc_var->tensor();
      if (!t->RefCountIsOne()) {
        Tensor copy;
        OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, t->shape(), &copy));
        copy.flat<float>() = t->flat<float>();
        *t = copy;
      }
      accumulated = t->flat<float>().data();
    }
    OP_REQUIRES(c, spikes.dims() == 2 &&
        ptr.NumElements() == spikes.dim_size(1) + 1 && targets.NumElements() == edges_ &&
        basis.dims() == 2 && basis.dim_size(0) > 0 && grad.dims() == 2 &&
        grad.dim_size(0) == spikes.dim_size(0) * neurons_ && grad.dim_size(1) == basis.dim_size(1) &&
        scale.dims() == 0,
        errors::InvalidArgument("Invalid compact training reverse dimensions"));
    OP_REQUIRES_OK(c, compact_resource::CheckOffsets(ptr, edges_));
    const int64_t rows = spikes.dim_size(1), batch = spikes.dim_size(0),
                  types = basis.dim_size(0), bases = basis.dim_size(1), pairs = neurons_ * types;
    auto offsets = ptr.flat<int64_t>();
    auto packed = targets.flat<uint32>();
    auto values = weights_var->tensor()->flat<float>();
    auto input = spikes.flat<float>();
    auto factors = basis.flat<float>();
    auto dcurrents = grad.flat<float>();
    std::vector<float> projected(batch * pairs);
    for (int64_t slot = 0; slot < batch; ++slot)
      for (int64_t pair = 0; pair < pairs; ++pair) {
        const int64_t target = pair / types, type = pair % types;
        float sum = 0.0f;
        for (int64_t r = 0; r < bases; ++r)
          sum += factors(type * bases + r) * dcurrents((slot * neurons_ + target) * bases + r);
        projected[slot * pairs + pair] = sum;
      }
    Tensor* spike_grad;
    OP_REQUIRES_OK(c, c->allocate_output(0, spikes.shape(), &spike_grad));
    auto output = spike_grad->flat<float>();
    const float factor = scale.scalar<float>()();
    for (int64_t row = 0; row < rows; ++row)
      for (int64_t slot = 0; slot < batch; ++slot) {
        const float spike = input(slot * rows + row);
        float credit = 0.0f;
        for (int64_t edge = offsets(row); edge < offsets(row + 1); ++edge) {
          OP_REQUIRES(c, packed(edge) < static_cast<uint64_t>(pairs),
                      errors::InvalidArgument("Invalid compact target/type"));
          const float value = projected[slot * pairs + packed(edge)];
          credit += values(edge) * value;
          if (accumulate_ && spike > 0.0f) accumulated[edge] += spike * value;
        }
        output(slot * rows + row) = credit * factor;
      }
  }
 private:
  int64_t neurons_, edges_;
  bool accumulate_;
};

class CompactResourceZeroCPU : public OpKernel {
 public:
  explicit CompactResourceZeroCPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, LookupResource(c, HandleFromInput(c, 0), &var));
    mutex_lock lock(*var->mu());
    Tensor* t = var->tensor();
    if (!var->is_initialized || t->dtype() != DT_FLOAT || t->NumElements() != edges_ || !t->RefCountIsOne()) {
      Tensor fresh;
      OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, TensorShape({edges_}), &fresh));
      *t = fresh;
      var->is_initialized = true;
    }
    t->flat<float>().setZero();
  }
 private:
  int64_t edges_;
};

class CompactResourceScatterAddCPU : public OpKernel {
 public:
  explicit CompactResourceScatterAddCPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &rows = c->input(1), &values = c->input(2);
    OP_REQUIRES(c, rows.dims() == 1 && values.dims() == 1 && rows.NumElements() == values.NumElements(),
                errors::InvalidArgument("rows and values must be vectors of equal length"));
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, compact_resource::Lookup(c, 0, edges_, &var));
    mutex_lock lock(*var->mu());
    Tensor* t = var->tensor();
    if (!t->RefCountIsOne()) {
      Tensor copy;
      OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, t->shape(), &copy));
      copy.flat<float>() = t->flat<float>();
      *t = copy;
    }
    auto target = t->flat<float>();
    auto r = rows.flat<int64_t>();
    auto v = values.flat<float>();
    for (int64_t i = 0; i < r.size(); ++i) {
      OP_REQUIRES(c, r(i) >= 0 && r(i) < edges_, errors::InvalidArgument("Scatter row out of range"));
      target(r(i)) += v(i);
    }
  }
 private:
  int64_t edges_;
};

REGISTER_KERNEL_BUILDER(Name("CompactTrainingCurrentsResource").Device(DEVICE_CPU)
    .TypeConstraint<float>("T"), CompactTrainingCurrentsResourceCPU);
REGISTER_KERNEL_BUILDER(Name("CompactTrainingReverseResource").Device(DEVICE_CPU)
    .TypeConstraint<float>("T"), CompactTrainingReverseResourceCPU);
REGISTER_KERNEL_BUILDER(Name("CompactResourceZero").Device(DEVICE_CPU), CompactResourceZeroCPU);
REGISTER_KERNEL_BUILDER(Name("CompactResourceScatterAdd").Device(DEVICE_CPU), CompactResourceScatterAddCPU);


// values[i] = variable[indices[i]] read through the handle, without switching the variable to
// copy-on-read (ResourceGather does, after which every dense read copies the whole variable).
REGISTER_OP("CompactResourceGather")
    .Input("variable: resource")
    .Input("indices: int64")
    .Output("values: float")
    .Attr("n_edges: int >= 0")
    .SetIsStateful()
    .SetShapeFn([](shape_inference::InferenceContext* c) {
      c->set_output(0, c->input(1));
      return absl::OkStatus();
    });

class CompactResourceGatherCPU : public OpKernel {
 public:
  explicit CompactResourceGatherCPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor& indices = c->input(1);
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, compact_resource::Lookup(c, 0, edges_, &var));
    tf_shared_lock lock(*var->mu());
    auto source = var->tensor()->flat<float>();
    Tensor* out;
    OP_REQUIRES_OK(c, c->allocate_output(0, indices.shape(), &out));
    auto index = indices.flat<int64_t>();
    auto values = out->flat<float>();
    for (int64_t i = 0; i < index.size(); ++i) {
      OP_REQUIRES(c, index(i) >= 0 && index(i) < edges_, errors::InvalidArgument("Gather index out of range"));
      values(i) = source(index(i));
    }
  }
 private:
  int64_t edges_;
};

REGISTER_KERNEL_BUILDER(Name("CompactResourceGather").Device(DEVICE_CPU), CompactResourceGatherCPU);


// variable[start:start + n] = values through the handle, without switching the variable to
// copy-on-read (ResourceStridedSliceAssign does). Copies first only if a tensor shares the buffer.
REGISTER_OP("CompactResourceAssignSlice")
    .Input("variable: resource")
    .Input("start: int64")
    .Input("values: float")
    .Attr("n_edges: int >= 0")
    .SetIsStateful()
    .SetShapeFn(shape_inference::NoOutputs);

class CompactResourceAssignSliceCPU : public OpKernel {
 public:
  explicit CompactResourceAssignSliceCPU(OpKernelConstruction* c) : OpKernel(c) {
    OP_REQUIRES_OK(c, c->GetAttr("n_edges", &edges_));
  }
  void Compute(OpKernelContext* c) override {
    const Tensor &start_tensor = c->input(1), &values = c->input(2);
    OP_REQUIRES(c, start_tensor.dims() == 0 && values.dims() == 1,
                errors::InvalidArgument("start must be a scalar and values a vector"));
    const int64_t start = start_tensor.scalar<int64_t>()(), count = values.NumElements();
    OP_REQUIRES(c, start >= 0 && start + count <= edges_, errors::InvalidArgument("Slice out of range"));
    core::RefCountPtr<Var> var;
    OP_REQUIRES_OK(c, compact_resource::Lookup(c, 0, edges_, &var));
    mutex_lock lock(*var->mu());
    Tensor* t = var->tensor();
    if (!t->RefCountIsOne()) {
      Tensor copy;
      OP_REQUIRES_OK(c, c->allocate_temp(DT_FLOAT, t->shape(), &copy));
      copy.flat<float>() = t->flat<float>();
      *t = copy;
    }
    std::copy_n(values.flat<float>().data(), count, t->flat<float>().data() + start);
  }
 private:
  int64_t edges_;
};

REGISTER_KERNEL_BUILDER(Name("CompactResourceAssignSlice").Device(DEVICE_CPU), CompactResourceAssignSliceCPU);
