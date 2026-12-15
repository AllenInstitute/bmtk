Memory-efficient single-process training
========================================

Networks with billions of recurrent edges exceed one GPU in the standard training
layout, which keeps several edge-sized tables on the device (about 40 bytes per
edge in FP32 for the CSR masters, routing metadata, gradients and optimizer
slots). The compact training layout keeps only what each time step reads on the
device - 12 bytes per edge - so a much larger network trains in one process on one
GPU, without neuron partitioning. It is an explicit, experimental opt-in: automatic
acceleration never selects it, and existing configurations are unchanged.

Merge this optional fragment into a complete FP32 training configuration:

.. code-block:: json

   {
     "rnn_cell_params": {
       "recurrent_layout": "compact"
     },
     "training": {
       "optimizer": {"name": "chunked_adam", "host_slots": true},
       "record_offload": ["voltage", "history"],
       "require_route": "direct"
     }
   }

Remove explicit standard-route ``use_*`` options (``use_combined_current_sweep``,
``use_adaptive_routing``, ``use_uint8_synapse_types`` and the other recurrent
projection accelerators): compact training replaces them and raises if one is
explicitly requested. Keep ``acceleration_profile`` automatic; the neuron-state
operators keep their automatic resolution.

Layout and storage
------------------

Recurrent and named-input edges are stored as delayed-source rows
(``source + (delay - 1) * width``), as compact frozen inference stores them
(:doc:`dpointnet_compact_inference`):

* int64 row offsets, one per delayed-source row;
* one packed ``uint32`` per edge, ``target * n_synapse_types + synapse_type``;
* the FP32 master weights, in the same row order (they are the trained variables);
* one FP32 weight-gradient variable per trainable population.

The row-order to canonical-order permutation lives in host memory and serves
checkpoints, SONATA export and loss indices exactly as for CSR-ordered masters
(:doc:`dpointnet_csr_masters`). Adam moments (``host_slots``), Dale sign conditions,
EMD regularizer tables and the canonical endpoint indices are host variables.
With ``record_offload`` the per-step voltage and spike-history records go to pinned
host memory.

Training runs only through the direct recorded adjoint. Per step, the forward reads
the delayed source rows that spiked; the reverse returns dense source credit (silent
sources included) for every row and adds the weight gradient in place into the
gradient variable. The ``EMDWeightRegularization`` loss (``sort_strategy="per_group"``)
is computed one group at a time on the device from its host tables and adds its
gradient into the same variable, so device memory holds one group's temporaries
rather than several edge-sized arrays. Validation uses the streamed statistics of
the training route instead of the dense ``[batch, time, neurons]`` extractor, and
the trained-weight SONATA export is written in bounded chunks.

Eligibility
-----------

``recurrent_layout="compact"`` requires the built-in ``GLIF3Cell``, NEST dynamics
with hard reset, FP32 compute and master variables, ``temporal_gradient_precision=
"compute"``, individually trainable recurrent weights, one replica and the native
operators of a current build (the compact library must provide the training
operators). Mixed precision, multiple replicas, neuron partitioning, recurrent STP,
the tape-driven recorded adjoint and segmented or dense BPTT are not supported and
raise. Named inputs must be spike or count inputs; a continuous current projection
(``input_type="current"``) raises. Target/synapse-type packing must fit ``uint32``.
``chunked_adam`` with ``host_slots`` keeps one host copy of the moments and raises
under more than one replica.

All ``training_approach`` modes are supported. Each evaluation adds the in-place
gradients of exactly the weight losses its objective sums: in ``series`` and
``series_accumulate`` a parameter group's EMD reaches only that group's update. An
objective of weight losses alone, which never runs the rollout's reverse, still
receives their gradients.

Device memory
-------------

For networks near the device capacity, give TensorFlow a fixed logical-device
memory limit before ``RNN.from_config`` (BMTK keeps an explicit logical-device
configuration instead of enabling memory growth). With memory growth the allocator
reserves memory in doubling regions; at whole-cortex scale it reserved 132.6 GiB for
67 GiB of live tensors and could not place a further edge-sized array.

.. code-block:: python

   import tensorflow as tf

   for gpu in tf.config.list_physical_devices("GPU"):
       tf.config.set_logical_device_configuration(
           gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=138000)])  # MiB

Measured results
----------------

Twelve-area cortex subset (458,177 neurons, 155,835,964 recurrent edges), FP32,
batch 1, 1500 steps, one V100-SXM2-32GB: three updates and validation equal the
packaged four-rank neuron-partitioned reference within 1e-7 relative; the
streamed SONATA export is identical to the DataFrame export. On one V100 the
standard layout takes 10.4 s per update with a 12.2 GiB TensorFlow peak and the
compact recipe above 12.2 s with a 2.7 GiB peak: about 1.2x slower for 4.5x less GPU
memory. With device Adam slots and no record offload, as in the standard run, the
compact layout takes 11.5 s with a 6.7 GiB peak. Most of a compact update is the
reverse pass over every edge (7.7 s of GPU time, against 7.1 s for the standard credit
and weight-gradient kernels); the forward currents take 0.5 s (0.2 s standard).

Whole cortex (9,319,178 neurons, 8,492,400,799 recurrent and 93,191,780 background
edges), same recipe, one H200 NVL, one process: setup 5.0 h, updates 365-411 s,
TensorFlow peak 109.9 GiB (fixed 138000 MiB pool), host peak 1.18 TiB, SONATA export
of all edges 69 min. For comparison, a four-H200 neuron-partitioned run of the same
network took about 146 s per update.

Compact training trades speed for memory: its forward pass walks each spiking row
with whole warps (rows longer than 1024 edges are split across warps) and adds into
global (target, synapse type) sums, instead of the standard layout's routed
shared-memory sweep, whose per-edge routing tables it does not store. Prefer the standard layout, or neuron partitioning across GPUs, whenever
the network fits.

Implementation notes
--------------------

Edge-sized FP32 masters and gradients are read and written through their resource
handles (``CompactTrainingCurrentsResource``, ``CompactTrainingReverseResource``,
``CompactResourceGather``, ``CompactResourceAssignSlice``, ``CompactResourceScatterAdd``,
``CompactResourceZero``). ``ResourceGather`` and ``ResourceStridedSliceAssign`` switch a
variable to copy-on-read, after which every dense read - including the read
``tf.custom_gradient`` makes of the variables it differentiates - copies the whole
variable; and TensorFlow does not reliably update a loop-carried edge-sized tensor in
place. ``ChunkedAdam(host_slots=True)`` creates its host slots with a variable creator
that bypasses the distribution strategy, whose creator otherwise places variables on
the replica device regardless of device scopes.
