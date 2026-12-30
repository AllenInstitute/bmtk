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

Twelve-area cortex subset (458,177 neurons, 155,835,964 recurrent edges), FP32, 1500
steps: three updates and validation equal the packaged four-rank neuron-partitioned
reference within 1e-7 relative, and the streamed SONATA export equals the DataFrame
export. Seconds per update and TensorFlow peak GiB of the compact recipe above, the
standard layout, and the standard layout with ``record_offload`` (which it needs from
batch 8 on a 32 GB V100):

.. list-table::
   :header-rows: 1

   * - GPU, batch
     - Standard
     - Standard + record offload
     - Compact
   * - V100, 1
     - 10.4 s, 12.2 GiB
     -
     - 12.2 s, 2.7 GiB
   * - V100, 8
     - out of memory
     - 41.6 s, 11.1 GiB
     - 48.3 s, 5.9 GiB
   * - V100, 16
     - out of memory
     - 71.3 s, 13.8 GiB
     - 77.1 s, 9.2 GiB
   * - V100, 32
     - out of memory
     - 161.4 s, 20.6 GiB
     - 135.3 s, 15.9 GiB
   * - H200, 1
     - 7.0 s, 12.2 GiB
     -
     - 10.0 s, 2.7 GiB
   * - H200, 32
     - 31.0 s, 111.8 GiB
     - 31.5 s, 20.4 GiB
     - 36.3 s, 15.9 GiB

Host memory during training is about 20 GiB at batch 1 and 115 GiB at batch 32 with
record offload (offloaded records are host memory). The standard layout's validation
materializes ``[time, batch, neurons]`` outputs and runs out of device memory from batch
4 on a V100 and at batch 32 on an H200; compact validation streams its statistics.

Whole cortex (9,319,178 neurons, 8,492,400,799 recurrent and 93,191,780 background
edges), FP32, batch 1, 1500 steps, one H200 NVL, one process: setup 1.35-1.4 h (64 CPU
threads), updates 204-248 s, validation 24 s, epoch-end weight snapshot 5 min,
TensorFlow peak 110.1 GiB (fixed 138000 MiB pool), host peak 1.09-1.11 TiB. For comparison, a four-H200 neuron-partitioned run of the same network
took about 146 s per update.

Setup sorts, deduplicates and permutes edge-sized host arrays with up to 64 threads
(the process's CPU affinity, e.g. the Slurm allocation); request CPUs accordingly. A
build close to the job's memory limit also pays for the file cache of the edge files,
which Slurm counts against the limit; the loader drops the cached pages of each large
edge file after reading it.

Compact training trades speed for memory: its forward pass walks each spiking row
with whole warps (rows longer than 1024 edges are split across warps) and adds into
global (target, synapse type) sums, instead of the standard layout's routed
shared-memory sweep, whose per-edge routing tables it does not store. Its reverse pass
gathers each edge's credit from a pair-major table, with lanes sharing an edge above
batch 4. Prefer the standard layout, or neuron partitioning across GPUs, whenever
the network fits.

The compact forward is not bitwise deterministic: float atomic additions into the
per-target sums run in a varying order, and a recurrent spiking network amplifies the
rounding differences. Three whole-cortex 1500-step forwards from identical state and
noise differed by 0.3-0.5% in total spikes, so compare compact runs statistically
rather than by exact replay.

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
