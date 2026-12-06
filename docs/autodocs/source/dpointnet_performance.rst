DPointNet performance and GPU setup
===================================

Start with a working example in :doc:`dpointnet_guide`. Performance depends on
network size, activity, batch, precision, inputs and outputs; there is no
universal speedup or memory requirement.

For execution across multiple GPUs, see :doc:`dpointnet_multi_gpu`.
That section covers sample splitting, batch semantics, launch and ownership;
the setup and acceleration guidance below applies to each GPU.
MPI is the recommended opt-in starting point for the qualified multi-GPU
workload; the manual also documents single-process MirroredStrategy as an
opt-in alternative. This is a workload-specific recommendation, not a
runtime-default change or universal transport-performance ranking.

For automatic memory-efficient execution of frozen inference-only configurations,
see :doc:`dpointnet_compact_inference`. Training retains its standard layout unless
``rnn_cell_params.recurrent_layout`` is explicitly ``"compact"``
(:doc:`dpointnet_compact_training`), which trains networks too large for the standard
layout in one process on one GPU.

Use automatic acceleration
--------------------------

For ordinary use, leave ``rnn_cell_params.acceleration_profile`` omitted
or set it to ``"auto"``. The resolver selects compatible paths based on the
GPU, loaded operators, precision, batch and network structure.
It does not change your dynamics or lower precision to fit memory.

Do not combine ``"auto"`` with explicit ``use_*`` options inherited from
older configurations: an explicit value overrides the policy, and a stale
``false`` (or a ``true`` that no longer applies) is the usual way a run ends up
on a slower path. The resolver records such overrides in
``acceleration_report["explicit_deviations"]`` and emits a ``UserWarning``
naming every explicit option that differs from the automatic choice. Keep an
explicit option only as a deliberate, documented override;
``bmtk.simulator.dpointnet.migration.preserve_previous_defaults(config,
execution_policy="current")`` strips inherited execution flags from an old
configuration. The TrainingEngine's ``stream_spike_statistics`` and
``recorded_adjoint`` likewise default to ``"auto"`` (see the training page);
configurations that need historical execution should not select ``"auto"``.

After building a model, inspect its choices:

.. code-block:: python

   rnn.build()
   print(rnn.precision_report)
   print(rnn.acceleration_report)
   print(rnn.acceleration_report["effective"])
   print(rnn.acceleration_report["optimization_audit"])
   print(rnn.connectivity_report)

These reports explain requested/resolved settings; they do not prove that
every topology-specific kernel executed. Without compatible custom operators,
automatic selection retains supported TensorFlow paths. Explicit unsupported
kernel requests raise rather than silently switching implementations.

Automatic requests and compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With an omitted or ``"auto"`` profile, omitting a profile-managed execution
option and setting that option to ``"auto"`` mean the **same current policy**.
Explicit Boolean ``true`` and ``false`` remain
overrides, including strict validation of unsupported ``true`` requests.
This does not apply to scientific settings or opt-in options outside the
profile, such as device Poisson generation.

In particular, ``use_pair_projection="auto"`` now inherits the current
profile policy at every known positive batch, just like omission; it no longer
silently retains a batch-32-only heuristic under the automatic profile.
For a compatible legacy FP16 model at batch 5 with four bases, trainable
per-edge recurrence and the enclosing direct-CSR/direct-state-loop gradient
boundary, pairing can therefore admit fused recurrent accumulation and
Javier recurrent VJP. NEST-only joint projection, CSR masters and dependent
uint8/adaptive routing do **not** become eligible by changing this option.
Do not change dynamics, reset, batch, losses or precision to clear an audit.

For a new compatibility run that deliberately needs historical constructor
heuristics, use the explicitly named ``acceleration_profile="compatibility_v1"``.
This disables profile expansion: omitted options retain constructor defaults,
and a per-option pair ``"auto"`` keeps the historical batch32/four-basis rule.
It is not a frozen package revision or a pin of every numerical default.
Existing ``acceleration_profile=null`` retains the same behavior; supplying
per-option ``"auto"`` with null emits a ``FutureWarning`` directing users to
the named compatibility policy or current auto policy.
Never rewrite an immutable experiment capsule to migrate it.

Reading the final preflight audit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``resolve_acceleration_options`` returns a **resolver-stage** policy report,
not the final cell dispatch. After successful model construction,
``rnn.acceleration_report`` (also ``rnn.cell.acceleration_report``) is the
authoritative **cell-stage** selection report, including compatibility/null
profiles that previously returned no report:

* ``requested`` retains the supplied values. ``resolver_selected`` retains
  a snapshot taken before constructor/connectivity fallbacks for comparison.
* ``selected`` contains final cell/connectivity choices, not unresolved
  ``"auto"`` strings. Packed backward is checked against the same static
  dtype/batch/pair/index predicates used by the native wrapper.
  ``input_paths`` identifies fixed-four forward and packed backward separately
  for each named input; a cell-wide Boolean means at least one input qualifies.
* Each ``effective`` entry records ``requested``, ``supplied``, ``provenance``,
  ``resolved``, ``current_policy``, ``predicates`` and ``blocked_by``.
  Dependency entries include the parent's resolved choice and provenance.
  ``policy_predicates`` records independent eligibility checks, including
  optional metadata that removing the override would build; for named inputs,
  the recommendation requires at least one eligible source, not every source.
  Provenance distinguishes profile selection, explicit automatic requests,
  Boolean overrides, historical automatic compatibility overrides and
  constructor defaults.
* ``optimization_audit`` separates avoidable execution overrides from
  scientific incompatibilities (for example legacy dynamics versus a
  NEST-only joint sweep) and hardware/connectivity/dependency exclusions.
  At batch 5, compatibility pairing reports OFF, names the historical
  batch32/four-basis restriction, identifies the blocked accumulator/VJP
  dependency and points to the current-policy alternative.
* Some choices depend on the actual rollout. Prepared CPU Poisson is reported
  as the named path ``"rollout_dependent"``, not as an enabled kernel.
  After a call, ``rollout_selected`` records the last traced direct/Keras/
  FP32-adjoint path and prepared-Poisson admission. For reused graphs, this
  describes trace-time admission, not an execution counter or profiling result.

Cell selection is still not proof that every selected branch executed:
coefficient identity is live, source traversals vary with topology, the
recurrent carrier supersedes ordinary packed backward when used, and a caller
can choose a different enclosing loop. Use a native trace for execution proof.
``current_policy`` is an eligibility recommendation with the other supplied
dependencies retained, not a measured fastest configuration or a speedup claim.
It ignores the option's own Boolean override, but includes final topology
eligibility evaluated independently of whether optional metadata was built.
An override is only called avoidable when removing it actually admits the path;
empty/incompatible recurrence or a non-four-edge input remains an exclusion.

Automatic state selection checks optional event-gradient, history, voltage-penalty
and type-indexed entry points individually, retaining compatible fallbacks when
a loaded library lacks them. Explicit fused NEST state requests on Pascal also
require the rebuilt occupancy-aware launch capability; disabling automatic
selection does not bypass this safety check.

Do not copy a long list of flags from a different GPU or benchmark.
For Pascal hardware, read :doc:`dpointnet_pascal` before adopting a model.
A visible NVIDIA GPU alone does not establish compatibility with every
TensorFlow or DPointNet execution route.

Projection and loss improvements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The optimized implementation reduces redundant work without changing canonical
weights, the optimizer, Poisson counts, configured dynamics or temporal-gradient
precision:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Improvement
     - What it avoids
   * - Shared immutable basis rows
     - Repeated backward projection for byte-identical effective coefficient
       rows. Edge weights and trainable physiological parameters are not shared.
   * - Warp-tiled event gradients
     - Redundant sparse weight-gradient work while retaining dense credit for
       silent sources and canonical per-edge gradients.
   * - Joint recurrent/input projection
     - Separate output buffers and launches for compatible spike sources.
       Routing metadata is cached; live weights are still read for every rollout.
   * - Compact input replay
     - Uploading FP32 inputs only to cast them to the model input dtype.
       Input producers retain count-valued Poisson events.
   * - Host canonical metadata
     - Keeping redundant canonical index/type tables on the GPU alongside native
       routing. Canonical resources and checkpoint identity are retained.
   * - Compiled firing-rate counts
     - Materializing full-sequence FP32 cast/broadcast intermediates for a rate
       objective. Only count reduction and its derivative use XLA.
   * - Compact grouped EMD indexing
     - Edge-sized host round trips during grouped weight regularization.
       Group membership, stable tie credit and the signed-int32 checkpoint schema
       are preserved.

For the standard high-level GLIF cell on one GPU, automatic joint projection
requires a compute capability targeted by the fat binaries (SM61, 70, 75, 80, 86,
89 or 90) whose SASS the loaded library carries, NEST dynamics,
compute-precision temporal gradients, FP16 or FP32 compute with FP32 masters,
four bases, a batch of 1 to 32, nonempty recurrence and one to seven supported
spike-input populations. It also checks the loaded native ABI. Batches above 32
keep the previous routes without error. Without adaptive routing (always the case
automatically below batch 8), batch 1 selects 256-target tiles and larger batches 2048. A conservative 512-MiB routing-table
budget can retain 2048 or the ordinary projection instead.
The bound uses the network's maximum recurrent delay when ``max_delay`` is
``None`` or nonpositive, and accounts for each external input population's own
maximum delay independently of the recurrent cap.
These are workload-based choices, not online autotuning or a universal fastest
kernel. Other architectures/shapes retain existing compatible automatic routes.
Custom/STP cells, declared data parallelism and FP32 temporal replay do not
automatically opt into this new projection.

Joint projection accumulates sources together in FP32 and rounds once to the
compute dtype. Ordinary projection rounds each source separately before adding.
This intentional floating-point reassociation can change spikes and later
training trajectories, including in full FP32; it is not bitwise trajectory or
convergence equivalence. To retain separate projection, set:

.. code-block:: json

   {
     "rnn_cell_params": {
       "acceleration_profile": "auto",
       "use_combined_current_sweep": false
     }
   }

Inside an admitted joint sweep, automatic selection also chooses how each
source's edges are traversed, when the loaded native library has the
corresponding capability. These are scheduling choices over the same FP32
tile accumulation and single rounding; per-source gradients, live weights,
delays and Poisson counts are unchanged, although the order of atomic
additions can differ.

* ``use_cooperative_row_projection``: known target-unique sources with fewer
  than 512 edges per delay-expanded row (the recurrent history) are packed
  eight rows at a time into register-only warp work.
* ``use_fanout_row_projection``: sources with at least 512 edges per row (the
  LGN) are compacted to the rows that have edges in the block's target tile and
  walked as one concatenated edge stream, with equal-target runs reduced
  inside each warp before the shared addition.
* ``use_target_gather_projection``: sources with at most 16 incoming edges per
  target (the background input) are gathered target-major by one thread per
  target, without atomics or row lookups.

Explicit ``false`` keeps the original traversal for that source class; explicit
``true`` on an older native library raises. The automatic policy also prepares
exact per-step CPU Poisson counts once per rollout (``use_prepared_cpu_poisson``)
for the direct NEST compute-temporal loop on a single replica, when the declared
batch, rollout length and internal Poisson widths fit a 64 MiB count table.
The counts are the same draws as the per-step sampler; outside that route the
layer keeps the per-step sampler. Explicit ``true`` raises where the route is
unavailable and keeps the 64 MiB runtime budget.

CSR-ordered masters, uint8 types and adaptive routing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Inside an automatically admitted joint sweep, three further options default to
automatic selection. Each falls back silently to the previous path, with the unmet
prerequisites recorded in ``acceleration_report["reasons"]``; explicit ``true``
raises when unsupported and explicit ``false`` restores the previous path.

* ``use_csr_master_weights``: the recurrent and every named-input FP32 master
  variable is stored in stable CSR (source-major) edge order, and native forward
  and backward kernels read it directly as FP32. The separate FP16 and CSR compute
  shadows are removed, so no refresh or reordering happens after updates. Routing
  metadata, endpoint indices and type IDs are prepared on the host in the same
  order; one read-only ``uint32`` CSR-to-canonical map (``uint64`` above
  :math:`2^{32}` edges) is kept on the host and device canonical edge IDs are
  omitted. Requires NEST dynamics, compute temporal gradients, per-edge trainable
  recurrent weights, a single replica, a BPTT learning rule (set before the model
  is built) and the rebuilt native library.
* ``use_uint8_synapse_types``: per-edge synapse types become a byte tail of the
  same metadata resource when every type ID is in 0..255. IDs outside that range
  keep wide types; explicit ``true`` then raises instead of narrowing.
* ``use_adaptive_routing``: the joint forward sweep walks compressed per-row
  segments of nonempty target tiles (64-bit tile masks up to 64 tiles), compacts
  active rows on the device and chooses a wide or quarter-width narrow tile at
  every launch from the measured kernel occupancy and multiprocessor count.
  Sources with repeated targets use block rounds with equal-target aggregation,
  target-unique short rows use warp batches and low in-degree sources keep the
  target-major gather. Automatic selection requires a batch of at least 8
  (``acceleration.ADAPTIVE_ROUTING_MIN_BATCH``): in matched full-V1 firing-rate-loss
  training arms on an RTX 3090 (20-sample medians), adaptive routing was 5.4% slower
  at batch 1 (0.4304 vs 0.4085 s per update, also with a 256 wide tile) and 1.6%,
  2.3% and 2.3% faster at batches 8, 16 and 32. Batches 2 to 7 were not measured
  and keep the dense route (256-target tiles at batch 1 within the routing budget,
  otherwise 2048); explicit
  ``true`` is honored at any admitted batch. With adaptive routing the wide tile
  is 2048. Per-edge arithmetic and the single FP32 tile rounding are unchanged;
  atomic order is not bitwise reproducible. Backward kernels keep their existing
  routing.

Implementation details are in :doc:`dpointnet_csr_masters` and
:doc:`dpointnet_adaptive_routing`. Inspect ``acceleration_report["csr_master_weights"]``,
``["csr_uint8_types"]``, ``["adaptive_routing"]``, ``["adaptive_routing_plan"]``,
``["routing_geometry"]`` and ``["launch_geometry"]``; after a warm execution,
``rnn.cell.adaptive_routing_report()`` returns the native routing-table census per
source (built tables, tile shapes and bytes). These describe selection and
allocation, not proof that every kernel executed.

Recurrent backward row schedule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The FP16 Javier-derived recurrent backward computes each source row's spike
cotangent in one warp, gathering one projected ``(target, type)`` line per edge,
and runs 32 rows (warps) per block on GPUs with 1536 threads per SM (RTX 3090,
L40S) and 24 where an SM holds 2048 threads (A100), so that consecutive rows
share an SM and its L1 without halving occupancy. ``rnn_cell_params.use_locality_row_schedule`` additionally reorders the rows:
presynaptic class (identical sets of outgoing synapse types) first, then a
Hilbert curve over the neurons' ``x``/``z`` positions when the network provides
them, or else over a two-dimensional spectral embedding of the connectivity
(a truncated SVD computed once at build). Neighbouring rows then share many
targets, so their gathers hit cached lines. A schedule only reassigns rows to
warps: spike cotangents and weight gradients are bitwise those of the natural
order, and it does not change checkpoints or the operator used without it.

Under the automatic profile the option resolves to ``"auto"`` when CSR masters,
the Javier-derived backward and the rebuilt
``DpointnetCsrSpikeGradAccumulateCsrMasterScheduled`` operator are present; the
cell then builds a schedule when the projected operand (pairs x slice x 2 bytes)
exceeds the GPU's L2 cache, as for the 203k-neuron network on an RTX 3090, A100
or L40S. Explicit ``true``/``false`` are honored; ``true`` raises when the
prerequisites are missing. The cell logs ``DPointNet recurrent backward row
schedule: ...`` naming the order in use and its basis, stores it as
``cell.recurrent_row_schedule``, and records it in
``acceleration_report["reasons"]["use_locality_row_schedule"]``.

On the 203k-neuron CSR on an RTX 3090 the standalone kernel took, per step, at
batch 64: 8.24 ms in natural order with 4 rows per block, 7.19 ms with 32 rows per
block and 5.88 ms with the positional schedule (6.05 ms with the spectral
embedding); at batch 32: 5.95, 5.33 and 3.75 ms (3.80 ms spectral). On an A100
(40 MiB L2) at batch 64: 4.74 ms natural with 4 rows, 4.11 ms with 24 rows and
3.99 ms scheduled (32 rows: 4.93 ms); on an L40S (96 MiB L2) at batch 64: 3.46,
2.97 (32 rows) and 2.56 ms. Outputs were bitwise equal.
Benchmark full accepted updates on the intended workload before quoting an
end-to-end speedup.

Scalar named-input projection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``rnn_cell_params.use_scalar_input_projection`` requires the adaptive
joint sweep, CSR masters, uint8 types and rebuilt operators advertising
``scalar_source`` and ``scalar_target_types``. Under the automatic profile it
resolves to ``"auto"`` whenever adaptive routing is admitted (batch 8 or more)
and the capability is present: the cell then enables it at build for the
largest nonempty named input with one synapse type per postsynaptic neuron and
otherwise keeps the ordinary projection, recording the reason in
``acceleration_report["reasons"]``. Explicit ``true``/``false`` are honored.

The cell checks canonical input topology and selects the largest nonempty named
input whose incoming edges have one synapse type per postsynaptic neuron.
Different neurons may use different types; duplicate edges and nonbinary
Poisson counts are retained. An explicit ``true`` without an eligible input
raises instead of silently falling back. Recurrent projection is not scalarized.

The selected source runs first using block rounds, sums scalar weighted events,
then expands the target's four basis coefficients once. Other sources retain
their usual traversal. The GPU validates the per-target type map against live
CSR metadata at initialization; subsequent topology mutation remains prohibited.
Source/weight VJPs, silent-source credit, canonical checkpoint order and separate
trainable named inputs are unchanged.

This changes FP32 multiplication and accumulation order, so it is not bitwise
trajectory equivalence or an accuracy claim; the automatic selection rests on
the RTX3090 full-V1 qualification, where it was part of every parity arm.
Check ``native_execution_options["use_scalar_input_projection"]``,
``acceleration_report["input_paths"][name]["scalar_projection"]`` and the
reported routing plan. An actual trace must contain the scalar-specialized
``adaptive_routing::DpointnetCombinedSweepKernel`` to establish execution.
Benchmark full accepted updates on the intended workload before recommending it.

With CSR masters, ``cell.recurrent_weight_values`` and
``cell.inputs[name]["input_weight_values"]`` hold live CSR-ordered rows, and so do
their gradients, constraints and optimizer slots. Use
``cell.canonical_weight_values(name)`` and ``cell.assign_canonical_weights(values,
name)`` for canonical access, and ``cell.weight_loss_indices`` /
``cell.weight_loss_reference`` to compose canonical per-edge loss metadata into
live order once before tracing. Built-in exports, ``ModelWeights``, Keras weight
files and ``tf.train.Checkpoint`` files stay canonical and interchangeable with
canonical-order models (see the saved-checkpoint notes in
:doc:`dpointnet_training`). ``eprop`` and local rules use canonical surfaces; a
learning rule configured before building keeps automatic CSR masters off.

Joint-sweep launch geometry is checked per device from its compute capability.
Tiles up to 2048 targets launch 512-thread blocks with static shared memory (at
most 43,184 bytes per block for every combined-sweep kernel on all seven targets,
64 registers and no spills), which is valid on every target. Wider tiles use
dynamic shared memory and 1,024-thread blocks for 32-bit routing: SM61 (48 KiB per
block) supports none of them, SM75 (64 KiB) only 3072, and SM70, SM80, SM86, SM89
and SM90 all three. Automatic selection falls back to the widest valid tile; an
explicit tile that a device cannot launch raises before construction, and the
native operator checks the device's opt-in per-block limit (static plus dynamic
shared memory) before configuring a wide kernel, raising ``InvalidArgumentError``
without leaving a CUDA error behind for later operators.

On every admitted SM70 or newer target (SM61 has its own accumulator admission),
the automatic policy also selects the fused recurrent weight-gradient accumulator
(``use_fused_recurrent_accumulation``) with the FP16 Javier batch-32 VJP and, at
batch 32, the packed backward. SM75 keeps requiring FP16 temporal backward for the
accumulator. Before the joint sweep was admitted on Volta and Ampere these were
limited to SM61, SM75 and SM86 or newer.

Advanced explicit joint selection uses ``use_combined_current_sweep=true`` and
``combined_current_target_tile_size`` in ``rnn_cell_params``. Allowed tile sizes
are 256, 512, 1024, 2048 and the wide 3072, 4096 and 5120. Wide tiles need
device-supported opt-in shared memory and launch 1,024-thread blocks for 32-bit
routing; the automatic choice is 256 (batch 1 without adaptive routing, when
its routing table fits 512 MiB) or 2048 up to 131,072 neurons, and above that
(more than 64 tiles of 2048, where the adaptive routing's 64-bit per-row tile mask
gives way to a binary search and high-fanout segments shorten) the widest
launchable wide tile, 5120 where the device allows it; it never undercuts the
routing budget. On the 66,658-neuron V1 reference workload a 5120 tile is faster
for the LGN alone but slower for the full update, because the background source
costs more per block there; on the 203,816-neuron archive network it is about
15 percent faster per sweep than 2048.
Explicit choices retain validation and are not
evidence that an unqualified hardware/feature combination is supported.
Small tiles use more routing memory and are not a general large-batch tuning
recommendation.

``TargetFiringRate.compiled_spike_counts`` defaults to ``"auto"``. It selects the
compiled FP32 count reduction after the model is built for a declared standard
single-replica SM86/native model on TensorFlow 2.21. Other models retain the
ordinary reduction. Explicit ``true``/``false`` override this choice; put the
option alongside ``module`` and ``firing_rate`` in the loss configuration.
Explicit compilation failures are reported, not silently replaced with another
objective. This feature does not compile the entire RNN or accelerate every loss.
Custom callers should feed compact spikes directly rather than first casting the
entire sequence to FP32.

The admitted high-level native automatic model (TensorFlow 2.21, single replica,
any GPU the loaded fat library supports) prepares its live type-identity
predicate on the compute device once per rollout, outside custom-gradient
carrier arguments. Timestep transitions reuse that predicate to select compact
or full-coefficient execution, falling back when within-type equality is lost.
Automatic selection does not enable the static-dispatch promise.

Precision and memory
--------------------

The switches in :doc:`dpointnet_training_standards` control compute precision
and state/gradient accuracy. Full voltage sequences are optional and often
expensive; use :doc:`compact voltage regularization <dpointnet_training>`
when your objective permits it.

Batch size is an experimental choice, not an automatic speed setting.
Some implementations have specialized batch/basis requirements; other
shapes retain general paths. Measure initialization, representative activity
and optimizer updates with memory headroom, not just an idle model.
Changing condition layout can change the number and meaning of updates.

``use_device_poisson`` remains false by default. Its device sampler is still
Poisson, but changes seeded realizations. Treat enabling it as an input-policy
change and check replay, rather than assuming it is an identical speed switch.
This option applies to cell-generated Poisson inputs, not external NumPy
generators. See :ref:`dpointnet-background-inputs` for the module choices,
aliases, timestep handling and seed controls.

FP32 derivatives across time
----------------------------

To check weak or long-lag learning signals under mixed precision, merge this
**JSON fragment** into a complete configuration:

.. code-block:: json

   {
     "run": {
       "precision": {
         "mixed_precision": true,
         "fp32_voltage_and_asc": true,
         "fp32_temporal_gradients": true
       }
     }
   }

This uses FP32 derivatives across time while retaining the chosen forward
precision. It is not equivalent to a full FP32 simulation and does not widen
all synaptic forward state.

The supported temporal runner records projected synaptic currents so backward
replay uses the original forward trajectory. Omitted/null
``rnn_cell_params.current_replay_mode`` resolves to ``"record"`` for this
route. Explicit ``"recompute"`` saves that recording but repeats current
projection and is approximate when GPU reductions are nondeterministic.
Explicit replay modes require FP32 temporal gradients.

Recording requires approximately
``batch * neurons * steps * basis_count * bytes_per_current`` of host memory,
in addition to the model. For FP16 currents, ``bytes_per_current=2``.
Chunked replay reduces per-transfer size, not this total recording.
Measure host RAM, GPU memory and transfer costs on your model.

FP32 temporal gradients require selective state and a supported
``TemporalAdjointRunner`` or ``ExplicitStateRNN``. A direct cell tape or a
custom loop does not become FP32-temporal just by setting the option.
Do not force FP16 packed backward kernels, nest another gradient-replay
runner around it, or assume independent GPU forwards become bitwise equal.
Masked, time-major, backwards, stateful and explicitly unrolled execution
are unsupported by this route. Custom-runner details are in
:doc:`dpointnet_development`.

Build optional CUDA operators
-----------------------------

Skip this section for the CPU first-run example. For custom GPU acceleration,
build in the same environment used to execute BMTK. You need GPU-enabled
TensorFlow, a CUDA toolkit containing ``nvcc`` and a compatible C++17 compiler.
The toolkit/compiler must match TensorFlow's build requirements; installing
TensorFlow's runtime CUDA packages alone does not supply the full build setup.

From the intended checkout:

.. code-block:: bash

   python -c 'import bmtk; print(bmtk.__file__)'
   nvcc --list-gpu-code
   python -m bmtk.simulator.dpointnet.custom_ops.build

The build produces ``_csr_spike_ops.so`` (synaptic-current operations),
``_glif_state_ops.so`` (neuron-state operations), the two LGN libraries and
``_record_store_ops.so`` (pinned-host record offload; CUDA runtime calls only,
so it carries no device code). Inspect the ``.archs`` manifests to check
which GPU architectures were included.
Use the current checkout, not an unrelated installed BMTK.

For a shared installation spanning Pascal through Hopper, explicitly build
a **fat binary**: one operator library containing code for multiple GPU
architectures. This is a deployment option, not a first-run requirement:

.. code-block:: bash

   DPOINTNET_CUDA_ARCHS="61 70 75 80 86 89 90" \
     python -m bmtk.simulator.dpointnet.custom_ops.build

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Compute capability
     - Example hardware
   * - 6.1
     - GTX1080Ti / Titan Xp
   * - 7.0
     - V100
   * - 7.5
     - Quadro RTX8000
   * - 8.0
     - A100
   * - 8.6
     - RTX3090
   * - 8.9
     - L40S
   * - 9.0
     - H200

Keep targets ascending and space-separated. The final target also gets PTX,
an intermediate GPU code format (PTX90 for this list).
Pascal 6.1 requires an explicit target; it is not in the implicit build list.
If the compiler cannot cover your intended devices, use a compatible toolchain
or separate declared builds; do not silently omit a required device.

These libraries are reusable across included GPUs only with compatible
TensorFlow/CUDA binary interfaces. Rebuild after CUDA source, signature or
binary-interface changes. Do not replace a library in use by another process.
On clusters, follow the site's rules for compilation and compute allocations.

.. warning::

   A successful multi-architecture build is not a test of every device.
   Check the actual model, inputs, precision, updates, restoration and memory
   on each new GPU family. Pascal automatic routing requires the repaired,
   capability-marked state operators described in :doc:`dpointnet_pascal`;
   physical multi-GPU execution is not established by the build.

Measure an improvement
----------------------

Compare the same hardware, inputs, activity, precision, losses, update protocol
and output mode. Exclude tracing/compilation and warm up before timing.
For repeatable measurements, use at least three warmups and twenty synchronized
samples, and report variation as well as a median.

Separate input generation, the model update, validation and result writing.
TensorFlow allocation differs from driver memory reservations; neither is a
standalone fragmentation measure. See the training callback's memory reports.
Default launchers use TensorFlow's BFC memory allocator; importing BMTK does
not override an application's allocator environment.
