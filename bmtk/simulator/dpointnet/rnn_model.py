import inspect
import os
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle as pkl
from numbers import Number
from pathlib import Path

from bmtk.simulator.core.simulation_config import SimulationConfig
from bmtk.simulator.core.io_tools import io
from .network_adaptor import NetworkAdaptor
from .cell_models import cell_models, GLIF3Cell
from . import tf_utils
from .io_tools import io
from .input_modules import InputModules
from .state_modules import StateModules
from .results import RNNExtractorResults
from .loss_functions import LossModules, import_loss_modules
from .learning_rules import LearningRules
from . import optimizers
from .training import TrainingEngine
from ._options import UNSET, require_run_timestep, timestep_ms
from .callbacks import callback_classes
from .id_maps import TFIDMap
from .weights import ModelWeights
from .data_iterator import DataIterator


def local_replica_values(values, strategy):
    """Replace distributed leaves (e.g. per-device LGN spikes) with their local tensor.

    The inference extractor runs outside ``strategy.run`` and the inference batch,
    initial state and results are sized for one replica, so only a single local replica
    is supported.
    """
    def local(value):
        if not isinstance(value, tf.distribute.DistributedValues):
            return value
        parts = strategy.experimental_local_results(value)
        if len(parts) != 1:
            raise ValueError(
                f"Inference received inputs distributed over {len(parts)} replicas, but "
                "run_inference supports one replica. Make one GPU visible (for example "
                "CUDA_VISIBLE_DEVICES=0) or run one process per GPU."
            )
        return parts[0]

    return tf.nest.map_structure(local, values)


class Inference:
    def __init__(self, rnn, name='inference', batch_size=None, seq_len=None):
        self.rnn = rnn
        self.name = name
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.init_mod = None
        self.input_mods = []
        self._data_itr = None

        self.output_params = None

    @property
    def effective_batch_size(self):
        return self.batch_size or self.rnn.adjusted_batch_size

    @property
    def effective_seq_len(self):
        return self.seq_len or self.rnn.adjusted_seq_len

    @property
    def data_itr(self):
        if self._data_itr is None:
            self._data_itr = DataIterator(
                input_mods=self.input_mods,
                batch_size=self.effective_batch_size,
                seq_len=self.effective_seq_len,
                ordered_populations=self.rnn.ordered_inputs_populations
            )
            self._data_itr.build()
        
        return self._data_itr

    def get_initial_state(self):
        if self.init_mod is None:
            return None
        else:
            return self.init_mod.get_state(batch_size=self.effective_batch_size)

    def close(self):
        if self._data_itr is not None:
            self._data_itr.close()
            self._data_itr = None


# Training-engine route requests a config may name; omitted keys keep the
# engine's "auto" defaults rather than being passed as None.
TRAINING_ROUTE_OPTIONS = ("stream_spike_statistics", "recorded_adjoint", "record_offload", "require_route")


def training_route_options(train_dict):
    """The ``training`` section's route requests present in ``train_dict``."""
    return {key: train_dict[key] for key in TRAINING_ROUTE_OPTIONS if key in train_dict}


class RNN:
    """The primary model and simulation class for dpointnet.

    This class is used to store and coordinate all the neccessary information to build, train, and run predctions
    on the GLIF Recurrent Neural Network model. Includes storing information about the original (sonata) network, 
    the RNN model, and any spiking and state inputs used during training and prediction. It can also be used to 
    extract weights and results from any previous training/predictions.


    
    """

    def __init__(self, seq_len=None, batch_size=None, dtype=None, dt=1.0, default_seed=None, cell_cls=None, cell_params=None, precision=None, distribution=None, inference_connectivity="auto", **kwargs):
        if inference_connectivity not in ("auto", "standard", "compact"):
            raise ValueError('run.inference_connectivity must be "auto", "standard" or "compact".')
        self.inference_connectivity = inference_connectivity
        self.connectivity_report = None
        self._config_inference_only = None
        if cell_cls is None:
            self.cell_cls = cell_models['default']
        elif isinstance(cell_cls, str):
            if cell_cls not in cell_cls.keys():
                raise ValueError(f'Unrecognized RNN Cell class {cell_cls}')
            self.cell_cls = cell_models[cell_cls]
        else:
            self.cell_cls = cell_cls

        self.cell_params = {} if cell_params is None else dict(cell_params)
        from ._options import UNSET, resolve_precision_options

        requested_dtype = UNSET if dtype is None else tf.dtypes.as_dtype(dtype).name
        if issubclass(self.cell_cls, GLIF3Cell):
            dtype, self.cell_params, self.precision_report = resolve_precision_options(
                requested_dtype, precision, self.cell_params
            )
            self.cell_params.setdefault("acceleration_profile", "auto")
        else:
            if precision is not None:
                raise ValueError("run.precision switches require a GLIF3Cell model.")
            dtype = "float32" if dtype is None else dtype
            self.precision_report = None
        self._alpha_basis_options = self.cell_params.pop("alpha_basis", None)
        self.alpha_basis_fit = None
        self.acceleration_report = None
        self._components = {}
        self._node_populations = {}
        self.io = io
        self.model = None
        self._state_only_model = None
        self._rsnn_layer = None
        self.extractor_model = None
        self.zero_state = None
        self._cell = None
        self._training_engine = None

        self._recurrent_networks = {}
        self._built_recurrent_net = None

        self._model_built = False

        self._input_networks = {}  # 
        self._inputs_order = []
        self._inputs_dict = None

        self._input_generators_mods = {}
        # self._inputs_dict = None
        self._init_state = None

        self._inferences = []
        # self._inference_inputs = {}

        self.precision_module, self.dtype = tf_utils.get_precision_policy_and_dtype(dtype)
        if self.precision_report is not None:
            io.log_info(f"DPointNet resolved precision: {self.precision_report}")
        self.seq_len = seq_len
        self.dt = timestep_ms(dt)
        self.default_seed = default_seed

        self.batch_size = batch_size
        self._adjusted_batch_size = None

        # Neuron partitioning (plain mpirun, or run.distribution.strategy="neurons") gives each
        # rank one network part and one device; it must pick the device before TF uses one.
        self.neuron_partition = None
        from .io_tools import launched_world_communicator
        from .neuron_partition import PartitionContext, neuron_partition_requested

        # Consult MPI only under an MPI launch: single-process runs never initialize it.
        world = launched_world_communicator()
        world_size = world.Get_size() if world is not None else 1
        launched = os.environ.get("BMTK_DPOINTNET_MPI_LAUNCH") in ("cpu", "gpu")
        if neuron_partition_requested(distribution, world_size, launched):
            if not issubclass(self.cell_cls, GLIF3Cell):
                raise ValueError("Neuron partitioning requires a GLIF3Cell model.")
            if world_size > 1:
                self.neuron_partition = PartitionContext(
                    world, distribution if isinstance(distribution, dict) else None
                )
                io.log_info(f"DPointNet neuron partition: {self.neuron_partition.describe()}")
            distribution = None

        tf_utils.enable_gpu_memory_growth()
        tf_utils.enable_tensorflow_optimizations()
        # MirroredStrategy (matches the reference V1_GLIF_model). With variables created in
        # strategy.scope() (see build()), the connectivity-variable reads are hoisted out of
        # the RNN while_loop as loop-invariant captures instead of being stacked per timestep;
        # OneDeviceStrategy does NOT do this and OOMs on the full network. Single visible GPU
        # => effectively one device.
        self.data_parallel = None
        if distribution is None:
            self.strategy = tf.distribute.MirroredStrategy()
        else:
            from .distribution import create_data_parallel
            self.data_parallel = create_data_parallel(distribution, batch_size, self.dtype)
            self.strategy = self.data_parallel.strategy
            io.log_info(f"DPointNet resolved distribution: {self.data_parallel.report}")

    @property
    def input_modules(self):
        return self._input_generators_mods

    def get_inputs_mods(self, mod_names=None):
        if mod_names is None:
            return list(self._input_generators_mods.values())
        elif isinstance(mod_names, str):
            return self._input_generators_mods[mod_names]
        else:
            mods = []
            for mname in mod_names:
                mods.append(self._input_generators_mods[mname])

    def get_init_state(self, state_names=None):
        return self._init_state

    @property
    def inference(self):
        return self._inferences[0]

    @property
    def node_populations(self):
        return self._node_populations.values()

    @property
    def training_engine(self):
        return self._training_engine

    @property
    def adjusted_batch_size(self):
        if self.training_engine is not None:
            return self.training_engine.adjusted_batch_size
        else:
            return self.batch_size

    @property
    def adjusted_seq_len(self):
        if self.training_engine is not None:
            return self.training_engine.adjusted_seq_len
        else:
            return self.seq_len

    def _declared_sequence_length(self):
        """Declared rollout length for static admission, or None when undetermined.

        An attached engine without a resolved training approach is not an error
        here: automatic prepared Poisson simply stays off without a length.
        """
        try:
            length = self.adjusted_seq_len
        except ValueError:
            length = self.seq_len
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length <= 0:
            return None
        return int(length)

    @property
    def inputs_populations(self):
        return self._inputs_order

    @property
    def ordered_inputs_populations(self):
        return self._inputs_order

    def get_input_network(self, population_name):
        return self._input_networks[population_name]

    # @property
    # def inputs(self):
    #     if self._inputs_dict is None:
    #         self._inputs_dict = {i.name: i.to_dict() for i in self._input_networks.values()}

    #     return self._inputs_dict

    def add_inference(self, inference):
        self._inferences.append(inference)

    def add_component(self, name, path):
        self._components[name] = path

    def has_component(self, name):
        return name in self._components

    def get_component(self, name):
        if name not in self._components:
            self.io.log_exception(f'No network component set with name "{name}"')
        else:
            return self._components[name]

    def add_nodes(self, node_population):
        pop_name = node_population.name
        if pop_name in self._node_populations:
            # Make sure their aren't any collisions
            self.io.log_exception('There are multiple node populations with name {}.'.format(pop_name))

        node_population.initialize(self)
        self._node_populations[pop_name] = node_population
        # if node_population.mixed_nodes:
        #     # We'll allow a population to have virtual and non-virtual nodes but it is not ideal
        #     self.io.log_warning(('Node population {} contains both virtual and non-virtual nodes which can cause ' +
        #                          'memory and build-time inefficency. Consider separating virtual nodes into their ' +
        #                          'own population').format(pop_name))

        # Used in inputs/reports when needed to get all gids belonging to a node population
        # self._node_sets[pop_name] = NodeSet({'population': pop_name}, self)

    def add_network(self, network, **args):
        if isinstance(network, NetworkAdaptor):
            rec_nets, input_nets = [], []
            if network.network_type == 'recurrent':
                if network.name in self._recurrent_networks:
                    raise ValueError(f'Multiple recurrent networks with name {network.name}.')
                rec_nets.append(network)
                self._recurrent_networks[network.name] = network

            elif network.network_type == 'input':
                if network.name in self._input_networks:
                    raise ValueError(f'Multiple input networks with name {network.name}.')
                input_nets.append(input_nets)
                self._inputs_order.append(network.name)
                self._input_networks[network.name] = network

        elif isinstance(network, dict):
            rec_nets, input_nets = NetworkAdaptor.from_dict(network)

            for rec_net in rec_nets:
                if rec_net.name in self._recurrent_networks:
                    raise ValueError(f'Multiple recurrent networks with name {rec_net.name}; {network._recurrent_networks[rec_net.name].file_path}, {rec_net.file_path}')
                self._recurrent_networks[rec_net.name] = rec_net

            for in_net in input_nets:
                if in_net.name in self._input_networks:
                    raise ValueError(f'Multiple input networks with name {in_net.name}; {network._input_networks[in_net.name].file_path}, {in_net.file_path}')
                self._input_networks[in_net.name] = in_net

        else:
            raise NotImplementedError

        return rec_nets, input_nets

    '''
    def add_network_orig(
                self, cache_file=None, network_type=None, name=None, 
                sonata_nodes=None, sonata_node_types=None, 
                sonata_edges=None, sonata_edge_types=None, 
                **opt_args
            ):
        
        rec_nets, input_nets = NetworkAdaptor.from_params(
            cache_file=cache_file, network_type=network_type, network_name=name
        )

        for rec_net in rec_nets:
            if rec_net.name in self._recurrent_networks:
                raise ValueError(f'Multiple recurrent networks with name {rec_net.name}; {self._recurrent_networks[rec_net.name].file_path}, {rec_net.file_path}')
            self._recurrent_networks[rec_net.name] = rec_net

        for in_net in input_nets:
            if in_net.name in self._input_networks:
                raise ValueError(f'Multiple input networks with name {in_net.name}; {self._input_networks[in_net.name].file_path}, {in_net.file_path}')
            self._input_networks[in_net.name] = in_net
    '''

    @property
    def cell(self):
        if self._cell is None:
            self.build()

        return self._cell

    def get_model_weights(self, trainable_only=False, deep_copy=True):
        # TODO: Check that model is built
        if getattr(self, "neuron_partition", None) is not None:
            from .weights import PartitionedModelWeights, RankModelWeights

            if self.neuron_partition.weights_export == "per_rank":
                # Local: each rank keeps and later writes its own edges.
                return RankModelWeights(rnn=self, cell=self.cell, trainable_only=trainable_only)
            # Collective: every rank contributes its edges; the root holds the network's weights.
            return PartitionedModelWeights(rnn=self, cell=self.cell, trainable_only=trainable_only)
        return ModelWeights(
            rnn=self, 
            cell=self.cell,
            trainable_only=trainable_only,
            deep_copy=deep_copy
        )

    def get_network(self, network_name):
        if network_name in self._recurrent_networks:
            return self._recurrent_networks[network_name]
        elif network_name in self._input_networks:
            return self._input_networks[network_name]
        elif network_name == '<recurrent>':
            return self.get_recurrent_network()
        else:
            raise ValueError(f'No network named {network_name}') 

    @property
    def recurrent_network(self):
        if self._built_recurrent_net:
            return self._built_recurrent_net
        if getattr(self, "neuron_partition", None) is not None and len(self._recurrent_networks) == 1:
            # Losses and normalizers read whole-network node metadata; under neuron
            # partitioning no rank materializes the whole network's edges.
            self._built_recurrent_net = next(iter(self._recurrent_networks.values())).node_metadata_dict()
            return self._built_recurrent_net

        for network in self._recurrent_networks.values():
            # A copy: a compact build removes the edges from it, not from the adaptor's own dict.
            self._built_recurrent_net = dict(network.to_dict())

        return self._built_recurrent_net

    def add_input(self, name, mod):
        self._input_generators_mods[name] = mod

    def _resolve_cell_params(self, training=False, check_built=True):
        cell_params = {} if self.cell_params is None else dict(self.cell_params)
        if issubclass(self.cell_cls, GLIF3Cell):
            from ._options import UNSET
            from .cell_models.nest_dynamics import resolve_hard_reset_options

            hard_reset, mode = resolve_hard_reset_options(
                cell_params.get("hard_reset", UNSET),
                cell_params.get("hard_reset_gradient_mode", UNSET),
                dynamics_mode=cell_params.get("dynamics_mode", "nest"),
                training=training,
            )
            cell_params.update(hard_reset=hard_reset, hard_reset_gradient_mode=mode)
        if training and issubclass(self.cell_cls, GLIF3Cell):
            surrogate = cell_params.get("hard_reset_gradient_mode", "exact") == "soft_surrogate"
            if surrogate:
                from .cell_models.nest_dynamics import validate_hard_reset_gradient_mode

                validate_hard_reset_gradient_mode(
                    "soft_surrogate", hard_reset=cell_params.get("hard_reset"),
                    dynamics_mode=cell_params.get("dynamics_mode", "nest"),
                )
            if cell_params.get("hard_reset") and not surrogate:
                raise ValueError(
                    "GLIF training requires hard_reset=False. Hard reset blocks the "
                    "voltage-state gradient at spikes and during refractory clamping; "
                    "the spike surrogate does not restore that path. Set "
                    "rnn_cell_params.hard_reset=False for soft-reset training, "
                    "or explicitly opt into hard_reset_gradient_mode='soft_surrogate'."
                )
            if check_built and self._model_built and surrogate and not self._cell._hard_reset:
                raise ValueError(
                    "Cannot enable hard-reset surrogate training on a model already "
                    "built with soft reset; rebuild explicitly before training."
                )
            if check_built and self._model_built and self._cell._hard_reset and (
                not surrogate
                or getattr(self._cell, "hard_reset_gradient_mode", "exact") != "soft_surrogate"
            ):
                raise ValueError(
                    "Cannot train a model already built with hard reset. Build a "
                    "separate soft-reset training model and transfer weights explicitly; "
                    "changing cell_params does not change an existing traced graph."
                )
            if not surrogate:
                cell_params["hard_reset"] = False
        return cell_params

    def _resolve_cell_dt(self, cell_params):
        """The cell integrates with the run's timestep; a different cell timestep is an error."""
        dt = float(self.dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"run.dt must be finite and positive (ms); got {self.dt!r}.")
        if cell_params.get("dt") is not None:
            require_run_timestep(cell_params["dt"], self.dt, "rnn_cell_params")
        elif not issubclass(self.cell_cls, GLIF3Cell):
            # A custom cell that has no dt argument keeps its own timestep.
            parameters = inspect.signature(self.cell_cls.__init__).parameters
            if "dt" not in parameters:
                return
        cell_params["dt"] = dt

    def _prepare_training_model(self):
        if getattr(getattr(self, "_cell", None), "_compact_recurrent", None) is not None:
            raise ValueError("Cannot train a compact inference model; rebuild with standard connectivity.")
        self._resolve_cell_params(training=True)
        if not self._model_built:
            self.build(training=True)

    def build(
        self,
        rebuild=False,
        seq_len=None,
        dtype=tf.float32,
        use_dummy_state_input=False,
        use_state_input=True,
        n_output=2,
        return_state=True,
        batch_size=None,
        training=None,
        **kwargs,
    ):
        # Modules share population options; a later definition may have changed
        # the projection required by an earlier input (including input gradients).
        for network in self._input_networks.values():
            validate = getattr(network, 'validate_input_projection', None)
            if validate is not None:
                validate()
        if training is None:
            training = self.training_engine is not None
        cell_params = self._resolve_cell_params(
            training=training, check_built=not rebuild
        )
        self._resolve_cell_dt(cell_params)
        if self._model_built and not rebuild:
            io.log_debug('Model already built. Skipping.')
            return
        if rebuild and self._cell is not None:
            close_fused_cuda = getattr(self._cell, 'close_fused_cuda', None)
            if close_fused_cuda is not None:
                close_fused_cuda()
            self.model = None
            self.extractor_model = None
            self._state_only_model = None
            self._rsnn_layer = None
            self.zero_state = None
            self._model_built = False

        _batch_size = batch_size or self.adjusted_batch_size
        _seq_len = seq_len or self.adjusted_seq_len
        self._use_state_input = bool(use_state_input)

        # Pre-populate the global syn_id mapping by scanning all networks (recurrent + inputs)
        # BEFORE building any dict. This ensures the recurrent network's basis_weights table
        # includes entries for input network dynamics_params as well.
        from bmtk.simulator.dpointnet.network_adaptor import SONATANetwork
        SONATANetwork.reset_global_syn_id_mapping()
        all_networks = list(self._recurrent_networks.values()) + list(self._input_networks.values())
        if issubclass(self.cell_cls, GLIF3Cell):
            from .alpha_basis import prepare_alpha_basis

            fitted = prepare_alpha_basis(
                all_networks, cell_params, self._alpha_basis_options
            )
            if fitted is not None:
                self.alpha_basis_fit = fitted
                self.cell_params["tau_basis"] = fitted["tau_basis"]
                if fitted["diagnostics"]["force_recompute"]:
                    self.cell_params.pop("synaptic_basis_weights", None)
                io.log_info(
                    "Fitted {} alpha basis functions in {:.3f}s; maximum relative RMS error {:.6g}".format(
                        len(fitted["tau_basis"]),
                        fitted["diagnostics"]["elapsed_seconds"],
                        fitted["relative_rms"].max(),
                    )
                )
        for net in all_networks:
            if hasattr(net, '_synaptic_dyn_params'):
                net._synaptic_dyn_params()

        # Force rebuild of recurrent network dict (don't use cached version)
        exposed_recurrent_net = self._built_recurrent_net
        self._built_recurrent_net = None
        external_input_networks = [i for i in self._input_networks.values() if i.n_spiking_nodes > 0]
        n_spiking_inputs = sum(i.n_spiking_nodes for i in external_input_networks)
        if getattr(self, "neuron_partition", None) is not None:
            from .neuron_partition import PARTITION_INPUT

            if len(self._recurrent_networks) != 1:
                raise ValueError("Neuron partitioning supports exactly one recurrent network.")
            network, inputs_dicts = self.neuron_partition.build_network_dicts(
                next(iter(self._recurrent_networks.values())),
                list(self._input_networks.values()),
                {
                    "trainable": bool(cell_params.get("train_recurrent", True)),
                    "weight_scale": cell_params.get("recurrent_weight_scale", 1.0),
                },
                dt=self.dt,
                max_delay=cell_params.get(
                    "max_delay", inspect.signature(self.cell_cls.__init__).parameters["max_delay"].default,
                ),
            )
            self.partition_network = network
            self._built_recurrent_net = None
            # The partitioned runner projects through CSR masters and the joint sweep in
            # training and inference alike; automatic selection declines them for frozen
            # weights, so request them unless the configuration decides explicitly.
            for name in ("use_csr_master_weights", "use_combined_current_sweep"):
                if cell_params.get(name, "auto") == "auto":
                    cell_params[name] = True
            io.log_info(f"DPointNet neuron partition: {self.neuron_partition.describe()}")
            # The partition input's columns exist only in the symbolic model; the direct runner
            # takes the remaining replay columns and fills the partition input by exchange.
            n_spiking_inputs += inputs_dicts[PARTITION_INPUT]["n_inputs"]
        else:
            network = self.recurrent_network
            inputs_dicts = {i.name: i.to_dict() for i in self._input_networks.values()}
        # A cell class may add internal named inputs derived from the recurrent network
        # (e.g. recurrent release); they take no external input columns.
        extend_network_dicts = getattr(self.cell_cls, "extend_network_dicts", None)
        if extend_network_dicts is not None:
            if getattr(self, "neuron_partition", None) is not None:
                raise ValueError(f"{self.cell_cls.__name__} does not support neuron partitioning.")
            inputs_dicts = extend_network_dicts(network, inputs_dicts, cell_params, dt=self.dt)
        has_external_continuous_inputs = any(
            item.get("options", {}).get("input_type", item["input_type"]) == "current"
            and item["n_inputs"] > 0
            for item in inputs_dicts.values()
        )
        external_input_dtype = self.dtype
        if cell_params.get("temporal_gradient_precision") == "float32":
            external_input_dtype = tf.float32
        external_populations = {i.name for i in external_input_networks}
        external_mods = [
            mod for mod in self._input_generators_mods.values()
            if mod.population_name in external_populations
        ]
        if (
            external_mods
            and not has_external_continuous_inputs
            and all(type(mod).__name__ == 'LGNGenerator' for mod in external_mods)
        ):
            external_input_dtype = tf.bool
        n_neurons = network['n_nodes']

        extrn_inputs = tf.keras.layers.Input(
            shape=(None, n_spiking_inputs,),
            dtype=external_input_dtype,
            name='external inputs'
        )

        if use_dummy_state_input:
            internal_state_inputs = tf.keras.layers.Input(
                shape=(None, n_neurons),
                name='internal state inputs'
            )
            full_inputs = tf.keras.layers.Concatenate(axis=-1)([extrn_inputs, internal_state_inputs])
        else:
            state_input_holder = None
            full_inputs = extrn_inputs

        # Build the model (cell + RNN + variables) INSIDE the distribution strategy scope.
        # Required for MirroredStrategy (variables must be created in scope), and it is also
        # what makes the loop-invariant connectivity-variable reads be hoisted out of the RNN
        # while_loop instead of stacked per timestep (the cause of full-network OOM). Mirrors
        # the reference V1_GLIF_model, which builds create_model() within strategy.scope().
        if issubclass(self.cell_cls, GLIF3Cell):
            cell_params["_canonical_gradient_boundary"] = (
                self.training_engine is not None
                or cell_params.get("temporal_gradient_precision") == "float32"
            )
            cell_params.setdefault('batch_size', _batch_size)
            cell_params.setdefault("train_recurrent_per_type", False)
            if getattr(self, "_online_voltage_losses", None):
                cell_params["online_voltage_losses"] = self._online_voltage_losses
            if cell_params.get("temporal_gradient_precision") == "float32" and self.training_engine is not None:
                if self.training_engine.gradient_checkpointing:
                    size = self.training_engine.gradient_checkpoint_chunk_size
                    if cell_params.get("temporal_checkpoint_chunk_size", size) != size:
                        raise ValueError("Cell temporal and training checkpoint chunk sizes conflict.")
                    cell_params["temporal_checkpoint_chunk_size"] = size
                # Automatic packing applies to segmented recomputation; the FP32 temporal
                # adjoint keeps unpacked checkpoints unless packing is explicitly requested.
                explicit_packing = getattr(
                    self.training_engine, "pack_spike_checkpoints_explicit",
                    self.training_engine.pack_spike_checkpoints,
                )
                if explicit_packing is not None:
                    cell_params["temporal_pack_spike_checkpoints"] = explicit_packing
        elif "acceleration_profile" in cell_params:
            raise ValueError("acceleration_profile requires a GLIF3Cell model.")
        from .compact_inference import (
            UnsupportedCompactConnectivity, prepare_recurrent, resolve_connectivity,
        )

        config_inference_only = getattr(self, "_config_inference_only", None)
        inference_only = (
            (config_inference_only is True
             or (config_inference_only is None
                 and getattr(self, "inference_connectivity", "auto") == "compact"))
            and not training and self.training_engine is None
        )
        self.connectivity_report = resolve_connectivity(
            getattr(self, "inference_connectivity", "standard"),
            inference_only=inference_only, cell_cls=self.cell_cls,
            params=cell_params, strategy=self.strategy, compute_dtype=self.dtype,
            neuron_partitioned=getattr(self, "neuron_partition", None) is not None,
        )
        if self.connectivity_report["selected"] == "compact":
            try:
                cell_params["_compact_recurrent"] = prepare_recurrent(
                    network, cell_params, cell_params.get("dt", 1.0), self.dtype,
                    tf.keras.mixed_precision.global_policy().variable_dtype,
                )
            except UnsupportedCompactConnectivity as error:
                if self.inference_connectivity == "compact":
                    raise
                self.connectivity_report.update(selected="standard", reason=str(error))
            else:
                cell_params["train_recurrent"] = False
        io.log_info(f"DPointNet resolved inference connectivity: {self.connectivity_report}")
        if self.connectivity_report["selected"] != "compact":
            combined_auto = False
            if self.cell_cls is GLIF3Cell or getattr(self.cell_cls, "standard_acceleration", False):
                from .acceleration import (
                    performance_projection_context, select_performance_projection,
                )
                from .custom_ops import csr_spike_ops

                context = performance_projection_context(
                    network, inputs_dicts, dt=self.dt,
                    max_delay=cell_params.get("max_delay", 5),
                    standard_cell=True,
                    single_replica=(
                        self.data_parallel is None and self.strategy.num_replicas_in_sync == 1
                    ),
                    sequence_length=self._declared_sequence_length(),
                    bptt_training=(
                        None if self.training_engine is None
                        else bool(getattr(self.training_engine.learning_rule, "uses_bptt", True))
                    ),
                )
                cell_params["_performance_auto_context"] = context
                basis = cell_params.get("tau_basis")
                if isinstance(basis, (str, Path)):
                    basis = np.load(basis)
                combined_auto, _, _ = select_performance_projection(
                    cell_params, context, compute_dtype=self.dtype,
                    variable_dtype=self.precision_module.global_policy().variable_dtype,
                    batch_size=_batch_size,
                    basis_width=None if basis is None else np.asarray(basis).size,
                    architecture=csr_spike_ops._gpu_compute_architecture(),
                )
            if (
                issubclass(self.cell_cls, GLIF3Cell)
                and (cell_params.get("use_combined_current_sweep") is True or combined_auto
                     # Compact training keeps canonical endpoint indices in host memory too.
                     or cell_params.get("recurrent_layout") == "compact")
                and tf.executing_eagerly()
                and not tf.distribute.has_strategy()
            ):
                from .cell_models.glif3_cell import _prepare_host_index_variables

                # MirroredStrategy overrides device scopes during variable creation.
                cell_params["_host_index_variables"] = _prepare_host_index_variables(
                    network, inputs_dicts
                )
        with self.strategy.scope():
            self._cell = self.cell_cls(network, inputs=inputs_dicts, **cell_params)
            if isinstance(self._cell, GLIF3Cell):
                self.acceleration_report = self._cell.acceleration_report
            if getattr(self._cell, "_compact_training", False) and isinstance(self._built_recurrent_net, dict):
                # The edges now live in the compact layout and the network adaptor; the cached
                # dict keeps its node fields (losses read those) without the edge arrays.
                self._built_recurrent_net = {
                    key: value for key, value in self._built_recurrent_net.items() if key != "synapses"}
                network = None
                # Losses created before this build keep the dict they were given, and the adaptor
                # caches its edges for the rebuild; either would keep the arrays in host memory.
                if isinstance(exposed_recurrent_net, dict):
                    exposed_recurrent_net.pop("synapses", None)
                for adaptor in self._recurrent_networks.values():
                    release = getattr(adaptor, "release_edge_cache", None)
                    if release is not None:
                        release()
            for loss in getattr(self, "_online_voltage_losses", ()):
                loss.build(self._cell)
            self.zero_state, state_names = self._cell.zero_state(self.batch_size, self.dtype, with_names=True)

            if use_state_input:
                initial_state_holder = tuple(
                    tf.keras.layers.Input(shape=s.shape[1:], dtype=s.dtype, name=n)
                    for s, n in zip(self.zero_state, state_names)
                )
                rnn_initial_state = list(initial_state_holder)
            else:
                initial_state_holder = None
                rnn_initial_state = self.zero_state

            from .cell_models.state_rnn import ExplicitStateRNN

            rnn_class = (
                ExplicitStateRNN
                if isinstance(self._cell, GLIF3Cell)
                and (
                    self._cell.dynamics_mode == "nest"
                    or self._cell.state_precision == "selective"
                    or self._cell._online_voltage_losses
                    or self._cell._use_direct_state_rnn_loop
                )
                else tf.keras.layers.RNN
            )
            rnn = rnn_class(
                self._cell,
                return_sequences=True,
                return_state=return_state,
                name="rsnn",
            )
            # Keep the cell's provided state dtypes instead of letting Keras autocast them to the
            # compute dtype. Matches the reference (V1_GLIF_model create_model).
            rnn._autocast = False
            if getattr(self._cell, "_online_voltage_losses", ()):
                rnn.autocast = False
            rnn_layer = rnn(full_inputs, initial_state=rnn_initial_state)

            rnn_out, _ = self._split_rnn_layer_output(rnn_layer)
            spikes_output = rnn_out[0]

            output = tf.keras.layers.Dense(n_output, name='projection', trainable=False)(spikes_output)

            if use_state_input:
                if use_dummy_state_input:
                    inputs = [extrn_inputs, state_input_holder] + list(initial_state_holder)
                else:
                    inputs = [extrn_inputs] + list(initial_state_holder)
            else:
                if use_dummy_state_input:
                    inputs = [extrn_inputs, state_input_holder]
                else:
                    inputs = [extrn_inputs]

            self.model = tf.keras.Model(inputs=inputs, outputs=[output])
        self._model_built = True

    def model_inputs(self, spikes, initial_state=None, state_inputs=None):
        if (
            getattr(self._cell, "temporal_gradient_precision", "compute") == "float32"
            and self._cell._temporal_continuous_inputs
            and tf.as_dtype(spikes.dtype) != tf.float32
        ):
            raise ValueError("FP32 temporal continuous-input gradients require float32 model inputs.")
        inputs = [spikes]
        if state_inputs is not None:
            inputs.append(state_inputs)
        if initial_state is not None and getattr(self, "_use_state_input", True):
            inputs.extend(tf.nest.flatten(initial_state))
        return inputs

    def _build_extractor_model(self):
        rnn_out, rnn_state = self._split_rnn_layer_output(
            self.model.get_layer("rsnn").output
        )
        initial_noise_step = next(
            (
                value
                for value in self.model.inputs
                if value.name.split(":", 1)[0].endswith("noise_step0")
            ),
            None,
        )
        rnn_state = self._complete_noise_state_output(
            rnn_state, self.model.inputs[0], initial_noise_step
        )
        return tf.keras.Model(
            inputs=self.model.inputs, outputs=list(rnn_out) + list(rnn_state)
        )

    def _complete_noise_state_output(
        self, state_outputs, sequence_input, initial_noise_step
    ):
        state_outputs = list(state_outputs)
        if len(state_outputs) == len(self.zero_state):
            return state_outputs
        if len(state_outputs) != len(self.zero_state) - 1:
            raise ValueError(
                f"RNN returned {len(state_outputs)} states; "
                f"expected {len(self.zero_state)}."
            )
        if initial_noise_step is None:
            final_noise_step = tf.keras.layers.Lambda(
                lambda value: tf.fill(
                    [tf.shape(value)[0]],
                    tf.cast(tf.shape(value)[1], tf.int32),
                ),
                output_shape=(),
                dtype=tf.int32,
                name="final_noise_step",
            )(sequence_input)
        else:
            final_noise_step = tf.keras.layers.Lambda(
                lambda values: values[0] + tf.cast(tf.shape(values[1])[1], tf.int32),
                output_shape=(),
                name="final_noise_step",
            )([initial_noise_step, sequence_input])
        state_outputs.insert(6, final_noise_step)
        return state_outputs

    def _split_rnn_layer_output(self, rnn_layer_output):
        if (
            (
                getattr(self._cell, "dynamics_mode", None) == "nest"
                or getattr(self._cell, "state_precision", None) == "selective"
                or getattr(self._cell, "_online_voltage_losses", ())
            )
            and not self._cell._return_voltage_sequences
            and isinstance(rnn_layer_output, (list, tuple))
            and not isinstance(rnn_layer_output[0], (list, tuple))
        ):
            return list(rnn_layer_output[:2]), list(rnn_layer_output[2:])
        if isinstance(rnn_layer_output, (list, tuple)):
            sequence_output = rnn_layer_output[0]
            state_output = rnn_layer_output[1:]
        else:
            sequence_output = rnn_layer_output
            state_output = []

        if isinstance(sequence_output, (list, tuple)):
            return list(sequence_output), list(state_output)

        output_shape = sequence_output.shape
        output_rank = getattr(output_shape, "rank", None)
        if output_rank is None and output_shape is not None:
            output_rank = len(output_shape)

        n_neurons = getattr(self._cell, "_n_neurons", None)
        if (
            n_neurons is not None
            and getattr(self._cell, "_track_voltage_penalty", False)
            and not getattr(self._cell, "_return_voltage_sequences", True)
            and output_rank is not None
            and output_rank >= 3
            and output_shape[-1] == n_neurons + 1
        ):
            spikes, penalty = tf.keras.layers.Lambda(
                lambda value: tf.split(value, [n_neurons, 1], axis=-1),
                dtype=sequence_output.dtype,
            )(sequence_output)
            return [spikes, penalty[..., 0]], list(state_output)
        if (
            n_neurons is not None
            and output_rank is not None
            and output_rank >= 3
            and output_shape[-1] == n_neurons * 2
        ):
            return [
                sequence_output[..., :n_neurons],
                sequence_output[..., n_neurons:],
            ], list(state_output)

        if output_rank is not None and output_rank >= 4 and output_shape[0] == 2:
            return [sequence_output[0], sequence_output[1]], list(state_output)
        if output_rank is not None and output_rank >= 4 and output_shape[1] == 2:
            return [sequence_output[:, 0], sequence_output[:, 1]], list(state_output)

        return [sequence_output], list(state_output)

    def _unpack_extractor_output(self, flat_output):
        flat_output = tuple(flat_output)
        return ((flat_output[0], flat_output[1]),) + flat_output[2:]

    def run_extractor(self, spikes, initial_state):
        if getattr(self, "neuron_partition", None) is not None:
            raise ValueError(
                "A neuron-partitioned model runs only through its training engine; the "
                "plain extractor would ignore the other ranks' spikes."
            )
        if self.extractor_model is None:
            with self.strategy.scope():
                self.extractor_model = self._build_extractor_model()
        advance_noise_seed = getattr(self.cell, "advance_noise_seed", None)
        if advance_noise_seed is not None:
            advance_noise_seed()
        initial_state = self.cell.reset_voltage_penalty_state(initial_state)
        return self._unpack_extractor_output(
            self.extractor_model(self.model_inputs(spikes, initial_state))
        )

    @property
    def rsnn_layer(self):
        if self._rsnn_layer is None:
            self._rsnn_layer = self.model.get_layer("rsnn")

        return self._rsnn_layer

    @property
    def state_only_model(self):
        if self._state_only_model is None:
            rnn_inputs = self.rsnn_layer.input
            if isinstance(rnn_inputs, (list, tuple)):
                full_inputs = rnn_inputs[0]
                state_inputs = list(rnn_inputs[1:])
            else:
                full_inputs = rnn_inputs
                state_inputs = []
            state_rnn = type(self.rsnn_layer)(
                self.rsnn_layer.cell,
                return_sequences=False,
                return_state=True,
                name="rsnn_state",
            )
            # Preserve heterogeneous state dtypes for the state rollout path as well.
            state_rnn._autocast = False
            if getattr(self._cell, "_online_voltage_losses", ()):
                state_rnn.autocast = False
            if state_inputs:
                state_out = state_rnn(full_inputs, initial_state=state_inputs)
            else:
                state_out = state_rnn(full_inputs)
            final_state = self._complete_noise_state_output(
                state_out[1:],
                full_inputs,
                next(
                    (
                        value
                        for value in self.model.inputs
                        if value.name.split(":", 1)[0].endswith("noise_step0")
                    ),
                    None,
                ),
            )
            self._state_only_model = tf.keras.Model(
                inputs=self.model.inputs,
                outputs=final_state
            )

        return self._state_only_model

    def _select_inference(self, inference=None):
        if inference is None:
            if len(self._inferences) > 1:
                raise ValueError(
                    'Multiple inference conditions are configured. Specify the inference name or object.'
                )
            elif len(self._inferences) == 1:
                return self._inferences[0]
            else:
                return None

        if isinstance(inference, Inference):
            return inference

        for inference_obj in self._inferences:
            if inference_obj.name == inference:
                return inference_obj

        raise ValueError(f'No inference condition named "{inference}".')

    def run_inference(self, spikes=None, initial_state=None, inference=None, **kwargs):
        if not self._model_built:
            self.build()
        if getattr(self._cell, "_compact_recurrent", None) is not None:
            self._cell.refresh_recurrent_weight_shadow()

        inference_obj = None
        if inference is not None or spikes is None or initial_state is None:
            inference_obj = self._select_inference(inference)

        # Fetch the spikes
        if spikes is None:
            if inference_obj is None:
                raise ValueError('No inference input is configured. Pass spikes or add an inference block.')
            spikes, y = inference_obj.data_itr.next_spikes()

        elif isinstance(spikes, DataIterator):
            spikes, y = spikes.next_spikes()

        # elif isinstance(spikes, (list, tuple)):
        #     spikes = tf.concat(spikes, axis=2)
        spikes = local_replica_values(spikes, getattr(self, "strategy", None))

        # Fetch model init state
        if initial_state is None:
            if inference_obj is not None:
                initial_state = inference_obj.get_initial_state()
        initial_state = local_replica_values(initial_state, getattr(self, "strategy", None))
        if initial_state is None:
            # No configured initializer: the zero state of the spikes' batch.
            shape = getattr(spikes, "shape", None)
            if shape is not None and shape.rank and shape[0] is not None:
                batch = int(shape[0])
            else:
                batch = inference_obj.effective_batch_size if inference_obj is not None else self.batch_size
            initial_state = self.cell.zero_state(batch, self.dtype)

        # Get version of model for pass-through only and reutrns spikes, voltages, and model states
        # Run inputs through the model; fetch, package and return results
        out = self.run_extractor(spikes, initial_state)
        result_seq_len = inference_obj.effective_seq_len if inference_obj is not None else self.seq_len
        result_batch_size = inference_obj.effective_batch_size if inference_obj is not None else self.batch_size
        extractor_results = RNNExtractorResults(
            seq_len=result_seq_len,
            dt=self.dt,
            batch_size=result_batch_size,
            extractor_results=out,
            time_offset_steps=getattr(self.cell, "spike_time_offset_steps", 0),
        )
        return extractor_results

    def run_partitioned_inference(self, inference=None, decode_steps=64):
        """Forward rollout of a neuron-partitioned network on every rank.

        Collective. Rank 0 draws the input batch and broadcasts it; every rank runs its
        neurons with the spike exchange used in training and decodes its spikes; rank 0
        returns :class:`PartitionedInferenceResults` holding the whole network's spikes
        (other ranks return ``None``). Only spikes are recorded.
        """
        from .direct_recorded_adjoint import DirectRecordedAdjointRunner
        from .results import PartitionedInferenceResults

        partition = self.neuron_partition
        if not self._model_built:
            self.build()
        inference_obj = self._select_inference(inference)
        values = inference_obj.data_itr.next_spikes() if partition.rank == 0 else None
        spikes, _ = partition.broadcast_batch(values)
        if spikes.dtype == tf.bool:
            spikes = tf.cast(spikes, self.dtype)
        batch, seq_len = int(spikes.shape[0]), int(spikes.shape[1])
        initial_state = inference_obj.get_initial_state()
        if initial_state is None:
            # No configured initializer: a rank-local zero state for the inference batch.
            initial_state = self.cell.zero_state(batch, self.dtype)
        initial_state = self.cell.reset_voltage_penalty_state(initial_state)
        # Same per-inference noise stream as run_extractor(); every rank advances identically.
        advance_noise_seed = getattr(self.cell, "advance_noise_seed", None)
        if advance_noise_seed is not None:
            advance_noise_seed()
        runner = DirectRecordedAdjointRunner(
            None, self.cell, seq_len, min(seq_len, int(decode_steps)), count_windows=((0, seq_len),),
            spike_exchanges=partition.spike_exchanges(batch), forward_only=True,
        )
        steps, batch_num, local = runner.spike_events(spikes, initial_state, decode_steps=decode_steps)
        tf_ids = np.asarray(partition.partition.local_nodes)[local]
        gathered = partition.comm.gather((batch_num, steps, tf_ids), root=0)
        if partition.rank != 0:
            return None
        batch_num, steps, tf_ids = (np.concatenate([part[k] for part in gathered]) for k in range(3))
        return PartitionedInferenceResults(
            seq_len, self.dt, batch, batch_num, steps, tf_ids, partition.partition.n_nodes,
            time_offset_steps=getattr(self.cell, "spike_time_offset_steps", 0),
        )

    def cleanup(self):
        for inference in self._inferences:
            inference.close()
        if self._cell is not None:
            close_fused_cuda = getattr(self._cell, 'close_fused_cuda', None)
            if close_fused_cuda is not None:
                close_fused_cuda()

    def train(self, training_engine=None):
        training_engine = training_engine or self.training_engine
        if training_engine is None:
            io.log_debug('No training condition has been set, skipping training.')
            return
        if self.data_parallel is not None:
            self.data_parallel.validate_training(training_engine)
        self._prepare_training_model()

        if self.extractor_model is None:
            with self.strategy.scope():
                self.extractor_model = self._build_extractor_model()

        ## Build the optimizer (in strategy scope so its slot variables are created correctly)
        with self.strategy.scope():
            optimizer = training_engine.optimizer
            training_engine.learning_rule.build(self)
            # Prevent gradient underflow in mixed-float16 training. The wrapped optimizer
            # must be built and applied as the active optimizer, especially under Keras 3.
            # A wrapper prepared earlier (TrainingEngine.build_optimizer before a
            # checkpoint restore) is reused, never replaced or rebuilt.
            wrapped = optimizers.loss_scale_optimizer_for(optimizer, self.dtype)
            if wrapped is not optimizer:
                optimizer = wrapped
                training_engine.set_optimizer(optimizer)
                io.log_info(
                    'Mixed-precision optimizer loss scaling enabled with '
                    'LossScaleOptimizer.'
                )
            if training_engine.learning_rule.uses_bptt:
                optimizer_variables = self.model.trainable_variables
            else:
                optimizer_variables = [
                    surface.variable
                    for surface in training_engine.learning_rule.weight_surfaces
                ]
            if not optimizers.optimizer_is_built(optimizer):
                # Keras 3 LossScaleOptimizer.build recreates its loss-scale variables.
                optimizers.build_optimizer(optimizer, optimizer_variables)
            bind_slots = getattr(self._cell, "bind_optimizer_checkpoint_slots", None)
            if bind_slots is not None:
                # CSR-ordered masters: optimizer slots join the canonical checkpoint format.
                bind_slots(optimizer)

        training_engine.train()

    def run(self):
        """A generic function to run a full execution of the RNN including building, training, running inference, and 
        saving results (only training/inference/output parameters have been added to the RNN in the config or API). 

        This is primarily designed for use with the SONATA config, so that user may run::

            $ python run_dpointnet.py config.json

        and not have to change any of the python code - only the json file. For more grainular control you can call
        the `build(...)`, `train(...)`, and `run_inference(...)` function directly through the Python API.
        """
        io.log_info('RNN.run() starting...')
        if getattr(getattr(self, "data_parallel", None), "process_based", False) and self._inferences:
            raise ValueError(
                "MPI preview supports training only; run inference separately to "
                "avoid duplicate output ownership."
            )
        partition = getattr(self, "neuron_partition", None)
        if partition is not None and not (self._inferences or self.training_engine):
            raise ValueError("A neuron-partitioned run needs a training or an inference block.")
        if not self._model_built:
            io.log_info('Building Model.')
            self.build()

        if self.training_engine:
            io.log_info('Training Model.')
            self.train()

        results = {} if len(self._inferences) > 1 else None
        for inference in self._inferences:
            io.log_info(f'Running Inference on Model ({inference.name}).')
            if partition is not None:
                inference_results = self.run_partitioned_inference(inference=inference)
                if partition.rank != 0:
                    continue
            else:
                inference_results = self.run_inference(inference=inference)
            if inference.output_params:
                io.log_info('Saving Results to file.')
                inference_results.save_results(**inference.output_params)

            if isinstance(results, dict):
                results[inference.name] = inference_results
            else:
                results = inference_results

        io.log_info('RNN.run() completed.')
        return results

    def add_init_state(self, mod):
        self._init_state = mod

    @staticmethod
    def _normalized_inference_configs(inference_config):
        if not inference_config:
            return []

        if isinstance(inference_config, list):
            return inference_config

        if not isinstance(inference_config, dict):
            raise ValueError('The inference config must be a dictionary or list of dictionaries.')

        inference_parameters = inference_config.get('parameters', None)
        if inference_parameters is None:
            return [inference_config]

        shared_config = {key: value for key, value in inference_config.items() if key != 'parameters'}
        normalized_configs = []
        for parameter_config in inference_parameters:
            if not isinstance(parameter_config, dict):
                raise ValueError('Each inference parameter must be a dictionary.')

            merged_config = {**shared_config, **parameter_config}
            for key in ('initial_state', 'output'):
                if isinstance(shared_config.get(key), dict) and isinstance(parameter_config.get(key), dict):
                    merged_config[key] = {**shared_config[key], **parameter_config[key]}
            normalized_configs.append(merged_config)

        return normalized_configs

    @classmethod
    def _add_inferences_from_config(cls, network, config, inference_config):
        inference_configs = cls._normalized_inference_configs(inference_config)
        multiple_inferences = len(inference_configs) > 1

        for inference_index, inference_dict in enumerate(inference_configs):
            if 'inputs' not in inference_dict:
                raise ValueError('Each inference config must include an "inputs" field.')

            default_name = f'inference_{inference_index}' if multiple_inferences else 'inference'
            inference = Inference(
                rnn=network,
                name=inference_dict.get('name', default_name),
                batch_size=inference_dict.get('batch_size'),
                seq_len=inference_dict.get('seq_len'),
            )
            for input_name, input_mod in network.parse_input_mods_from_config(inference_dict['inputs']):
                inference.input_mods.append(input_mod)

            init_state_dict = inference_dict.get('initial_state', {})
            if init_state_dict:
                module = init_state_dict['module']
                mod_cls = StateModules().get_init_state_module(module)
                inference.init_mod = mod_cls(rnn=network, **init_state_dict)

            output = inference_dict.get('output', config.output)
            if output is not None:
                inference.output_params = output

            network.add_inference(inference)

    '''
    def predict(self, spike_inputs, initial_state=None, **kwargs):
        if self.extractor_model is None:
            self.extractor_model = tf.keras.Model(
                inputs=self.model.inputs,
                outputs=self.model.get_layer('rsnn').output
            )
        
        if initial_state is None:
            initial_state = self.zero_state

        out = self.extractor_model(self.model_inputs(spike_inputs, initial_state))
        return out[0]
    '''

    @staticmethod
    def parse_initial_states_from_config(network, json_config):
        if isinstance(json_config, list):
            init_state_list = [(None, is_params) for is_params in json_config]
        elif isinstance(json_config, dict):
            init_state_list = list(json_config.items())
        else:
            raise RuntimeError()

        for name, params in init_state_list:
            if isinstance(params, str):
                mod = network.parent.get_init_state(name=name)
                network.add_initial_state(mod)

            else:
                enabled = params.get('enabled', True)
                if not enabled:
                    continue

                if name is None:
                    if 'name' not in params:
                        raise ValueError(f'Missing "name" for ')
                    name = params['name']

                    mod_cls = StateModules().get_init_state_module(params['module'])
                    network.add_init_state(mod_cls(name=name, rnn_net=network, **params))

    def parse_input_mods_from_config(self, json_config):
        inputs_modules_lu = InputModules()

        mod_params_list = []
        # mod_names, mod_params = [], []

        mod_instances = []
        if json_config is None or len(json_config) == 0:
            return []
        elif isinstance(json_config, list):
            mod_params_list = [(None, params) for params in json_config]
        else:
            mod_params_list = json_config.items()
        for mod_name, mod_params in mod_params_list:
            if isinstance(mod_params, str):
                if mod_params not in self.input_modules:
                    raise ValueError(f'Could not find pre-instanced input module {mod_params}. Available options: {", ".join(self.input_modules.keys())}')
                mod = self.input_modules[mod_params]
                if mod_name is None:
                    mod_name = mod.name
                mod_instances.append((mod_name, mod))
            else:
                enabled = mod_params.get('enabled', True)
                if not enabled:
                    continue

                if mod_name is None:
                    if 'name' not in mod_params:
                        raise ValueError(f'Missing "name" for ')
                    mod_name = mod_params['name']

                require_run_timestep(mod_params.get("dt"), self.dt, f'Input "{mod_name}"')
                input_population = mod_params['node_set']
                input_network = self.get_input_network(input_population)

                # Honor config-level input weight options (e.g. trainable, weight_scale) so the
                # cell's input weights follow the config. These end up in the network's options
                # dict, which is what to_dict() exposes and the GLIF cell reads when creating the
                # input weight Variable. Without this the config's per-input "trainable" was a
                # no-op and inputs (incl. the background) could never be trained (cf. the
                # reference V1_GLIF_model which trains the bkg "rest_of_brain" weights).
                for _opt in ('trainable', 'weight_scale'):
                    if _opt in mod_params:
                        input_network.options[_opt] = mod_params[_opt]

                io.log_info(f'Building "{mod_name}" inputs for {input_population}')
                module_cls = inputs_modules_lu.get_module(
                    input_type=mod_params['input'],
                    module_name=mod_params['module']
                )
                mod = module_cls(
                    rnn=self,
                    name=mod_name,
                    input_network=input_network,
                    **mod_params
                )
                mod_instances.append((mod_name, mod))

        for _, mod in mod_instances:
            validate = getattr(mod.input_network, 'validate_input_projection', None)
            if validate is not None:
                validate()
        return mod_instances

    def set_training(self, training_engine=None, **training_params):
        if getattr(getattr(self, "_cell", None), "_compact_recurrent", None) is not None:
            raise ValueError("Cannot attach training to a compact inference model; rebuild with standard connectivity.")
        if training_engine is not None:
            self._training_engine = training_engine
        else:
            self._training_engine = TrainingEngine(**training_params)

        return self._training_engine

    # def split_train_step(self, x, y, init_state):
    #     self.distributed_train_step(x, y, init_state)

    def get_recurrent_network(self):
        if len(self._recurrent_networks) > 1:
            raise NotImplementedError()
        else:
            return list(self._recurrent_networks.values())[0]

    @property
    def input_populations(self):
        pass

    @classmethod
    def from_config(cls, config, **kwargs):        
        # load components
        if isinstance(config, SimulationConfig):
            config = config
        else:
            try:
                config = SimulationConfig.load(config)
            except Exception as e:
                io.log_exception(f'Could not convert {config} (type "{type(config)}") to json.')

        # for name, value in config.components.items():
        #     network.add_component(name, value)

        # cell_type = config.get('RNN_cell', GLIF3Cell)

        cell_model_params = dict(config['rnn_cell_params'])
        cell_model_str = cell_model_params.pop('cell_model')
        basis_weights_file = cell_model_params.pop('basis_weights_file', None)
        from .cell_models import get_cell_model
        cell_model_cls = get_cell_model(cell_model_str, GLIF3Cell)

        network = cls(
            cell_cls=cell_model_cls,
            cell_params=cell_model_params, 
            **config.run
        )
        network._config_inference_only = not bool(config.get("training"))

        rec_nets, input_nets = NetworkAdaptor.from_dict(config.networks)
        for net in rec_nets + input_nets:
            network.add_network(net)

        """
        for rec_net in rec_nets:
            if rec_net.name in network._recurrent_networks:
                raise ValueError(f'Multiple recurrent networks with name {rec_net.name}; {network._recurrent_networks[rec_net.name].file_path}, {rec_net.file_path}')
            network._recurrent_networks[rec_net.name] = rec_net

        for in_net in input_nets:
            if in_net.name in network._input_networks:
                raise ValueError(f'Multiple input networks with name {in_net.name}; {network._input_networks[in_net.name].file_path}, {in_net.file_path}')
            network._input_networks[in_net.name] = in_net
        """

        components_dirs = dict(config.components) if config.components else {}
        if basis_weights_file is not None:
            existing_basis_weights_file = components_dirs.get("basis_weights_file")
            if (
                existing_basis_weights_file is not None
                and existing_basis_weights_file != basis_weights_file
            ):
                raise ValueError(
                    "Conflicting basis_weights_file values in rnn_cell_params and components: "
                    f"{basis_weights_file} != {existing_basis_weights_file}"
                )
            components_dirs["basis_weights_file"] = basis_weights_file

        if components_dirs:
            for net in network._recurrent_networks.values():
                net.add_components_dirs(components_dirs)
            for net in network._input_networks.values():
                net.add_components_dirs(components_dirs)

        for input_name, input_mod in network.parse_input_mods_from_config(
            config.inputs
        ):
            network.add_input(name=input_name, mod=input_mod)
            # network._inference_inputs[input_name] = input_mod

        # inputs_modules_lu = InputModules()
        # for input_name, input_props in config.inputs.items():
        #     enabled = input_props.get('enabled', True)
        #     if not enabled:
        #         continue

        #     input_population = input_props['node_set']
        #     input_network = network.get_input_network(input_population)

        #     io.log_info(f'Building "{input_name}" inputs for {input_population}')
        #     module_cls = inputs_modules_lu.get_module(
        #         input_type=input_props['input'],
        #         module_name=input_props['module']
        #     )
        #     input_mod = module_cls(
        #         rnn=network,
        #         name=input_name,
        #         input_network=input_network,
        #         **input_props
        #     )
        #     network.add_input(name=input_name, mod=input_mod)

        #     network._inference_inputs[input_name] = input_mod

        # Project loss modules named in the configuration are imported before
        # any loss lookup; importing registers their ``register_loss_module``
        # classes, so a project-local loss is configured like a built-in one.
        import_loss_modules((config.get("training") or {}).get("loss_modules", ()))

        # Reserve online state channels before any state/weight loss constructor
        # can build the model. JSON loss ordering must not change state layout.
        shared_loss_cache = {}
        for parameter in (config.get("training") or {}).get("parameters", ()):
            for spec in parameter.get("loss_functions", {}).values():
                if spec.get("enabled", True) and spec["module"] == "VoltageRateFloor":
                    cache_key = tuple(sorted(
                        (key, repr(value)) for key, value in spec.items() if key != "enabled"
                    ))
                    if cache_key not in shared_loss_cache:
                        shared_loss_cache[cache_key] = LossModules().get_module(
                            "VoltageRateFloor"
                        )(rnn=network, **spec)

        init_state_params = config.get('initial_state', {})
        if init_state_params:
            mod_cls = StateModules().get_init_state_module(init_state_params['module'])
            network.add_init_state(mod_cls(rnn=network, **init_state_params))

        # init_states = config.get('initial_states', None)
        # if init_states:
        #     network.parse_initial_states_from_config(init_states)

        train_dict = config.get("training", None)
        if train_dict:
            n_epochs = train_dict["n_epochs"]
            steps_per_epoch = train_dict["steps_per_epoch"]
            training_approach = train_dict.get("training_approach", None)
            gradient_checkpointing = train_dict.get("gradient_checkpointing", True)
            gradient_checkpoint_chunk_size = train_dict.get(
                "gradient_checkpoint_chunk_size", UNSET
            )
            pack_spike_checkpoints = train_dict.get("pack_spike_checkpoints", "auto")
            regenerate_initial_state_each_epoch = train_dict.get(
                "regenerate_initial_state_each_epoch", True
            )
            route_options = training_route_options(train_dict)
            training_engine = network.set_training(
                rnn=network,
                n_epochs=n_epochs,
                steps_per_epoch=steps_per_epoch,
                training_approach=training_approach,
                gradient_checkpointing=gradient_checkpointing,
                gradient_checkpoint_chunk_size=gradient_checkpoint_chunk_size,
                pack_spike_checkpoints=pack_spike_checkpoints,
                regenerate_initial_state_each_epoch=regenerate_initial_state_each_epoch,
                **route_options,
            )

            learning_rate = train_dict['learning_rate']
            if isinstance(learning_rate, dict):
                learning_sched = learning_rate['schedule']
                learning_params = learning_rate
                learning_rate = optimizers.build_learning_rate(learning_sched, **learning_params)
            elif isinstance(learning_rate, (Number, np.number)):
                pass
            else:
                raise ValueError('Learning rate must by a dictionary or number.')

            training_engine.set_learning_rate(learning_rate)

            # Note: This won't immedietly call optimizer.build() - that must be done only at the
            # begging of training.
            optimizer_params = train_dict['optimizer']
            optimizer_name = optimizer_params['name']
            with network.strategy.scope():
                optimizer = optimizers.create_optimizer(
                    optimizer=optimizer_name,
                    learning_rate=learning_rate,
                    optimizer_params=optimizer_params,
                )
            training_engine.set_optimizer(optimizer)

            learning_rule_params = train_dict.get('learning_rule', {'name': 'bptt'})
            if isinstance(learning_rule_params, str):
                learning_rule_name = learning_rule_params
                learning_rule_params = {}
            elif isinstance(learning_rule_params, dict):
                learning_rule_params = dict(learning_rule_params)
                learning_rule_name = learning_rule_params.pop('name', 'bptt')
            else:
                raise TypeError('training.learning_rule must be a name or dictionary.')
            learning_rule_cls = LearningRules().get_rule(learning_rule_name)
            training_engine.set_learning_rule(
                learning_rule_cls(**learning_rule_params)
            )

            ## Process "init_states"
            training_init_state_params = train_dict.get('initial_state', {})
            if training_init_state_params:
                mod_cls = StateModules().get_init_state_module(training_init_state_params['module'])
                training_engine.set_init_state(mod_cls(rnn=network, **training_init_state_params))

            ## process "callbacks" class
            callback_params = train_dict.get('callbacks', False)
            if callback_params:
                cb_name = callback_params.pop("class")
                cb_class = callback_classes[cb_name]
                callbacks = cb_class(rnn=network, **callback_params)
                training_engine.set_callbacks(callbacks=callbacks)

            parameter_specs = []
            for train_params_dict in train_dict["parameters"]:
                pname = train_params_dict["name"]
                pbatch_size = train_params_dict.get(
                    "batch_size", train_dict.get("batch_size", network.batch_size)
                )
                pseq_len = train_params_dict.get(
                    "seq_len", train_dict.get("seq_len", network.seq_len)
                )
                training_params = training_engine.add_parameters(
                    pname, batch_size=pbatch_size, seq_len=pseq_len
                )
                parameter_specs.append((train_params_dict, training_params))

                ## For each "parameter" process the spike input modules
                for input_name, input_mod in network.parse_input_mods_from_config(
                    train_params_dict["inputs"]
                ):
                    training_params.add_inputs_generator(
                        name=input_name, input_mod=input_mod
                    )

            for train_params_dict, training_params in parameter_specs:
                ## For each "parameter" process the loss functions
                for loss_fnc_name, loss_fnc_params in train_params_dict[
                    "loss_functions"
                ].items():
                    if not loss_fnc_params.get("enabled", True):
                        continue
                    loss_mod = LossModules().get_module(loss_fnc_params["module"])
                    loss_obj = None
                    if loss_fnc_params["module"] in ("EMDWeightRegularization", "VoltageRateFloor"):
                        cache_key = tuple(
                            sorted(
                                (key, repr(value))
                                for key, value in loss_fnc_params.items()
                                if key != "enabled"
                            )
                        )
                        loss_obj = shared_loss_cache.get(cache_key)
                        if loss_obj is None:
                            loss_obj = loss_mod(rnn=network, **loss_fnc_params)
                            shared_loss_cache[cache_key] = loss_obj

                    if loss_obj is None:
                        loss_obj = loss_mod(rnn=network, **loss_fnc_params)

                    training_params.add_loss_function(
                        name=loss_fnc_name, loss_mod=loss_obj
                    )

        inference_dict = config.get("inference", None)
        if inference_dict:
            cls._add_inferences_from_config(network, config, inference_dict)

        return network
