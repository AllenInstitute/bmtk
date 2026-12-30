from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

from bmtk.simulator.dpointnet.network_adaptor import NetworkAdaptor, SONATANetwork
from bmtk.simulator.dpointnet.weights import ModelWeights


@pytest.mark.parametrize("recurrent", [True, False])
@pytest.mark.parametrize("compression", ["default", "gzip", "lzf", None, "none", "None", 1, 9])
def test_export_preserves_order_physical_weights_and_input_scaling(tmp_path, recurrent, compression):
    adaptor = SimpleNamespace(
        canonical_edge_order=np.array([1, 2, 0]) if recurrent else None,
        connection_table=pd.DataFrame(
            {
                "source_node_id": [2, 0, 1],
                "target_node_id": [0, 1, 0],
                "source_population": ["v1" if recurrent else "bkg"] * 3,
                "target_population": ["v1"] * 3,
                "edge_type_id": [12, 10, 11],
            }
        ),
    )
    cell = SimpleNamespace(
        recurrent_weight_values=np.array([2.0, 3.0, 5.0]),
        _recurrent_export_factor=np.array([10.0, 20.0, 30.0]),
        inputs={
            "bkg": {
                "input_weight_values": np.array([7.0, 11.0, 13.0]),
                "export_factor": np.array([2.0, 3.0, 4.0]),
            }
        },
    )
    rnn = SimpleNamespace(inputs_populations=["bkg"], get_network=lambda name: adaptor)
    weights = ModelWeights(rnn, cell)
    weights._network_weights = {
        ("<recurrent>" if recurrent else "bkg"): weights._network_weights[
            "<recurrent>" if recurrent else "bkg"
        ]
    }
    expected_order = [1, 2, 0] if recurrent else [0, 1, 2]
    expected_weights = (
        np.array([20.0, 60.0, 150.0]) if recurrent else np.array([14.0, 33.0, 52.0])
    )
    options = {} if compression == "default" else {"compression": compression}
    weights.to_sonata(tmp_path, **options)
    source = "v1" if recurrent else "bkg"
    with h5py.File(tmp_path / f"{source}_v1_edges.h5") as handle:
        group = handle[f"edges/{source}_to_v1"]
        for name in ("source_node_id", "target_node_id", "edge_type_id"):
            np.testing.assert_array_equal(
                group[name], adaptor.connection_table[name].to_numpy()[expected_order]
            )
        np.testing.assert_array_equal(
            group["0/syn_weight"], expected_weights[expected_order]
        )
        expected_compression = (
            None if compression in (None, "none", "None") else
            "lzf" if compression == "lzf" else "gzip"
        )
        for name in (
            "source_node_id", "target_node_id", "edge_type_id",
            "edge_group_id", "edge_group_index", "0/syn_weight",
        ):
            assert group[name].compression == expected_compression
            if isinstance(compression, int):
                assert group[name].compression_opts == compression
        assert group["source_node_id"].attrs["node_population"] == source
        assert group["target_node_id"].attrs["node_population"] == "v1"
    with pytest.raises(ValueError, match="already exists"):
        weights.to_sonata(tmp_path)
    weights.to_sonata(tmp_path, overwrite=True, compression=None)
    with h5py.File(tmp_path / f"{source}_v1_edges.h5") as handle:
        assert handle[f"edges/{source}_to_v1/0/syn_weight"].compression is None


@pytest.mark.parametrize("compression", [True, False, 0, 10, -1, 1.5, "invalid", {}, []])
def test_invalid_export_compression_does_not_create_output(tmp_path, compression):
    weights = object.__new__(ModelWeights)
    with pytest.raises(ValueError, match="SONATA compression"):
        weights.to_sonata(tmp_path / "invalid", compression=compression)
    assert not (tmp_path / "invalid").exists()


def test_group_row_mapping_handles_interleaved_and_empty_groups():
    population = SimpleNamespace(
        group_indicies=lambda group_id: (
            (3, [(0, 1), (2, 4)]) if group_id == 1 else (0, [])
        ),
        _group_index_ds=np.array([2, 7, 0, 1]),
    )
    rows, group_indices = SONATANetwork._edge_group_rows(
        population, SimpleNamespace(group_id=1)
    )
    np.testing.assert_array_equal(rows, [0, 2, 3])
    np.testing.assert_array_equal(group_indices, [2, 0, 1])
    rows, group_indices = SONATANetwork._edge_group_rows(
        population, SimpleNamespace(group_id=2)
    )
    assert rows.size == group_indices.size == 0
    assert NetworkAdaptor("test", "input").canonical_edge_order is None


def _two_population_adaptor(tmp_path, network_type):
    from bmtk.utils import sonata

    types_path = tmp_path / "types.csv"
    pd.DataFrame(
        {
            "edge_type_id": [10, 11],
            "dynamics_params": ["unused", "unused"],
            "delay": [1.0, 2.0],
        }
    ).to_csv(types_path, sep=" ", index=False)
    filename = tmp_path / "edges.h5"
    with h5py.File(filename, "w") as handle:
        for name, source, target, type_ids, groups, indices in (
            ("first", [2, 0, 1], [0, 1, 0], [10, 11, 10], [1, 0, 1], [1, 0, 0]),
            ("second", [1], [2], [11], [0], [0]),
        ):
            edges = handle.create_group(f"edges/{name}")
            edges["source_node_id"] = source
            edges["source_node_id"].attrs["node_population"] = "v1"
            edges["target_node_id"] = target
            edges["target_node_id"].attrs["node_population"] = "v1"
            edges["edge_type_id"] = type_ids
            edges["edge_group_id"] = groups
            edges["edge_group_index"] = indices
            edges["0/syn_weight"] = [17.0] if name == "first" else [23.0]
            if name == "first":
                edges["1/syn_weight"] = [11.0, 13.0]
    sonata_file = sonata.File(data_files=str(filename), data_type_files=str(types_path))
    adaptor = object.__new__(SONATANetwork)
    NetworkAdaptor.__init__(adaptor, "v1", network_type)
    adaptor._sonata_node_pop = SimpleNamespace(
        node_ids=np.arange(3),
        type_ids=np.ones(3, dtype=int),
        to_dataframe=lambda: pd.DataFrame({"node_id": np.arange(3)}),
    )
    adaptor._sonata_edge_pops = [
        sonata_file.edges["first"],
        sonata_file.edges["second"],
    ]
    adaptor.id_maps = SimpleNamespace(bmtk2tf_id_map=lambda population: np.arange(3))
    adaptor._cache_file = None
    adaptor._dynamics_params_lu = {
        key: [1.0]
        for key in (
            "V_th",
            "g",
            "E_L",
            "asc_decay",
            "C_m",
            "V_reset",
            "t_ref",
            "asc_amps",
        )
    }
    adaptor._dynamics_params_lu["node_type_id"] = [1]
    lookup = pd.DataFrame({"dyn_params_idx": [0, 1]}, index=[10, 11])
    adaptor._synaptic_dyn_params = lambda: ({}, {"first": lookup, "second": lookup})
    return adaptor


@pytest.mark.parametrize("network_type", ["recurrent", "input"])
def test_sonata_loader_preserves_interleaved_groups_and_population_offsets(
    tmp_path, network_type
):
    adaptor = _two_population_adaptor(tmp_path, network_type)
    loaded = adaptor.to_dict()
    synapses = loaded["synapses"] if network_type == "recurrent" else loaded
    order = (
        adaptor.canonical_edge_order if network_type == "recurrent" else np.arange(4)
    )
    np.testing.assert_array_equal(
        synapses["indices"][order], [[0, 2], [1, 0], [0, 1], [2, 1]]
    )
    np.testing.assert_array_equal(synapses["weights"][order], [13.0, 17.0, 11.0, 23.0])
    np.testing.assert_array_equal(synapses["delays"][order], [1.0, 2.0, 1.0, 2.0])
    np.testing.assert_array_equal(adaptor._edge_type_ids[order], [10, 11, 10, 11])


def test_recurrent_rebuild_reuses_edges_and_refreshes_synapse_ids(tmp_path):
    """``RNN.build`` rebuilds the recurrent dict after resetting the synaptic table: the edge
    arrays are read once and shared, the synapse ids follow the current table."""
    adaptor = _two_population_adaptor(tmp_path, "recurrent")
    first = adaptor.to_dict()["synapses"]
    lookup = pd.DataFrame({"dyn_params_idx": [5, 3]}, index=[10, 11])
    adaptor._synaptic_dyn_params = lambda: ({}, {"first": lookup, "second": lookup})
    second = adaptor.to_dict()["synapses"]
    for key in ("indices", "weights", "delays"):
        assert second[key] is first[key]
        assert not second[key].flags.writeable
    order = adaptor.canonical_edge_order
    np.testing.assert_array_equal(first["syn_ids"][order], [0, 1, 0, 1])
    np.testing.assert_array_equal(second["syn_ids"][order], [5, 3, 5, 3])
    # A different id mapping reads the edges again.
    adaptor.id_maps = SimpleNamespace(bmtk2tf_id_map=lambda population: np.array([2, 1, 0]))
    third = adaptor.to_dict()["synapses"]
    assert third["indices"] is not first["indices"]
    np.testing.assert_array_equal(
        np.sort(third["indices"], axis=0), np.sort(2 - first["indices"], axis=0))


@pytest.mark.parametrize("compression", ["gzip", 3, "lzf", None])
@pytest.mark.parametrize("two_sources", [False, True])
def test_streamed_export_writes_file_order_edges(tmp_path, monkeypatch, compression, two_sources):
    """Compact-layout export: threaded gathers and (gzip) precompressed chunks give the edges
    in file order with physical weights, split by population pair."""
    rng = np.random.default_rng(5)
    n_edges, n_nodes = 10_007, 50
    order = rng.permutation(n_edges)  # file row -> canonical position
    source_tf = rng.integers(0, n_nodes, n_edges).astype(np.uint32)
    target_tf = rng.integers(0, n_nodes, n_edges).astype(np.uint32)
    edge_types = rng.integers(100, 105, n_edges).astype(np.uint32)
    master = rng.normal(size=n_edges).astype(np.float32)
    factor = rng.uniform(1, 2, n_edges).astype(np.float32)
    node_ids = np.arange(n_nodes, dtype=np.int64) * 3 + 1
    source_pops = (np.arange(n_nodes) % 2) if two_sources else np.zeros(n_nodes, np.int64)
    source_names = ["a", "b"] if two_sources else ["v1"]

    def lookup(populations):
        if populations == "sources":
            return node_ids, source_pops, source_names
        return node_ids, np.zeros(n_nodes, np.int64), ["v1"]

    monkeypatch.setattr(ModelWeights, "_tf_lookup", staticmethod(lookup))
    adaptor = SimpleNamespace(source_tf_ids=source_tf, target_tf_ids=target_tf, _edge_type_ids=edge_types,
                              canonical_edge_order=order, _source_populations="sources",
                              _target_populations="targets")
    cell = SimpleNamespace(_compact_training=True, recurrent_weight_values=master,
                           _recurrent_export_factor=factor, inputs={})
    rnn = SimpleNamespace(inputs_populations=[], get_network=lambda name: adaptor)
    weights = ModelWeights(rnn, cell)
    weights._to_sonata_streamed(tmp_path, overwrite=False, compression=compression, chunk=4000, h5_chunk=1000)

    physical = master * factor
    file_pops = source_pops[source_tf[order]]
    for code, name in enumerate(source_names):
        rows = order[file_pops == code]
        with h5py.File(tmp_path / f"{name}_v1_edges.h5") as handle:
            group = handle[f"edges/{name}_to_v1"]
            np.testing.assert_array_equal(group["source_node_id"], node_ids[source_tf[rows]])
            np.testing.assert_array_equal(group["target_node_id"], node_ids[target_tf[rows]])
            np.testing.assert_array_equal(group["edge_type_id"], edge_types[rows])
            np.testing.assert_array_equal(group["edge_group_id"], np.zeros(rows.size))
            np.testing.assert_array_equal(group["edge_group_index"], np.arange(rows.size))
            np.testing.assert_array_equal(group["0/syn_weight"], physical[rows])
            expected = None if compression is None else "lzf" if compression == "lzf" else "gzip"
            assert group["0/syn_weight"].compression == expected
            if compression == 3:
                assert group["0/syn_weight"].compression_opts == 3


def test_direct_chunk_writes_hold_the_h5py_lock():
    """h5py's write_direct_chunk releases the GIL without h5py's global lock; with a
    non-thread-safe HDF5 build, a concurrent HDF5 call (e.g. an h5py finalizer run by the GC in a
    deflate thread) corrupts HDF5 state. The export must hold the lock around each direct write."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from h5py._objects import phil
    from bmtk.simulator.dpointnet.weights import _write_edges

    held = []

    def probe():
        acquired = phil.acquire(False)
        if acquired:
            phil.release()
        held.append(not acquired)

    def write_direct_chunk(offsets, data, filter_mask):
        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()

    dataset = SimpleNamespace(chunks=(4,), shape=(10,), dtype=np.int64, fillvalue=0, shuffle=False,
                              fletcher32=False, scaleoffset=None,
                              id=SimpleNamespace(write_direct_chunk=write_direct_chunk))
    with ThreadPoolExecutor(2) as pool:
        _write_edges(dataset, 0, np.arange(10), "gzip", pool)
    assert held == [True, True, True]
