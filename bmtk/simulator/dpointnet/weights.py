import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import numpy as np
import h5py
from h5py._objects import phil as _h5py_lock

from bmtk.utils.sonata.utils import add_hdf5_magic, add_hdf5_version
from ._options import normalize_sonata_compression


_DEFAULT_GZIP_LEVEL = 4  # h5py's level for compression="gzip"


def _write_edges(dataset, offset, values, compression, pool):
    """``dataset[offset:offset + len(values)] = values``; gzip chunks are deflated in threads.

    HDF5's gzip filter is zlib deflate of each whole chunk (a partial final chunk is padded with
    the zero fill value), so chunk-aligned writes can be precompressed in parallel and stored with
    ``write_direct_chunk``; readers see the same values. Other cases use the normal write.
    """
    length = len(values)
    chunks = dataset.chunks
    level = _DEFAULT_GZIP_LEVEL if compression == 'gzip' else compression
    if (not isinstance(level, int) or isinstance(level, bool) or chunks is None or length == 0
            or len(chunks) != 1 or dataset.compression != "gzip"
            or offset % chunks[0] or (offset + length != dataset.shape[0] and length % chunks[0])
            or dataset.fillvalue != 0 or dataset.shuffle or dataset.fletcher32
            or dataset.scaleoffset is not None):
        dataset[offset:offset + length] = values
        return
    size = chunks[0]
    values = np.ascontiguousarray(values, dtype=dataset.dtype)

    def deflate(begin):
        block = values[begin:begin + size]
        if block.size < size:
            # np.concatenate would return native byte order; the chunk needs the dataset's.
            padded = np.zeros(size, dtype=dataset.dtype)
            padded[:block.size] = block
            block = padded
        return begin, zlib.compress(block.tobytes(), level)

    for begin, data in pool.map(deflate, range(0, length, size)):
        # h5py's write_direct_chunk releases the GIL without taking h5py's global lock, so another
        # thread (e.g. a GC finalizer of an h5py object) could enter a non-thread-safe HDF5 build
        # concurrently. Hold the lock only around the write, never while waiting for the pool.
        with _h5py_lock:
            dataset.id.write_direct_chunk((offset + begin,), data, 0)


class ModelWeights:
    preserves_canonical_edge_order = True

    def __init__(self, rnn, cell, trainable_only=False, deep_copy=True):
        self.rnn = rnn
        self.cell = cell
        self.trainable_only = trainable_only
        self.deep_copy = deep_copy

        if trainable_only:
            self._networks = {ModelWeights.parse_name(w.name) for w in self.cell.trainable_weights}
        else:
            self._networks = ['<recurrent>'] + self.rnn.inputs_populations

        self._network_weights = {}
        csr_masters = getattr(cell, '_csr_master_weights', False)
        for name in self._networks:
            if deep_copy and csr_masters:
                # Deep copies snapshot canonical rows; live exports keep the CSR-ordered
                # master and to_dataframe() converts it when exporting.
                self._network_weights[name] = self._copy_to_host(cell.canonical_weight_values(name))
                continue
            model_vals = (
                cell.recurrent_weight_values if name == '<recurrent>'
                else self.cell.inputs[name]['input_weight_values']
            )
            model_vals = self._copy_to_host(model_vals) if deep_copy else model_vals
            self._network_weights[name] = model_vals

    @staticmethod
    def _copy_to_host(value):
        if hasattr(value, 'numpy'):
            return value.numpy().copy()
        return np.array(value, copy=True)

    @property
    def networks(self):
        return self._networks

    @staticmethod
    def parse_name(var_name):
        if ':' in var_name:
            var_name = var_name.split(':')[0]

        if var_name == 'sparse_recurrent_weights':
            return '<recurrent>'
        else:
            var_name = var_name.replace('_input_weights', '')
            return var_name

    def to_dataframe(self, cache=False):
        ret_df = None
        for netname, netweights in self._network_weights.items():
            if not self.deep_copy and getattr(self.cell, '_csr_master_weights', False):
                netweights = self.cell.canonical_weight_values(netname)
            netadaptor = self.rnn.get_network(netname)
            conn_table_df = netadaptor.connection_table
            # Recover physical syn_weight from the internally-scaled weights the cell trains on
            # (load divides by voltage_scale[target] * weight_scale / lr_scale; invert it here).
            # Without this the exported SONATA weights are ~voltage_scale too small.
            if netname == '<recurrent>':
                export_factor = self.cell._recurrent_export_factor
            else:
                export_factor = self.cell.inputs[netname]['export_factor']
            if getattr(self.cell, '_csr_host_lifecycle', False):
                layout = (
                    self.cell.recurrent_master_layout if netname == '<recurrent>'
                    else self.cell.inputs[netname]['master_layout']
                )
                export_factor = layout.host_to_canonical(export_factor)
            netweights_np = netweights.numpy() if hasattr(netweights, 'numpy') else netweights
            conn_table_df['syn_weight'] = np.asarray(netweights_np, dtype=np.float32) * export_factor
            order = netadaptor.canonical_edge_order
            if order is not None:
                conn_table_df = conn_table_df.iloc[order].reset_index(drop=True)

            if ret_df is None:
                ret_df = conn_table_df
            else:
                ret_df = pd.concat([ret_df, conn_table_df])

        return ret_df

    def to_sonata(self, output_dir='.', single_file=False, overwrite=False, compression='gzip'):
        """Export edges with gzip, lzf, no compression, or a gzip level (1-9)."""
        compression = normalize_sonata_compression(compression)
        if getattr(self.cell, '_compact_training', False):
            return self._to_sonata_streamed(output_dir, overwrite, compression)
        return self._to_sonata_dataframe(output_dir, overwrite, compression)

    def _physical_weights(self, netname):
        """Physical canonical ``syn_weight`` of one network (as :meth:`to_dataframe` computes it)."""
        netweights = self._network_weights[netname]
        if not self.deep_copy and getattr(self.cell, '_csr_master_weights', False):
            netweights = self.cell.canonical_weight_values(netname)
        if netname == '<recurrent>':
            export_factor = self.cell._recurrent_export_factor
        else:
            export_factor = self.cell.inputs[netname]['export_factor']
        if getattr(self.cell, '_csr_host_lifecycle', False):
            layout = (
                self.cell.recurrent_master_layout if netname == '<recurrent>'
                else self.cell.inputs[netname]['master_layout']
            )
            export_factor = layout.host_to_canonical(export_factor)
        netweights_np = netweights.numpy() if hasattr(netweights, 'numpy') else netweights
        return np.asarray(netweights_np, dtype=np.float32) * export_factor

    @staticmethod
    def _tf_lookup(populations):
        """``(node_id_by_tf_id, population_code_by_tf_id, population_names)`` of node populations."""
        from .id_maps import TFIDMap

        table = TFIDMap().tf2bmtk_id_map(populations=populations)
        tf_ids = np.asarray(table['tf_ids'] if 'tf_ids' in table else table.index, dtype=np.int64)
        names, codes = np.unique(np.asarray(table['population'], dtype=object).astype(str), return_inverse=True)
        node_ids = np.full(int(tf_ids.max(initial=-1)) + 1, -1, dtype=np.int64)
        pop_codes = np.full(node_ids.size, -1, dtype=np.int64)
        node_ids[tf_ids] = np.asarray(table['node_id'], dtype=np.int64)
        pop_codes[tf_ids] = codes.reshape(-1)
        return node_ids, pop_codes, [str(name) for name in names]

    def _to_sonata_streamed(self, output_dir, overwrite, compression, chunk=1 << 26, h5_chunk=1 << 20):
        """The :meth:`_to_sonata_dataframe` files, written in bounded chunks of edges.

        Billion-edge networks cannot hold the per-edge DataFrame (object population columns and
        a groupby copy); rows, groups, datasets and dtypes are the same. Gathers are threaded and,
        with gzip, HDF5 chunks are deflated in threads and written as precompressed chunks.
        """
        from .host_sort import host_threads, take

        if chunk % h5_chunk:
            raise ValueError("The export chunk must be a multiple of the HDF5 chunk.")
        with ThreadPoolExecutor(host_threads()) as pool:
            for netname in self._networks:
                self._export_network_streamed(
                    netname, output_dir, overwrite, compression, chunk, h5_chunk, pool, take)

    def _export_network_streamed(self, netname, output_dir, overwrite, compression, chunk, h5_chunk,
                                 pool, take):
        physical = self._physical_weights(netname)
        adaptor = self.rnn.get_network(netname)
        source_tf = np.asarray(adaptor.source_tf_ids)
        target_tf = np.asarray(adaptor.target_tf_ids)
        edge_types = np.asarray(adaptor._edge_type_ids)
        order = adaptor.canonical_edge_order
        n_edges = physical.size
        if not (source_tf.size == target_tf.size == edge_types.size == n_edges):
            raise ValueError(f'Edge tables of {netname!r} do not match its weights.')
        source_nodes, source_pops, source_names = self._tf_lookup(adaptor._source_populations)
        target_nodes, target_pops, target_names = self._tf_lookup(adaptor._target_populations)
        single_pair = len(source_names) == len(target_names) == 1

        def rows(start):
            stop = min(start + chunk, n_edges)
            return np.arange(start, stop) if order is None else np.asarray(order[start:stop])

        def pair_codes(index):
            return (take(source_pops, take(source_tf, index)) * len(target_names)
                    + take(target_pops, take(target_tf, index)))

        counts = np.zeros(len(source_names) * len(target_names), dtype=np.int64)
        if single_pair:
            counts[0] = n_edges
        else:
            for start in range(0, n_edges, chunk):
                counts += np.bincount(pair_codes(rows(start)), minlength=counts.size)
        writers = {}
        for code in np.flatnonzero(counts):
            src_pop, trg_pop = source_names[code // len(target_names)], target_names[code % len(target_names)]
            h5_path = Path(output_dir) / f'{src_pop}_{trg_pop}_edges.h5'
            h5_path.parent.mkdir(exist_ok=True, parents=True)
            grp_name = f'/edges/{src_pop}_to_{trg_pop}'
            h5_out = h5py.File(h5_path, 'a')
            add_hdf5_magic(h5_out)
            add_hdf5_version(h5_out)
            if grp_name in h5_out:
                if overwrite:
                    del h5_out[grp_name]
                else:
                    h5_out.close()
                    raise ValueError(f'SONATA file {h5_path} already exists with group {grp_name}. Please delete or set overwrite=True.')
            group = h5_out.create_group(grp_name)
            count = int(counts[code])
            options = dict(compression=compression, chunks=(min(count, h5_chunk),) if count else None)
            datasets = {
                'source_node_id': group.create_dataset('source_node_id', (count,), dtype=np.int64, **options),
                'target_node_id': group.create_dataset('target_node_id', (count,), dtype=np.int64, **options),
                'edge_type_id': group.create_dataset('edge_type_id', (count,), dtype=edge_types.dtype, **options),
                'edge_group_id': group.create_dataset('edge_group_id', (count,), dtype=int, **options),
                'edge_group_index': group.create_dataset('edge_group_index', (count,), dtype=int, **options),
                'syn_weight': group.create_dataset('0/syn_weight', (count,), dtype=physical.dtype, **options),
            }
            group['source_node_id'].attrs['node_population'] = src_pop
            group['target_node_id'].attrs['node_population'] = trg_pop
            writers[int(code)] = [h5_out, datasets, 0]
        try:
            for start in range(0, n_edges, chunk):
                index = rows(start)
                codes = None if single_pair else pair_codes(index)
                for code, writer in writers.items():
                    _, datasets, offset = writer
                    selected = index if single_pair else index[codes == code]
                    end = offset + selected.size
                    columns = {
                        'source_node_id': take(source_nodes, take(source_tf, selected)),
                        'target_node_id': take(target_nodes, take(target_tf, selected)),
                        'edge_type_id': take(edge_types, selected),
                        'edge_group_id': np.zeros(selected.size, dtype=int),
                        'edge_group_index': np.arange(offset, end),
                        'syn_weight': take(physical, selected),
                    }
                    for name, values in columns.items():
                        _write_edges(datasets[name], offset, values, compression, pool)
                    writer[2] = end
        finally:
            for h5_out, _, _ in writers.values():
                h5_out.close()

    def _to_sonata_dataframe(self, output_dir, overwrite, compression):
        weights_df = self.to_dataframe()
        for (trg_pop, src_pop), conns_df in weights_df.groupby(['target_population', 'source_population']):
            h5_path = Path(output_dir) / f'{src_pop}_{trg_pop}_edges.h5'
            h5_path.parent.mkdir(exist_ok=True, parents=True)

            grp_name = f'/edges/{src_pop}_to_{trg_pop}'
            with h5py.File(h5_path, 'a') as h5_out:
                add_hdf5_magic(h5_out)
                add_hdf5_version(h5_out)

                if grp_name in h5_out:
                    if overwrite:
                        del h5_out[grp_name]
                    else:
                        raise ValueError(f'SONATA file {h5_path} already exists with group {grp_name}. Please delete or set overwrite=True.')

                edges_grp = h5_out.create_group(grp_name)
                edges_grp.create_dataset('source_node_id', data=conns_df['source_node_id'].values, compression=compression)
                edges_grp['source_node_id'].attrs['node_population'] = src_pop
                edges_grp.create_dataset('target_node_id', data=conns_df['target_node_id'].values, compression=compression)
                edges_grp['target_node_id'].attrs['node_population'] = trg_pop
                edges_grp.create_dataset('edge_type_id', data=conns_df['edge_type_id'].values, compression=compression)
                edges_grp.create_dataset('edge_group_id', data=np.zeros(len(conns_df), dtype=int), compression=compression)
                edges_grp.create_dataset('edge_group_index', data=np.arange(len(conns_df), dtype=int), compression=compression)
                edges_grp.create_dataset('0/syn_weight', data=conns_df['syn_weight'].values, compression=compression)


class PartitionedModelWeights(ModelWeights):
    """Whole-network weights of a neuron-partitioned run, gathered on rank 0.

    Construction is collective: every rank contributes the physical weights of
    its edges (CSR masters converted to canonical order and multiplied by their
    export factor, the same per-edge arithmetic as :class:`ModelWeights`).
    Rank 0 then holds the recurrent weights in global canonical order and each
    input's weights in file row order and exports them like an unpartitioned
    model; other ranks hold nothing.
    """

    def __init__(self, rnn, cell, trainable_only=False, deep_copy=True):
        from .neuron_partition import PARTITION_INPUT

        partition = rnn.neuron_partition
        self.rnn = rnn
        self.cell = cell
        self.trainable_only = trainable_only
        self.deep_copy = True
        names = ['<recurrent>'] + list(self.rnn.inputs_populations)
        if trainable_only:
            names = [
                name for name in names
                if (cell.recurrent_weight_values if name == '<recurrent>'
                    else cell.inputs[name]['input_weight_values']).trainable
            ]
        self._networks = names
        self.is_root = partition.rank == 0
        self._network_weights = {}
        for name in names:
            if name == '<recurrent>':
                values = partition.gather_canonical({
                    master: self._physical(cell, master) for master in ('<recurrent>', PARTITION_INPUT)
                })
            else:
                rows = partition.comm.gather((partition.input_rows[name], self._physical(cell, name)), root=0)
                values = None
                if self.is_root:
                    values = np.empty(sum(len(r) for r, _ in rows), dtype=np.float32)
                    for peer_rows, peer_values in rows:
                        values[peer_rows] = peer_values
            if self.is_root:
                self._network_weights[name] = values

    @staticmethod
    def _physical(cell, name):
        weights = np.asarray(cell.canonical_weight_values(name).numpy(), dtype=np.float32)
        if name == '<recurrent>':
            export_factor = cell._recurrent_export_factor
            layout = getattr(cell, 'recurrent_master_layout', None)
        else:
            export_factor = cell.inputs[name]['export_factor']
            layout = cell.inputs[name].get('master_layout')
        if getattr(cell, '_csr_host_lifecycle', False) and layout is not None:
            export_factor = layout.host_to_canonical(export_factor)
        return weights * export_factor

    def to_dataframe(self, cache=False):
        if not self.is_root:
            raise ValueError("Partitioned model weights are held by rank 0 only.")
        ret_df = None
        for netname, physical in self._network_weights.items():
            netadaptor = self.rnn.get_network(netname)
            netadaptor.prepare_export_tables()
            conn_table_df = netadaptor.connection_table
            conn_table_df['syn_weight'] = physical
            order = netadaptor.canonical_edge_order
            if order is not None:
                conn_table_df = conn_table_df.iloc[order].reset_index(drop=True)
            ret_df = conn_table_df if ret_df is None else pd.concat([ret_df, conn_table_df])
        return ret_df


class RankModelWeights:
    """This rank's part of a neuron-partitioned network's weights (``weights_export="per_rank"``).

    Construction is local: no rank gathers another rank's edges. :meth:`to_sonata`
    writes one SONATA edges file per network on every rank (population
    ``{source}_to_{target}_rank{r}``), holding the edges into the rank's neurons with
    their physical ``syn_weight``, edge type and the source files' ``delay``; recurrent
    edges are in canonical (target, source) order. Together the ranks' files hold the
    whole network, and they can be listed as ``edges`` of a BMTK config with the
    original edge-types tables. Rank 0 also writes ``weights_parts.json``.
    """

    preserves_canonical_edge_order = True

    def __init__(self, rnn, cell, trainable_only=False, deep_copy=True):
        from .neuron_partition import PARTITION_INPUT

        partition = rnn.neuron_partition
        self.rnn, self.cell = rnn, cell
        self.rank, self.size = partition.rank, partition.size
        names = ['<recurrent>'] + list(rnn.inputs_populations)
        if trainable_only:
            names = [
                name for name in names
                if (cell.recurrent_weight_values if name == '<recurrent>'
                    else cell.inputs[name]['input_weight_values']).trainable
            ]
        self._networks = names
        self._parts = {}
        for name in names:
            adaptor = rnn.get_network(name)
            if name == '<recurrent>':
                masters = ('<recurrent>', PARTITION_INPUT)
                ids = np.concatenate([partition.canonical_ids[m] for m in masters])
                order = np.argsort(ids, kind='stable')
                part = {
                    'target': np.concatenate([adaptor._partition_endpoints[m][0] for m in masters])[order],
                    'source': np.concatenate([adaptor._partition_endpoints[m][1] for m in masters])[order],
                    'edge_type_id': np.concatenate([adaptor._partition_edge_types[m] for m in masters])[order],
                    'delay': np.concatenate([adaptor._partition_delays[m] for m in masters])[order],
                    'syn_weight': np.concatenate(
                        [PartitionedModelWeights._physical(cell, m) for m in masters])[order],
                }
                source_pop = target_pop = adaptor.population_name
            else:
                edges = adaptor.read_edges(keep_target=partition.partition.owner == partition.rank)
                if not np.array_equal(edges['rows'], partition.input_rows[name]):
                    raise ValueError(f'Input {name!r} edges changed since the partition was built.')
                part = {'target': edges['target'], 'source': edges['source'],
                        'edge_type_id': edges['edge_type_ids'], 'delay': edges['delays'],
                        'syn_weight': PartitionedModelWeights._physical(cell, name)}
                source_pop, target_pop = adaptor.population_name, rnn.recurrent_network['name']
            self._parts[name] = (source_pop, target_pop, part)

    @property
    def networks(self):
        return self._networks

    @staticmethod
    def file_name(source_pop, target_pop, rank):
        return f'{source_pop}_{target_pop}_edges.rank{rank}.h5'

    def to_pickle(self, path):
        raise NotImplementedError('Per-rank partition weights are exported with to_sonata().')

    def to_sonata(self, output_dir='.', single_file=False, overwrite=False, compression='gzip'):
        """Collective-free: every rank writes its own files; rank 0 also writes the manifest."""
        import json
        from .id_maps import TFIDMap

        compression = normalize_sonata_compression(compression)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        id_map = TFIDMap()
        manifest = []
        for name, (source_pop, target_pop, part) in self._parts.items():
            h5_path = output_dir / self.file_name(source_pop, target_pop, self.rank)
            if h5_path.exists() and not overwrite:
                raise ValueError(f'SONATA file {h5_path} already exists. Please delete or set overwrite=True.')
            target_ids = id_map.tf2bmtk_id_map(populations=[target_pop])['node_id'].to_numpy()
            source_ids = id_map.tf2bmtk_id_map(populations=[source_pop])['node_id'].to_numpy()
            target_offset = id_map._bmtk_populations[target_pop]['tf_ids'][0]
            source_offset = id_map._bmtk_populations[source_pop]['tf_ids'][0]
            n = len(part['target'])
            population = f'{source_pop}_to_{target_pop}_rank{self.rank}'
            with h5py.File(h5_path, 'w') as h5_out:
                add_hdf5_magic(h5_out)
                add_hdf5_version(h5_out)
                group = h5_out.create_group(f'/edges/{population}')
                options = dict(compression=compression)
                group.create_dataset('source_node_id', data=source_ids[np.asarray(part['source']) - source_offset]
                                     .astype(np.uint64), **options)
                group['source_node_id'].attrs['node_population'] = source_pop
                group.create_dataset('target_node_id', data=target_ids[np.asarray(part['target']) - target_offset]
                                     .astype(np.uint64), **options)
                group['target_node_id'].attrs['node_population'] = target_pop
                group.create_dataset('edge_type_id', data=np.asarray(part['edge_type_id'], np.uint32), **options)
                group.create_dataset('edge_group_id', data=np.zeros(n, dtype=np.uint32), **options)
                group.create_dataset('edge_group_index', data=np.arange(n, dtype=np.uint64), **options)
                group.create_dataset('0/syn_weight', data=np.asarray(part['syn_weight'], np.float32), **options)
                group.create_dataset('0/delay', data=np.asarray(part['delay'], np.float32), **options)
            manifest.append({'network': name, 'source_population': source_pop,
                             'target_population': target_pop})
        if self.rank == 0:
            files = [{**item, 'files': [self.file_name(item['source_population'], item['target_population'], r)
                                        for r in range(self.size)]} for item in manifest]
            (output_dir / 'weights_parts.json').write_text(
                json.dumps({'ranks': self.size, 'networks': files}, indent=1) + '\n')
