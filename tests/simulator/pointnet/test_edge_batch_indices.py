from importlib.util import find_spec
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd


@unittest.skipUnless(find_spec('nest'), 'NEST is not installed')
class PointEdgeBatchTest(unittest.TestCase):
    def test_group_properties_follow_sonata_indices(self):
        from bmtk.simulator.pointnet.sonata_adaptors import PointEdgeAdaptor, py_modules
        from bmtk.utils.sonata.population import EdgePopulation
        from bmtk.utils.sonata.types_table import EdgeTypesTable

        weight_name = 'test_point_edge_group_weight'

        def weight(edges, sources, targets):
            return edges['syn_weight'].to_numpy() + sources['scale'].to_numpy() + targets['scale'].to_numpy()

        source_nodes = pd.DataFrame({'scale': [5, 6]}, index=[11, 22])
        target_nodes = pd.DataFrame({'scale': [10, 20]}, index=[44, 55])
        node_tables = {'source': source_nodes, 'target': target_nodes}
        network = SimpleNamespace(py_function_caches=py_modules, get_nodes_df=node_tables.__getitem__)
        types = EdgeTypesTable()
        types.add_table(pd.DataFrame({
            'edge_type_id': [10, 20],
            'model_template': ['static_synapse', 'static_synapse'],
            'dynamics_params': [{}, {}],
            'weight_function': [None, weight_name],
        }))

        with h5py.File('edge-batch.h5', 'w', driver='core', backing_store=False) as data:
            edges = data.create_group('edges/point_edges')
            edges.create_dataset('source_node_id', data=[11, 22, 22, 22]).attrs['node_population'] = 'source'
            edges.create_dataset('target_node_id', data=[44, 55, 55, 44]).attrs['node_population'] = 'target'
            edges['edge_type_id'] = [20, 10, 10, 20]
            edges['edge_group_id'] = [0, 1, 0, 0]
            edges['edge_group_index'] = [2, 0, 0, 2]
            edges['0/syn_weight'] = [3.0, 90.0, 2.0]
            edges['0/nsyns'] = [2, 9, 1]
            edges['0/delay'] = [2.0, 9.0, 3.0]
            edges['1/syn_weight'] = [5.0]
            edges['1/delay'] = [1.0]
            population = EdgePopulation('point_edges', edges, types)
            group = population.get_group(0)
            adaptor = PointEdgeAdaptor(network)
            with patch.dict(py_modules._PyModules__syn_weights, {weight_name: weight}):
                plain, weighted = adaptor.get_batches(group)
            np.testing.assert_array_equal(plain.source_node_ids, [22])
            np.testing.assert_array_equal(plain.nest_params['weight'], [6.0])
            np.testing.assert_array_equal(plain.nest_params['delay'], [2.0])
            np.testing.assert_array_equal(weighted.source_node_ids, [11, 22])
            np.testing.assert_array_equal(weighted.target_node_ids, [44, 44])
            np.testing.assert_array_equal(weighted.nest_params['weight'], [17.0, 18.0])
            np.testing.assert_array_equal(weighted.nest_params['delay'], [3.0, 3.0])
            other, = adaptor.get_batches(population.get_group(1))
            np.testing.assert_array_equal(other.nest_params['weight'], [5.0])
            np.testing.assert_array_equal(other.nest_params['delay'], [1.0])


if __name__ == '__main__':
    unittest.main()
