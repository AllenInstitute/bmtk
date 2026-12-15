import h5py
import numpy as np
import pandas as pd

from bmtk.utils.sonata.population import EdgePopulation
from bmtk.utils.sonata.types_table import EdgeTypesTable


def test_edge_group_values_and_dataframe_follow_group_index():
    types = EdgeTypesTable()
    types.add_table(pd.DataFrame({
        'edge_type_id': [10, 20],
        'model_template': ['static_synapse', 'static_synapse'],
        'syn_weight': [100.0, 200.0],
        'nsyns': [1, 2],
    }))

    with h5py.File('edge-group-index.h5', 'w', driver='core', backing_store=False) as data:
        edges = data.create_group('edges/test_edges')
        edges.create_dataset('source_node_id', data=[11, 22, 22, 22]).attrs['node_population'] = 'source'
        edges.create_dataset('target_node_id', data=[44, 55, 55, 44]).attrs['node_population'] = 'target'
        edges['edge_type_id'] = [20, 10, 10, 20]
        edges['edge_group_id'] = [0, 1, 0, 0]
        edges['edge_group_index'] = [2, 0, 0, 2]
        edges['0/syn_weight'] = [3.0, 90.0, 2.0]
        edges['0/delay'] = [2.0, 9.0, 3.0]
        edges['0/pos'] = [[1.0, 2.0], [9.0, 9.0], [3.0, 4.0]]
        edges['1/syn_weight'] = [5.0]
        edges['1/delay'] = [1.0]

        population = EdgePopulation('test_edges', edges, types)
        group = population.get_group(0)
        np.testing.assert_array_equal(group.get_values('syn_weight'), [2.0, 3.0, 2.0])
        np.testing.assert_array_equal(group.get_values('delay'), [3.0, 2.0, 3.0])
        np.testing.assert_array_equal(group.get_values('pos'), [[3.0, 4.0], [1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_array_equal(group.get_values('syn_weight', all_rows=True), [3.0, 90.0, 2.0])

        df = group.to_dataframe()
        np.testing.assert_array_equal(df['syn_weight'], [2.0, 3.0, 2.0])
        np.testing.assert_array_equal(df['delay'], [3.0, 2.0, 3.0])
        np.testing.assert_array_equal(df['pos.0'], [3.0, 1.0, 3.0])
        np.testing.assert_array_equal(df['pos.1'], [4.0, 2.0, 4.0])
        np.testing.assert_array_equal(df['nsyns'], [2, 1, 2])
