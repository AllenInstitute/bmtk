import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from bmtk.simulator.filternet.modules import create_spikes


class SpikeGenerationTest(unittest.TestCase):
    def test_silent_start_and_rng_isolation(self):
        state = random.getstate()
        spikes = create_spikes.f_rate_to_spike_train([0, 10, 20], [0, 90, 90], 1, 0, 20, .95)
        self.assertEqual(len(spikes), 1)
        self.assertAlmostEqual(spikes[0], 17.63774618976614)
        self.assertEqual(random.getstate(), state)

    def test_silent_clip(self):
        self.assertEqual(create_spikes.f_rate_to_spike_train([0, 10, 20], [0, 0, 0], 1, 0, 20, .1), [])

    def test_positive_silent_positive_preserves_rng_draws(self):
        spikes = create_spikes.f_rate_to_spike_train([0, 10, 20, 30], [200, 0, 200, 0], 1, 0, 30, 0.5)
        self.assertTrue(any(abs(spike - 21.905700206144854) < 1e-12 for spike in spikes))

    def test_partial_window_edges_are_excluded(self):
        spikes = create_spikes.f_rate_to_spike_train([0, 10, 20, 30], [90] * 4, 1, 5, 25, .95)
        self.assertEqual(len(spikes), 1)
        self.assertAlmostEqual(spikes[0], 18.47433736937233)

    def test_save_uses_one_seed_without_fallback(self):
        module = create_spikes.SpikesGenerator.__new__(create_spikes.SpikesGenerator)
        module._spike_writer = Mock()
        cell = SimpleNamespace(gid=3, population='lgn')
        with patch.object(np.random, 'randint', return_value=1) as seed:
            module.save(None, cell, np.array([0.0, .01, .02]), [0, 90, 0])
        seed.assert_called_once_with(10000)
        result = module._spike_writer.add_spikes.call_args.kwargs
        self.assertEqual(result['node_ids'], 3)
        self.assertEqual(result['population'], 'lgn')
        timestamps = result['timestamps']
        self.assertEqual(len(timestamps), 1)
        self.assertTrue(10 <= timestamps[0] < 20)


if __name__ == '__main__':
    unittest.main()
