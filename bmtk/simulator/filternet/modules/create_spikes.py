import os
import numpy as np
import random
from .base import SimModule
from bmtk.utils.reports.spike_trains import SpikeTrains, sort_order_lu
from bmtk.utils.io.ioutils import bmtk_world_comm
from bmtk.simulator.filternet.io_tools import io


class SpikesGenerator(SimModule):
    def __init__(self, spikes_file_csv=None, spikes_file=None, spikes_file_nwb=None, tmp_dir='output',
                 sort_order='node_id', compression='gzip', clean_temp_files=True):
        def _get_file_path(file_name):
            if file_name is None or os.path.isabs(file_name):
                return file_name

            else:
                rel_tmp = os.path.realpath(tmp_dir)
                rel_fname = os.path.realpath(file_name)
                if not rel_fname.startswith(rel_tmp):
                    return os.path.join(tmp_dir, file_name)
                else:
                    return file_name

        self._csv_fname = _get_file_path(spikes_file_csv)
        self._save_csv = spikes_file_csv is not None

        self._h5_fname = _get_file_path(spikes_file)
        self._save_h5 = spikes_file is not None
        self._compression = compression

        self._nwb_fname = _get_file_path(spikes_file_nwb)
        self._save_nwb = spikes_file_nwb is not None

        self._tmpdir = tmp_dir
        self._clean_temp_files = clean_temp_files

        # self._spike_writer = SpikeTrainWriter(tmp_dir=tmp_dir)
        self._spike_writer = SpikeTrains(cache_dir=tmp_dir)
        self._sort_order = sort_order_lu[sort_order]
        self._runtime_gid = bmtk_world_comm.global_uuid(default='filternet')

    def save(self, sim, cell, times, rates):
        times_ms = np.asarray(times) * 1000.0
        start = float(np.min(times_ms)) if len(times_ms) else 0.0
        end = float(np.max(times_ms)) if len(times_ms) else 0.0
        spike_trains = np.array(f_rate_to_spike_train(
            times_ms, rates, int(np.random.randint(10000)), start, end, 0.1))

        self._spike_writer.add_spikes(node_ids=cell.gid, timestamps=spike_trains, population=cell.population)

    def finalize(self, sim):
        io.log_debug('Writing spikes to file(s)...')
        self._spike_writer.flush()

        if self._save_csv:
            self._spike_writer.to_csv(self._csv_fname, sort_order=self._sort_order)

        if self._save_h5:
            self._spike_writer.to_sonata(self._h5_fname, sort_order=self._sort_order, compression=self._compression)

        if self._save_nwb:
            self._spike_writer.to_nwb(self._nwb_fname, sort_order=self._sort_order)

        self._spike_writer.close()
        io.log_debug('Writing spikes to file(s)... done.')


def f_rate_to_spike_train(t, f_rate, random_seed, t_window_start, t_window_end, p_spike_max):
    """Sample intervals wholly inside [t_window_start, t_window_end] using left-endpoint rates.

    Firing rates are in Hz; input and output times are in ms.
    """
    spike_times = []
    rng = random.Random(random_seed)

    N_bins = 1
    for k in range(0, len(f_rate) - 1):
        t_k = t[k]
        t_k_1 = t[k + 1]
        if (t_k >= t_window_start) and (t_k_1 <= t_window_end):
            delta_t = t_k_1 - t_k
            av_N_spikes = f_rate[k] / 1000.0 * delta_t

            if av_N_spikes > 0:
                if av_N_spikes <= p_spike_max:
                    N_bins = 1
                else:
                    N_bins = int(np.ceil(av_N_spikes / p_spike_max))

            t_base = t[k]
            t_bin = 1.0 * delta_t / N_bins
            p_spike_bin = 1.0 * av_N_spikes / N_bins
            for _ in range(N_bins):
                if rng.random() < p_spike_bin:
                    spike_times.append(t_base + rng.random() * t_bin)

                t_base += t_bin

    return spike_times