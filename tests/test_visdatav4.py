################################################################################
# Copyright (c) 2018-2022,2025, National Research Foundation (SARAO)
#
# Licensed under the BSD 3-Clause License (the "License"); you may not use
# this file except in compliance with the License. You may obtain a copy
# of the License at
#
#   https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

"""Tests for :py:mod:`katdal.visdatav4`."""

import shutil
import tempfile

import katsdptelstate
import pytest

from katdal.chunkstore_npy import NpyFileChunkStore
from katdal.datasources import TelstateDataSource
from katdal.visdatav4 import VisibilityDataV4

from test_datasources import SYNC_TIME, make_fake_data_source


class TestVisibilityDataV4:
    def setup_method(self):
        self.tempdir = tempfile.mkdtemp()
        self.store = NpyFileChunkStore(self.tempdir)
        self.telstate = katsdptelstate.TelescopeState()

    def teardown_method(self):
        shutil.rmtree(self.tempdir)

    @pytest.mark.parametrize(
        'band,spfc_key,spfc_value,rsc_serial,expected',
        [
            ('l', 'e117_spfc_serialNumbers_2', 'SPF2:4A1014', None, 'l.4A1014'),
            ('s', 'e117_spfc_serialNumbers_3', 'SPF3:4F1024', None, 's.4F1024'),
            ('l', 'e117_spfc_serialNumbers_2', '4F1024', None, 'l.4F1024'),
            ('l', 'e117_spfc_serialNumbers_2', '', 4014, 'l.4014'),
            ('l', 'e117_spfc_serialNumbers_2', 'SPF2:', None, 'l.0'),
        ],
    )
    def test_spfc_receiver_serial_numbers(self, band, spfc_key, spfc_value, rsc_serial, expected):
        self.telstate['sub_band'] = band
        self.telstate['sub_product'] = 'c856M4k'
        self.telstate['obs_params'] = {}
        self.telstate['sub_pool_resources'] = 'e117'
        self.telstate['e117_observer'] = 'e117, -30:42:39.8, 21:26:38.0, 1035.0, 13.5, 0.0, 0.0, 0.0'
        self.telstate[spfc_key] = spfc_value
        if rsc_serial is not None:
            self.telstate[f'e117_rsc_rx{band}_serial_number'] = rsc_serial
        view, cbid, sn, _, _ = make_fake_data_source(self.telstate, self.store, (5, 16, 40))
        self.telstate.add('obs_activity', 'track', ts=SYNC_TIME)
        self.telstate.add('cbf_target', 'AZEL, 0, 0', ts=SYNC_TIME)
        data_source = TelstateDataSource(view, cbid, sn, chunk_store=self.store)
        dataset = VisibilityDataV4(data_source)
        assert dataset.receivers['e117'] == expected
