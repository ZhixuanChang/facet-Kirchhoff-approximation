"""A repaired-input report must reject mixed or incomplete acquisitions."""
from copy import deepcopy
import pytest
from s_bvh_campaign.rerun_summary import validate_run


def records():
    source = dict(source_revision='fixed', runtime_source_sha256={'geometry.py':'new'},
                  binary_sha256='cuda', build_manifest_sha256='build', source_dirty=False)
    expected = dict(source=source, contract_sha256='contract', mesh_sha256='mesh',
                    runner_sha256='runner', order=24, algorithm='auto', scope='target')
    actual = deepcopy(expected)
    actual.update(status='completed', identity_stable=True)
    return actual, expected


def test_completed_matching_run_is_accepted():
    actual, expected = records()
    validate_run(actual, expected)


@pytest.mark.parametrize('change', ['failed','unstable','source','dirty','binary','mesh','contract','runner','order','algorithm'])
def test_ineligible_run_is_rejected(change):
    actual, expected = records()
    if change=='failed': actual['status']='failed'
    elif change=='unstable': actual['identity_stable']=False
    elif change=='source': actual['source']['runtime_source_sha256']['geometry.py']='old'
    elif change=='dirty': actual['source']['source_dirty']=True
    elif change=='binary': actual['source']['binary_sha256']='other'
    elif change=='order': actual['order']=16
    elif change=='algorithm': actual['algorithm']='bvh'
    else: actual[change+'_sha256']='other'
    with pytest.raises(ValueError):
        validate_run(actual, expected)
