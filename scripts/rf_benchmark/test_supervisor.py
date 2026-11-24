"""Exercise real exits/receipts; no signal is silently classified as OOM."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rf_benchmark import supervisor as s


class SupervisorTests(unittest.TestCase):
    def test_minus9_without_kernel_evidence_is_unclassified(self):
        self.assertEqual(s.classify_failure(-9,''),'killed_unclassified')
        self.assertEqual(s.classify_failure(-9,'',host_oom=True),'host_oom')

    def test_budget_rejection_and_queue_error_distinct(self):
        self.assertEqual(s.classify_failure(1,'_V2BudgetError: budget'),'workspace_rejected')
        self.assertEqual(s.classify_failure(1,'clFinish INVALID_COMMAND_QUEUE'),'opencl_error')
        self.assertEqual(s.classify_failure(1,'CUDA_ERROR_OUT_OF_MEMORY'),'device_oom')

    def test_partial_receipt_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); (p/'receipt.json').write_text(json.dumps({'status':'completed'}))
            self.assertFalse(s.receipt_valid(p))

    def test_worker_zero_exit_without_outputs_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=s.run_worker([sys.executable,'-c','pass'],Path(tmp)/'run',sample_gpu=False)
            self.assertEqual(r['status'],'incomplete_output')
            self.assertTrue((Path(tmp)/'run'/'receipt.json').exists())

    def test_real_worker_failure_and_timeout_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=s.run_worker([sys.executable,'-c',"raise RuntimeError('_V2BudgetError')"],
                           Path(tmp)/'fail',sample_gpu=False)
            self.assertEqual(r['status'],'workspace_rejected')
            r=s.run_worker([sys.executable,'-c','import time;time.sleep(10)'],
                           Path(tmp)/'timeout',limit_seconds=.1,sample_gpu=False)
            self.assertEqual(r['status'],'timeout')

    def test_completed_receipt_binds_worker_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'good';p.mkdir()
            script="""import numpy as np,json,hashlib
from pathlib import Path
p=Path(__import__('sys').argv[1]);np.savez(p/'response.npz',H_sc=np.zeros((32,149)),D_sc=np.zeros((32,256)))
(p/'result.json').write_text(json.dumps({'status':'completed','response_sha256':hashlib.sha256((p/'response.npz').read_bytes()).hexdigest()}))
"""
            r=s.run_worker([sys.executable,'-c',script,str(p)],p,sample_gpu=False)
            self.assertEqual(r['status'],'completed')
            self.assertTrue(s.receipt_valid(p))
            (p/'response.npz').write_bytes(b'corrupt')
            self.assertFalse(s.receipt_valid(p))


if __name__=='__main__': unittest.main()
