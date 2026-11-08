"""审核路由和冻结证据的回归检查，不运行仿真。"""
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).parents[1] / 'tasks/tools/real2sim_review/workflow.py'
spec = importlib.util.spec_from_file_location('review_workflow', MODULE)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


class ReviewV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name).resolve()
        self.bundle = self.run / 'bundle'
        self.bundle.mkdir()
        self.key = 'toaster_v2/ep000001'
        self.clip = {'task': 'toaster_v2', 'clip': 'ep000001', 'span': [10, 40],
                     'frames': 50, 'video': 'video.mp4'}
        w.write(self.bundle / 'manifest.json', {'clips': [self.clip]})
        (self.bundle / 'video.mp4').write_bytes(b'input version')
        (self.run / 'frame.jpg').write_bytes(b'frozen evidence')
        self.item = {'verdict': 'ok', 'evidence': {'files': ['frame.jpg']}}
        self.proposal = {'items': {self.key: self.item}}
        self.meta = {'bundle': str(self.bundle)}
        w.write(self.run / 'fragment.json', {'schema': 'real2sim-review-proposals-v1', 'items': {self.key: self.item}})
        self.a = {'schema': 'real2sim-review-visual-record-v2', 'key': self.key, 'role': 'A', 'stage': 'initial',
                  'agent_id': '/root/a', 'model': 'gpt-6.1-terra', 'reasoning_effort': 'medium',
                  'fragment': self.ref('fragment.json'), 'checked_files': {'frame.jpg': w.digest(self.run / 'frame.jpg')},
                  'evidence_sha256': {'frame.jpg': w.digest(self.run / 'frame.jpg')},
                  'input_sha256': {'manifest': w.digest(self.bundle / 'manifest.json'), 'video': w.digest(self.bundle / 'video.mp4')},
                  'coverage': [{'video_start': 0, 'video_end': 49, 'real_start': 10, 'real_end': 40}],
                  'findings': ['检查完成'], 'checks_complete': True, 'incomplete_checks': [], 'unresolved_questions': [],
                  'handoffs': [], 'conclusion': 'ok'}
        w.write(self.run / 'a.json', self.a)
        self.decision = {'decision': 'accept', 'route': 'a_ok', 'b_not_called': True,
                         'initial_reviews': [self.ref('a.json')], 'visual_reviews': []}
        self.ledger = {'entries': [{'key': self.key, 'role': 'A', 'agent_id': '/root/a', 'record': 'a.json'},
                                   {'key': self.key, 'role': 'B', 'agent_id': '/root/b', 'record': 'b.json'}]}
        w.write(self.run / 'dispatch.json', self.ledger)

    def ref(self, name):
        return {'path': name, 'sha256': w.digest(self.run / name)}

    def validate(self):
        w.validate_v2(self.run, self.meta, self.proposal, {self.key: self.decision})

    def update_a(self):
        w.write(self.run / 'a.json', self.a)
        self.decision['initial_reviews'] = [self.ref('a.json')]

    def test_a_ok(self):
        self.validate()

    def test_b_required(self):
        self.decision['route'] = 'a_then_b'
        with self.assertRaisesRegex(ValueError, '缺少B'):
            self.validate()

    def test_stale_evidence(self):
        (self.run / 'frame.jpg').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '哈希失配'):
            self.validate()

    def test_stale_fragment(self):
        w.write(self.run / 'fragment.json', {'changed': True})
        with self.assertRaisesRegex(ValueError, '哈希失配'):
            self.validate()

    def test_wrong_item(self):
        self.item['verdict'] = 'fix'
        with self.assertRaisesRegex(ValueError, '片段与提案不一致'):
            self.validate()

    def test_incomplete_coverage(self):
        self.a['coverage'][0]['video_start'] = 5
        self.update_a()
        with self.assertRaisesRegex(ValueError, '缺口'):
            self.validate()

    def test_missing_report(self):
        (self.run / 'a.json').unlink()
        with self.assertRaisesRegex(ValueError, '证据缺失'):
            self.validate()

    def test_ab_independence(self):
        b = copy.deepcopy(self.a)
        b.update(role='B', stage='visual_review', model='gpt-6.1-sol', agent_id='/root/b', conclusion='accept', note='独立检查')
        w.write(self.run / 'b.json', b)
        self.decision.update(route='a_then_b', visual_reviews=[self.ref('b.json')])
        self.validate()
        b['agent_id'] = '/root/a'
        self.ledger['entries'][1]['agent_id'] = '/root/a'
        w.write(self.run / 'dispatch.json', self.ledger)
        w.write(self.run / 'b.json', b)
        self.decision['visual_reviews'] = [self.ref('b.json')]
        with self.assertRaisesRegex(ValueError, '不能同人'):
            self.validate()

    def test_input_version(self):
        (self.bundle / 'video.mp4').write_bytes(b'new version')
        with self.assertRaisesRegex(ValueError, '输入版本'):
            self.validate()

    def test_extra_media_hash_is_checked(self):
        self.a['checked_files'] = {'frame.jpg': w.digest(self.run / 'frame.jpg')}
        (self.run / 'extra.jpg').write_bytes(b'extra')
        self.a['extra_checked_files'] = {'extra.jpg': w.digest(self.run / 'extra.jpg')}
        self.update_a()
        self.validate()
        (self.run / 'extra.jpg').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '补充审图证据哈希失配'):
            self.validate()


    def test_merge_rejects_concurrent_label_change(self):
        from types import SimpleNamespace
        self.clip.update(real_dataset="toaster_v21", real_episode=1, level=None, labels=[])
        self.item.update(task="toaster_v2", clip="ep000001", real_dataset="toaster_v21", real_episode=1,
                         level=None, auto_labels=[], note="动作合理", tags=[], fixes=[])
        self.item["evidence"].update(real_outcome="完成", sim_outcome="完成", reason="已检查", confidence="high", frames=[10])
        w.write(self.bundle / "manifest.json", {"clips": [self.clip]})
        w.write(self.run / "fragment.json", {"schema": "real2sim-review-proposals-v1", "items": {self.key: self.item}})
        self.a["fragment"] = self.ref("fragment.json")
        self.a["input_sha256"]["manifest"] = w.digest(self.bundle / "manifest.json")
        self.update_a()
        self.proposal.update(schema="real2sim-review-proposals-v1", batch="batch_001")
        w.write(self.run / "proposal.json", self.proposal)
        self.meta.update(manifest_sha256=w.digest(self.bundle / "manifest.json"), task="toaster_v2",
                         batches=["batch_001"], labels_baseline={"items": {}})
        w.write(self.run / "run.json", self.meta)
        w.write(self.run / "batches/batch_001.json", {"assigned_keys": [self.key]})
        self.decision.update(reviewer="parent", note="文本终审通过")
        w.write(self.run / "review.json", {"schema": "real2sim-review-approvals-v2", "batch": "batch_001",
                "proposal_sha256": w.digest(self.run / "proposal.json"), "items": {self.key: self.decision}})
        # 原批次另有未处理条目；只有显式keys允许部分提案。
        w.write(self.run / "batches/batch_001.json", {"assigned_keys": [self.key, "toaster_v2/ep000002"]})
        subset = SimpleNamespace(run=self.run, proposal=self.run / "proposal.json", keys=[self.key])
        w.checked(subset)
        subset.keys = ["toaster_v2/ep999999"]
        with self.assertRaisesRegex(ValueError, "不属于本批次"):
            w.checked(subset)
        original = {"items": {self.key: {"verdict": "fix", "note": "其他审核已更新"}}}
        w.write(self.bundle / "labels.json", original)
        args = SimpleNamespace(run=self.run, proposal=self.run / "proposal.json", review=self.run / "review.json", apply=True, keys=[self.key])
        with self.assertRaisesRegex(ValueError, "已被修改"):
            w.merge(args)
        self.assertEqual(w.read(self.bundle / "labels.json"), original)
        # 读入之后、写回之前网页又保存了一次：按读入那份内容的哈希拦下，不覆盖对方。
        w.write(self.bundle / "labels.json", {"items": {}})
        concurrent = {"items": {"toaster_v2/ep000002": {"verdict": "drop"}}}

        def save_during_merge(*_args, **_kwargs):
            w.write(self.bundle / "labels.json", concurrent)

        w.print = save_during_merge
        self.addCleanup(lambda: delattr(w, "print"))
        with self.assertRaisesRegex(ValueError, "读入后labels发生变化"):
            w.merge(args)
        self.assertEqual(w.read(self.bundle / "labels.json"), concurrent)


if __name__ == '__main__':
    unittest.main()
