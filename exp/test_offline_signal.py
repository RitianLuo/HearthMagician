"""Run with python exp/test_offline_signal.py [trainer-exp-directory]."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
import offline_signal as s

if __name__ == '__main__' and len(sys.argv) == 2 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, sys.argv.pop())
import test_ppo_ddp as fixture


class Diagnostic(unittest.TestCase):
    def test_signal(self):
        g = torch.ones(16, 16)
        strong = s.summarize(g, [1.] * 16)
        self.assertEqual(strong['status'], 'signal_above_noise')
        self.assertEqual(strong['direction'], 'still_downhill')
        self.assertEqual(s.summarize(g, [-1.] * 16)['direction'], 'opposed')
        self.assertEqual(s.summarize(g * 0)['status'], 'inactive')
        self.assertEqual(s.summarize(torch.eye(16))['status'], 'uncertain')
        x = torch.tensor([[1., -1.] * 8]).T
        self.assertLess(s.summarize(x @ x.T)['signal_power'], 0)
        self.assertEqual(s.summarize(torch.diag(torch.arange(16).lt(3).float()))['status'], 'sparse')

    def test_fixed(self):
        ta = fixture.ta
        model = ta.AutoStoneNet(1, ta.AutoConfig(**fixture.CONFIG))
        before = {k:v.clone() for k,v in model.state_dict().items()}
        r = s.probe(ta, model, {}, fixture.ppo_args(), [fixture.synthetic_games()]*4)
        self.assertIn('action_head', r['modules'])
        self.assertTrue(all(torch.equal(before[k],v) for k,v in model.state_dict().items()))

    def test_cli(self):
        ta = fixture.ta
        model = ta.AutoStoneNet(1, ta.AutoConfig(**fixture.CONFIG, value_menu=True, effect_labels=11))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ckpts = [str(root/f'{i}.pt') for i in range(3)]
            for path in ckpts:
                with torch.no_grad():
                    model.pol_head1.weight.add_(.001)
                ta.save_checkpoint(path, model, {})
            file = root/'games.jsonl'
            file.write_text(''.join(json.dumps(g)+'\n' for g in fixture.synthetic_games()*2))
            out = root/'report.json'
            with patch.object(sys, 'argv', ['probe', *ckpts, '--rollouts', str(file),
                    '--batches','4','--games','1','--out',str(out)]):
                s.main()
            r = json.loads(out.read_text())
            self.assertEqual(len(set(r['deals'])),4)
            self.assertGreater(r['movement']['action_head'][1]['cosine_previous'],.999)
            for k in ('value_menu', 'action_head'):
                self.assertIn(k,r['modules'])


if __name__ == '__main__':
    unittest.main()
