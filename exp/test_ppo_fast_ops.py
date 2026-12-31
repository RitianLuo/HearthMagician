import unittest
import torch

import train_autostone as ta
from test_ppo_ddp import FLAT, synthetic_games


class FastOpsTest(unittest.TestCase):
    def compare(self, specials, card_options=False):
        torch.manual_seed(19)
        model = ta.AutoStoneNet(4, ta.AutoConfig(**FLAT, value_menu=True, mull_head=True, use_delta_head=True,
                                                 card_options=card_options)).eval()
        if card_options:
            for layer in (model.option_proj, model.half_proj, model.card_delta):
                torch.nn.init.normal_(layer.weight, std=.3)
            model.option_ids[1] = torch.tensor([2, 3])
        model.token_bucket_rows = 3
        torch.nn.init.normal_(model.value_menu.weight, std=.1)
        torch.nn.init.normal_(model.mull_head[-1].weight, std=.1)
        samples = synthetic_games()[0]["Steps"]
        for i, sample in enumerate(samples):
            sample["State"]["Tokens"] = [
                dict(CardId="A", Zone=3, Slot=j, Attrs=[.4], CompIds=["B","C"] if specials and j == 0 else [],
                     CompRoles=[2, 2] if card_options else [1, 2]) for j in range(i % 3 + 1)]
            sample["Actions"] = [dict(sample["Actions"][0], SourceTokenIdx=1, ChooseOne=j % (3 if card_options else 2),
                                      ActionType=ta.MULLIGAN_ACTION if specials and i == 1 else 0)
                                 for j in range(i % 4 + 1)]
        samples[-1]["Actions"] = []
        vocab = {"A":1, "B":2, "C":3}
        batch = ta.pack_states([ta.encode_state(s, vocab, config=model.config) for s in samples],
                               "cpu", config=model.config)
        def run(ops):
            model.zero_grad(set_to_none=True)
            model.ppo_fast_ops = ops
            out = model(batch, return_aux=True)
            values = [out["policy_logits"][batch["act_mask"]], out["value_logit"],
                      out["pred_delta6"][batch["act_mask"]]]
            sum(v.square().sum() for v in values).backward()
            return [x.detach() for x in values], {k:p.grad for k,p in model.named_parameters()}
        baseline = run(())
        for mode in ("actions,sparse,buckets", "components,split", "actions,split,sparse,buckets"):
            with self.subTest(mode=mode):
                torch.testing.assert_close(run(ta.parse_ppo_fast_ops(mode)), baseline, atol=2e-5, rtol=2e-4)
        if card_options:
            self.assertGreater(min(baseline[1][name].abs().max() for name in ("option_proj.weight", "half_proj.weight")), 0)

    def test_mulligan_menu_and_components(self):
        self.compare(True)

    def test_card_options(self):
        self.compare(True, card_options=True)

    def test_no_components_or_mulligan(self):
        self.compare(False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
