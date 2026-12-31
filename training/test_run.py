"""Check launch arguments without reserving GPUs or downloading a checkpoint."""
from pathlib import Path

import pytest
import yaml

from run import training_command


@pytest.fixture
def config():
    recipe = Path(__file__).with_name("ema1301.yaml")
    return yaml.safe_load(recipe.read_text(encoding="utf-8"))


@pytest.mark.parametrize("gpus,accumulate", [(1, 8), (2, 4), (3, 3), (4, 2), (8, 1)])
def test_global_budget(config, gpus, accumulate):
    ppo = config["ppo"]
    cmd = training_command(ppo, gpus, config["ddp"])

    def option(name):
        assert cmd.count(name) == 1
        return cmd[cmd.index(name) + 1]

    seeds = int(option("--rollout-seeds"))
    assert seeds == (2046 if gpus == 3 else 2048)
    assert int(option("--first")) + 1301 * seeds == 71426750
    assert int(option("--batch-decisions")) == 8192
    assert option("--ema-keep-every") == "1"
    assert float(option("--lr")) == 7.5e-6
    assert int(option("--accumulate")) == accumulate
    assert ppo["accumulate"] == 8
    if gpus == 1:
        assert "--ddp" not in cmd and "torch.distributed.run" not in cmd
        assert option("--workers") == "128"
    else:
        assert cmd[1:6] == ["-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                            f"--nproc-per-node={gpus}"]
        assert cmd[7:9] == ["ppo", "--ddp"]
        assert int(option("--batch-games")) == 4 * gpus
        assert option("--workers") == "256"
        assert option("--rollout-procs") == "6"
        assert option("--inference-servers") == "3"
        assert option("--encode-procs") == "8"
        assert option("--overlap-rollouts") == "1"


def test_reject_invalid_settings(config):
    ppo = config["ppo"]
    with pytest.raises(ValueError, match="rollout_seeds"):
        training_command(dict(ppo, rollout_seeds=2), 4)
    with pytest.raises(ValueError, match="batch_games"):
        training_command(dict(ppo, batch_games=2), 4)
    with pytest.raises(ValueError, match="ddp"):
        training_command(ppo, 4, {"iterations": 100})
