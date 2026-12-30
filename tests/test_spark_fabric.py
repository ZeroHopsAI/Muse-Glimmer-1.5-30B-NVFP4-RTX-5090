import tempfile
import unittest
from pathlib import Path

from spark.fabric import check

DEVICES = {
    "rocep1s0f0": "enp1s0f0np0",
    "rocep1s0f1": "enp1s0f1np1",
    "roceP2p1s0f0": "enP2p1s0f0np0",
    "roceP2p1s0f1": "enP2p1s0f1np1",
}
ADDRESSES = (
    ("10.100.227.2", "10.100.224.1", "10.101.227.2", "10.101.224.1"),
    ("10.100.225.1", "10.100.224.2", "10.101.225.1", "10.101.224.2"),
    ("10.100.225.2", "10.100.226.1", "10.101.225.2", "10.101.226.1"),
    ("10.100.227.1", "10.100.226.2", "10.101.227.1", "10.101.226.2"),
)


class SparkFabricTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.infiniband = Path(temp.name)

    def fixture(self, rank):
        interfaces = {}
        for (hca, netdev), address in zip(DEVICES.items(), ADDRESSES[rank]):
            for name, value in {
                "state": "4: ACTIVE",
                "phys_state": "5: LinkUp",
                "rate": "200 Gb/sec (2X NDR)",
                "link_layer": "Ethernet",
                "gid_attrs/ndevs/3": netdev,
                "gid_attrs/types/3": "RoCE v2",
                "gids/3": f"::ffff:{address}",
            }.items():
                path = self.infiniband / hca / "ports/1" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value + "\n")
            interfaces[netdev] = {
                "flags": ["UP", "LOWER_UP"],
                "addr_info": [{"local": address, "prefixlen": 24}],
            }
        return interfaces

    def test_exact_topology_for_every_rank(self):
        for rank in range(len(ADDRESSES)):
            with self.subTest(rank=rank):
                self.assertEqual(check(rank, self.infiniband, self.fixture(rank)), [])

    def test_wrong_rank_fails(self):
        interfaces = self.fixture(1)
        self.assertIn("enp1s0f1np1: expected 10.100.224.1/24", check(0, self.infiniband, interfaces))

    def test_wrong_prefix_and_no_carrier_fail(self):
        interfaces = self.fixture(0)
        interfaces["enP2p1s0f0np0"]["flags"] = ["UP"]
        interfaces["enP2p1s0f0np0"]["addr_info"][0]["prefixlen"] = 16
        problems = check(0, self.infiniband, interfaces)
        self.assertIn("enP2p1s0f0np0: expected 10.101.227.2/24", problems)
        self.assertTrue(any("enP2p1s0f0np0" in problem and "carrier" in problem for problem in problems))

    def test_wrong_gid_and_speed_fail(self):
        interfaces = self.fixture(0)
        port = self.infiniband / "roceP2p1s0f1/ports/1"
        (port / "gids/3").write_text("::ffff:10.100.224.1\n")
        (port / "gid_attrs/types/3").write_text("IB/RoCE v1\n")
        (port / "rate").write_text("100 Gb/sec (1X NDR)\n")
        problems = check(0, self.infiniband, interfaces)
        self.assertTrue(any("gids/3" in problem for problem in problems))
        self.assertTrue(any("RoCE v2" in problem for problem in problems))
        self.assertTrue(any("200 Gb/s" in problem for problem in problems))

    def test_missing_gid_fails(self):
        interfaces = self.fixture(0)
        (self.infiniband / "rocep1s0f0/ports/1/gids/3").unlink()
        self.assertTrue(any("gids/3" in problem for problem in check(0, self.infiniband, interfaces)))
