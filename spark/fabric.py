"""Check this rank's switchless RoCE fabric without modifying its settings."""

import argparse
import ipaddress
import json
import re
import subprocess
import sys
from pathlib import Path

INTERFACES = (
    ("rocep1s0f0", "enp1s0f0np0", 100, 0),
    ("rocep1s0f1", "enp1s0f1np1", 100, 1),
    ("roceP2p1s0f0", "enP2p1s0f0np0", 101, 0),
    ("roceP2p1s0f1", "enP2p1s0f1np1", 101, 1),
)
# Local p0 and p1 endpoints, indexed by zero-based rank.
ENDPOINTS = (("227.2", "224.1"), ("225.1", "224.2"), ("225.2", "226.1"), ("227.1", "226.2"))


def check(rank, infiniband, interfaces):
    problems = []
    for hca, netdev, lane, port_number in INTERFACES:
        ipv4 = f"10.{lane}.{ENDPOINTS[rank][port_number]}"
        interface = interfaces.get(netdev, {})
        if not {"UP", "LOWER_UP"} <= set(interface.get("flags", [])):
            problems.append(f"{netdev}: expected an up Ethernet interface with carrier")
        if not any(
            address.get("local") == ipv4 and address.get("prefixlen") == 24
            for address in interface.get("addr_info", [])
        ):
            problems.append(f"{netdev}: expected {ipv4}/24")

        port = infiniband / hca / "ports/1"
        expected = {
            "state": "4: ACTIVE",
            "phys_state": "5: LinkUp",
            "link_layer": "Ethernet",
            "gid_attrs/ndevs/3": netdev,
            "gid_attrs/types/3": "RoCE v2",
            "gids/3": ipaddress.IPv6Address(f"::ffff:{ipv4}"),
        }
        try:
            rate = (port / "rate").read_text().split()
            if rate[:2] != ["200", "Gb/sec"]:
                problems.append(f"{hca}: expected 200 Gb/s, found {' '.join(rate)}")
            for field, value in expected.items():
                actual = (port / field).read_text().strip()
                if field == "gids/3":
                    actual = ipaddress.IPv6Address(actual)
                if actual != value:
                    problems.append(f"{hca} port 1 {field}: expected {value}, found {actual}")
        except (OSError, ValueError) as error:
            problems.append(f"{hca} port 1: {error}")
    return problems


def command(*args):
    return subprocess.check_output(args, text=True, timeout=15).strip()


def require(condition, message):
    if not condition:
        sys.exit(message)


def check_host(cfg, interfaces):
    nic = interfaces.get(cfg["iface"], {})
    require("LOWER_UP" in nic.get("flags", []) and any(
        addr["local"] == cfg["host"] for addr in nic.get("addr_info", [])
    ), f'{cfg["host"]} is not active on {cfg["iface"]}')
    require(Path("/dev/infiniband").is_dir(), "/dev/infiniband is missing")

    name = cfg["name"]
    require(not command("docker", "ps", "-aq", "--filter", f"name=^/{name}$"),
            f"Container name {name} is already in use")

    running = command("docker", "ps", "-q").split()
    if running:
        for container in json.loads(command("docker", "container", "inspect", *running)):
            devices = container["HostConfig"]["Devices"] or []
            require(not any(
                Path(device["PathOnHost"]).is_relative_to("/dev/infiniband") for device in devices
            ), f'{container["Name"].lstrip("/")} is already using RDMA')

    capability = command("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits")
    require(capability == "12.1", "Expected one SM121 GPU for this switchless NCCL build")
    compute = command("nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits")
    require(not compute, f"GPU compute processes are already running:\n{compute}")
    for port in cfg["ports"]:
        require(not command("ss", "-H", "-ltn", f"sport = :{port}"), f"TCP port {port} is already in use")

    image = command(
        "docker", "image", "inspect", "--format",
        '{{.Id}} {{.Os}} {{.Architecture}} {{index .Config.Labels "muse-glimmer.nccl"}}', cfg["image"],
    ).split(maxsplit=3)
    image_id, platform, architecture = image[:3]
    require((platform, architecture) == ("linux", "arm64"),
            f"Expected a linux/arm64 image, found {platform}/{architecture}")
    require(len(image) == 4 and re.fullmatch(r"[a-f0-9]{64}", image[3]),
            f'{cfg["image"]} is missing the switchless NCCL build label')

    paths = []
    for repo, revision in cfg["weights"]:
        path = (Path(cfg["model_root"]) / repo).resolve()
        marker = path / ".installed-revision"
        require(marker.is_file() and marker.read_text().strip() == revision and (path / "config.json").is_file(),
                f"{path} is missing the checkpoint at revision {revision}")
        filesystem = command("findmnt", "-n", "-o", "FSTYPE", "-T", str(path))
        require(filesystem in {"ext4", "xfs", "btrfs", "zfs", "f2fs", "bcachefs"},
                f"{path} must be on local disk, found {filesystem}")
        index = json.loads((path / "model.safetensors.index.json").read_text())
        shards = set(index.get("weight_map", {}).values())
        require(shards and shards == {file.name for file in path.glob("*.safetensors")},
                f"{path} has missing or extra checkpoint shards")
        for shard in shards:
            file = path / shard
            require(file.is_file() and file.resolve().parent == path
                    and file.stat().st_size and file.stat().st_dev == path.stat().st_dev,
                    f"{file} must be a nonempty file on the same local disk")
        paths.append(str(path))
    return {"image": image_id, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", required=True, type=int, choices=range(len(ENDPOINTS)))
    parser.add_argument("--config", type=json.loads, help="also check the GPU, image and model paths")
    args = parser.parse_args()
    try:
        output = subprocess.check_output(["ip", "-j", "-4", "address", "show"], text=True, timeout=5)
        interfaces = {row["ifname"]: row for row in json.loads(output)}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"rank {args.rank}: unable to read IPv4 interface state: {error}", file=sys.stderr)
        return 1
    problems = check(args.rank, Path("/sys/class/infiniband"), interfaces)
    if problems:
        for problem in problems:
            print(f"rank {args.rank}: {problem}", file=sys.stderr)
        return 1
    if args.config:
        try:
            print(json.dumps(check_host(args.config, interfaces)))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            sys.exit(str(error))
    else:
        print(f"rank {args.rank}: four 200 Gb/s RoCE v2 interfaces passed at GID 3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
