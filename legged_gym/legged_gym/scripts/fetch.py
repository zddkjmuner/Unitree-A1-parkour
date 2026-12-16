"""Copy a policy checkpoint from a remote training host."""

import argparse
import pathlib
import re
import shlex
import subprocess
from typing import List, Optional


CHECKPOINT_PATTERN = re.compile(r"model_(\d+)\.pt$")


def remote_files(host: str, directory: str) -> List[str]:
    command = "find {} -maxdepth 1 -type f -printf '%f\\n'".format(
        shlex.quote(directory)
    )
    result = subprocess.run(
        ["ssh", host, command],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def select_checkpoint(files: List[str], checkpoint: Optional[int]) -> str:
    candidates = []
    for filename in files:
        match = CHECKPOINT_PATTERN.fullmatch(filename)
        if match:
            candidates.append((int(match.group(1)), filename))

    if checkpoint is not None:
        expected = f"model_{checkpoint}.pt"
        if expected not in files:
            raise FileNotFoundError(f"Remote checkpoint does not exist: {expected}")
        return expected

    if not candidates:
        raise FileNotFoundError("No model_<iteration>.pt checkpoints were found")
    return max(candidates)[1]


def main(args: argparse.Namespace) -> None:
    remote_run = str(pathlib.PurePosixPath(args.remote_logs) / args.run_id)
    filename = select_checkpoint(remote_files(args.host, remote_run), args.checkpoint)

    destination = pathlib.Path(args.destination).expanduser() / args.run_id / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = f"{args.host}:{remote_run}/{filename}"

    print(f"Copying {source} -> {destination}")
    subprocess.run(["rsync", "-avz", source, str(destination)], check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="SSH host or user@host")
    parser.add_argument("--remote-logs", required=True, help="Remote log namespace")
    parser.add_argument("--run-id", required=True, help="Exact remote run directory")
    parser.add_argument(
        "--destination",
        default="../../logs/unitree-a1-parkour",
        help="Local log namespace (default: ../../logs/unitree-a1-parkour)",
    )
    parser.add_argument("--checkpoint", type=int, help="Iteration to copy; latest by default")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
