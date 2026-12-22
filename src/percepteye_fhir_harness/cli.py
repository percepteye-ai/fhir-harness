"""pe-harness — run one rollout from a YAML config."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import yaml

from .config import load_config
from .rollout import run_rollout
from .sections import run_sections, warm_up
from .telemetry import setup_telemetry, shutdown_telemetry


async def _run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.instruction:
        cfg.rollout.instruction = args.instruction
    if args.system_prompt:
        cfg.rollout.system_prompt = args.system_prompt
    async for event in run_rollout(cfg):
        et = event.get("type")
        if args.verbose or et in ("error", "terminated", "done", "assistant"):
            print(json.dumps(event, default=str)[:4000], flush=True)
        if et == "error":
            return 1
    return 0


async def _run_sections(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    sections = yaml.safe_load(Path(args.sections).read_text())
    await warm_up(cfg)  # a service does this once, at boot
    started, failed = time.monotonic(), 0
    async for result in run_sections(cfg, args.patient, sections):
        failed += result.text is None
        print(f"\n=== {result.name} | {result.status} | {result.seconds:.1f}s\n{result.text or result.error}", flush=True)
    print(f"\nall sections: {time.monotonic() - started:.1f}s", flush=True)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pe-harness", description="PerceptEye FHIR Harness rollout")
    p.add_argument("--config", required=True, help="Path to rollout.yaml")
    p.add_argument("--instruction", help="Override user prompt")
    p.add_argument("--system-prompt", dest="system_prompt", help="Override system prompt")
    p.add_argument("--sections", help="YAML of section name: instruction; writes them all within sections.total_s")
    p.add_argument("--patient", help="FHIR Patient id, required with --sections")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.sections and not args.patient:
        p.error("--sections needs --patient")
    setup_telemetry()
    try:
        code = asyncio.run(_run_sections(args) if args.sections else _run(args))
    finally:
        shutdown_telemetry()  # flush before exit; the CLI is too short-lived for batch timers
    raise SystemExit(code)


if __name__ == "__main__":
    main()
