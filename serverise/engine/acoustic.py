"""Acoustic & Thermal Whisper Governor to keep workstations quiet during fine-tuning."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch

from .hardware import HardwareMonitor, get_hardware_monitor


@dataclass
class AcousticProfile:
    id: str
    name: str
    description: str
    target_temp_c: float
    hard_temp_c: float
    target_fan_pct: float
    power_cap_w: float
    max_cpu_threads: int
    base_step_pause_ms: float
    max_cooldown_ms: float
    below_normal_priority: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ACOUSTIC_PROFILES: dict[str, AcousticProfile] = {
    "whisper": AcousticProfile(
        id="whisper",
        name="Whisper Quiet",
        description="Caps GPU heat & CPU threads, inserts adaptive thermal micro-pauses above 62°C so fans stay near-inaudible.",
        target_temp_c=62.0,
        hard_temp_c=68.0,
        target_fan_pct=38.0,
        power_cap_w=175.0,
        max_cpu_threads=2,
        base_step_pause_ms=8.0,
        max_cooldown_ms=350.0,
        below_normal_priority=True,
    ),
    "balanced": AcousticProfile(
        id="balanced",
        name="Balanced Enterprise",
        description="Quiet office acoustics (<=70°C target) with minimal throughput impact and bounded CPU loaders.",
        target_temp_c=70.0,
        hard_temp_c=76.0,
        target_fan_pct=52.0,
        power_cap_w=210.0,
        max_cpu_threads=4,
        base_step_pause_ms=0.0,
        max_cooldown_ms=180.0,
        below_normal_priority=True,
    ),
    "performance": AcousticProfile(
        id="performance",
        name="Max Blackwell Throughput",
        description="Full 250W+ RTX 5070 power envelope with zero artificial step pauses.",
        target_temp_c=80.0,
        hard_temp_c=84.0,
        target_fan_pct=85.0,
        power_cap_w=250.0,
        max_cpu_threads=6,
        base_step_pause_ms=0.0,
        max_cooldown_ms=40.0,
        below_normal_priority=False,
    ),
}


class AcousticGovernor:
    """Enforces quiet CPU threading, Windows process priority, NVML power limits, and adaptive GPU cooldowns."""

    def __init__(self, profile_id: str = "whisper", monitor: HardwareMonitor | None = None) -> None:
        self.monitor = monitor or get_hardware_monitor()
        self._power_capped = False
        self._last_nvml_msg = "Not applied"
        self.profile = ACOUSTIC_PROFILES.get(profile_id, ACOUSTIC_PROFILES["whisper"])

    def set_profile(self, profile_id: str) -> dict[str, Any]:
        if profile_id not in ACOUSTIC_PROFILES:
            raise ValueError(f"Unknown acoustic profile: {profile_id}")
        self.profile = ACOUSTIC_PROFILES[profile_id]
        return self.apply_environment_policy()

    def apply_environment_policy(self) -> dict[str, Any]:
        p = self.profile
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["OMP_NUM_THREADS"] = str(p.max_cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(p.max_cpu_threads)
        try:
            torch.set_num_threads(p.max_cpu_threads)
        except Exception:
            pass

        priority_applied = False
        if os.name == "nt":
            try:
                proc = psutil.Process(os.getpid())
                if p.below_normal_priority:
                    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                else:
                    proc.nice(psutil.NORMAL_PRIORITY_CLASS)
                priority_applied = True
            except Exception:
                priority_applied = False

        ok, msg = self.monitor.set_power_limit_w(p.power_cap_w)
        self._power_capped = ok
        self._last_nvml_msg = msg
        return {
            "profile": p.to_dict(),
            "cpu_threads": p.max_cpu_threads,
            "priority_applied": priority_applied,
            "hardware_power_capped": ok,
            "hardware_power_message": msg,
        }

    def restore(self) -> None:
        if self._power_capped:
            self.monitor.restore_default_power_limit()
            self._power_capped = False
        if os.name == "nt":
            try:
                psutil.Process(os.getpid()).nice(psutil.NORMAL_PRIORITY_CLASS)
            except Exception:
                pass

    def step_cooldown(self, check_interval_ok: bool = True) -> float:
        """Apply adaptive thermal/acoustic pacing between training steps. Returns slept milliseconds."""
        p = self.profile
        sleep_ms = p.base_step_pause_ms
        if check_interval_ok:
            status = self.monitor.get_status()
            temp = status.temp_c
            fan = status.fan_pct
            if temp is not None:
                if temp >= p.hard_temp_c:
                    sleep_ms = max(sleep_ms, p.max_cooldown_ms)
                elif temp > p.target_temp_c:
                    ratio = (temp - p.target_temp_c) / max(1.0, p.hard_temp_c - p.target_temp_c)
                    sleep_ms = max(sleep_ms, p.base_step_pause_ms + ratio * (p.max_cooldown_ms - p.base_step_pause_ms))
            if fan is not None and fan > p.target_fan_pct:
                fan_ratio = min(1.0, (fan - p.target_fan_pct) / 25.0)
                sleep_ms = max(sleep_ms, fan_ratio * p.max_cooldown_ms * 0.75)

        if sleep_ms > 0.5:
            time.sleep(sleep_ms / 1000.0)
        return round(sleep_ms, 1)

    def get_state(self) -> dict[str, Any]:
        return {
            "active_profile": self.profile.to_dict(),
            "available_profiles": [v.to_dict() for v in ACOUSTIC_PROFILES.values()],
            "hardware_power_capped": self._power_capped,
            "hardware_power_message": self._last_nvml_msg,
        }


_governor_singleton: AcousticGovernor | None = None


def get_acoustic_governor() -> AcousticGovernor:
    global _governor_singleton
    if _governor_singleton is None:
        _governor_singleton = AcousticGovernor("whisper")
    return _governor_singleton
