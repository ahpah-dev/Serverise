"""NVIDIA Blackwell GPU detection and live NVML/CUDA telemetry."""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch

try:
    import pynvml  # type: ignore

    _HAS_NVML = True
except Exception:
    pynvml = None
    _HAS_NVML = False


@dataclass
class GPUStatus:
    cuda_available: bool
    device_name: str
    architecture: str
    is_blackwell: bool
    compute_capability: str
    cuda_version: str
    torch_version: str
    vram_total_mb: float
    vram_used_mb: float
    vram_free_mb: float
    vram_torch_allocated_mb: float
    vram_torch_reserved_mb: float
    temp_c: float | None
    power_w: float | None
    power_limit_w: float | None
    power_min_w: float | None
    power_max_w: float | None
    power_default_w: float | None
    fan_pct: float | None
    sm_clock_mhz: int | None
    gpu_util_pct: float | None
    fp8_tensor_cores: bool
    bf16_tensor_cores: bool
    sdpa_flash_enabled: bool
    cpu_pct: float
    ram_used_gb: float
    ram_total_gb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _architecture_from_cc(major: int, minor: int) -> str:
    if major >= 12:
        return "Blackwell (Consumer/Workstation)"
    if major == 10:
        return "Blackwell (Datacenter)"
    if major == 9:
        return "Hopper"
    if major == 8 and minor >= 9:
        return "Ada Lovelace"
    if major == 8:
        return "Ampere"
    if major == 7 and minor >= 5:
        return "Turing"
    return f"Compute {major}.{minor}"


class HardwareMonitor:
    """Thread-safe GPU & system telemetry reader with NVML + PyTorch CUDA support."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._lock = threading.Lock()
        self._nvml_ready = False
        self._nvml_handle = None
        self._init_nvml()

    def _init_nvml(self) -> None:
        if not _HAS_NVML:
            return
        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            if count > self.device_index:
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                self._nvml_ready = True
        except Exception:
            self._nvml_ready = False
            self._nvml_handle = None

    def get_status(self) -> GPUStatus:
        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        ram_used_gb = round(vm.used / (1024**3), 2)
        ram_total_gb = round(vm.total / (1024**3), 2)

        cuda_avail = torch.cuda.is_available()
        if not cuda_avail:
            return GPUStatus(
                cuda_available=False,
                device_name="CPU Fallback (No CUDA GPU)",
                architecture="Host CPU",
                is_blackwell=False,
                compute_capability="0.0",
                cuda_version=str(torch.version.cuda or "none"),
                torch_version=str(torch.__version__),
                vram_total_mb=0.0,
                vram_used_mb=0.0,
                vram_free_mb=0.0,
                vram_torch_allocated_mb=0.0,
                vram_torch_reserved_mb=0.0,
                temp_c=None,
                power_w=None,
                power_limit_w=None,
                power_min_w=None,
                power_max_w=None,
                power_default_w=None,
                fan_pct=None,
                sm_clock_mhz=None,
                gpu_util_pct=None,
                fp8_tensor_cores=False,
                bf16_tensor_cores=False,
                sdpa_flash_enabled=False,
                cpu_pct=cpu_pct,
                ram_used_gb=ram_used_gb,
                ram_total_gb=ram_total_gb,
            )

        props = torch.cuda.get_device_properties(self.device_index)
        major, minor = props.major, props.minor
        is_blackwell = major >= 10
        vram_total_mb = round(props.total_memory / (1024**2), 1)
        torch_alloc_mb = round(torch.cuda.memory_allocated(self.device_index) / (1024**2), 1)
        torch_res_mb = round(torch.cuda.memory_reserved(self.device_index) / (1024**2), 1)

        vram_used_mb = torch_res_mb
        vram_free_mb = max(0.0, vram_total_mb - vram_used_mb)
        temp_c: float | None = None
        power_w: float | None = None
        power_limit_w: float | None = None
        power_min_w: float | None = None
        power_max_w: float | None = None
        power_default_w: float | None = None
        fan_pct: float | None = None
        sm_clock_mhz: int | None = None
        gpu_util_pct: float | None = None

        with self._lock:
            if self._nvml_ready and self._nvml_handle is not None:
                h = self._nvml_handle
                try:
                    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                    vram_total_mb = round(mem.total / (1024**2), 1)
                    vram_used_mb = round(mem.used / (1024**2), 1)
                    vram_free_mb = round(mem.free / (1024**2), 1)
                except Exception:
                    pass
                try:
                    temp_c = float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
                except Exception:
                    pass
                try:
                    power_w = round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0, 1)
                except Exception:
                    pass
                try:
                    power_limit_w = round(pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0, 1)
                    pmin, pmax = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(h)
                    power_min_w = round(pmin / 1000.0, 1)
                    power_max_w = round(pmax / 1000.0, 1)
                    power_default_w = round(
                        pynvml.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1000.0, 1
                    )
                except Exception:
                    pass
                try:
                    fan_pct = float(pynvml.nvmlDeviceGetFanSpeed(h))
                except Exception:
                    pass
                try:
                    sm_clock_mhz = int(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
                except Exception:
                    pass
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(h)
                    gpu_util_pct = float(util.gpu)
                except Exception:
                    pass

        if temp_c is None:
            temp_c, power_w, fan_pct = self._fallback_nvidia_smi()

        return GPUStatus(
            cuda_available=True,
            device_name=props.name,
            architecture=_architecture_from_cc(major, minor),
            is_blackwell=is_blackwell,
            compute_capability=f"{major}.{minor}",
            cuda_version=str(torch.version.cuda or "unknown"),
            torch_version=str(torch.__version__),
            vram_total_mb=vram_total_mb,
            vram_used_mb=vram_used_mb,
            vram_free_mb=vram_free_mb,
            vram_torch_allocated_mb=torch_alloc_mb,
            vram_torch_reserved_mb=torch_res_mb,
            temp_c=temp_c,
            power_w=power_w,
            power_limit_w=power_limit_w,
            power_min_w=power_min_w,
            power_max_w=power_max_w,
            power_default_w=power_default_w,
            fan_pct=fan_pct,
            sm_clock_mhz=sm_clock_mhz,
            gpu_util_pct=gpu_util_pct,
            fp8_tensor_cores=(major > 8 or (major == 8 and minor >= 9)) and hasattr(torch, "_scaled_mm"),
            bf16_tensor_cores=(major >= 8),
            sdpa_flash_enabled=bool(torch.backends.cuda.flash_sdp_enabled()),
            cpu_pct=cpu_pct,
            ram_used_gb=ram_used_gb,
            ram_total_gb=ram_total_gb,
        )

    def _fallback_nvidia_smi(self) -> tuple[float | None, float | None, float | None]:
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.device_index}",
                    "--query-gpu=temperature.gpu,power.draw,fan.speed",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=1.5,
                creationflags=creationflags,
            ).strip()
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 3:
                t = float(parts[0]) if parts[0] not in ("", "[N/A]", "N/A") else None
                p = float(parts[1]) if parts[1] not in ("", "[N/A]", "N/A") else None
                f = float(parts[2]) if parts[2] not in ("", "[N/A]", "N/A") else None
                return t, p, f
        except Exception:
            pass
        return None, None, None

    def set_power_limit_w(self, watts: float) -> tuple[bool, str]:
        """Attempt to set GPU power ceiling in watts via NVML (requires elevated privileges on Windows)."""
        if not self._nvml_ready or self._nvml_handle is None:
            return False, "NVML unavailable"
        try:
            pmin_mw, pmax_mw = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(self._nvml_handle)
            target_mw = max(pmin_mw, min(pmax_mw, int(watts * 1000)))
            pynvml.nvmlDeviceSetPowerManagementLimit(self._nvml_handle, target_mw)
            return True, f"Power limit set to {target_mw / 1000.0:.0f} W"
        except Exception as exc:
            return False, f"Hardware power cap requires Admin rights ({exc}); using software thermal pacing"

    def restore_default_power_limit(self) -> tuple[bool, str]:
        if not self._nvml_ready or self._nvml_handle is None:
            return False, "NVML unavailable"
        try:
            default_mw = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(self._nvml_handle)
            pynvml.nvmlDeviceSetPowerManagementLimit(self._nvml_handle, default_mw)
            return True, f"Restored default power limit ({default_mw / 1000.0:.0f} W)"
        except Exception as exc:
            return False, str(exc)


_monitor_singleton: HardwareMonitor | None = None


def get_hardware_monitor() -> HardwareMonitor:
    global _monitor_singleton
    if _monitor_singleton is None:
        _monitor_singleton = HardwareMonitor(0)
    return _monitor_singleton
