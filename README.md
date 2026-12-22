# win-hw-sensors

Pure-Rust user-mode hardware telemetry for Windows with zero kernel drivers and zero external binaries. It reads CPU, RAM, and GPU metrics through standard OS APIs and read-only vendor DLLs loaded from trusted system directories.

## Backends

- **CPU & RAM (`ntdll` / Win32 / `powrprof` / PDH):** memory status via `GlobalMemoryStatusEx`, per-core busy ratios via `NtQuerySystemInformation(8)`, P/E-core clocks via `NtQuerySystemInformation(100)` with PDH and `CallNtPowerInformation(11)` fallbacks, and opt-in process I/O throughput.
- **NVIDIA (NVAPI / NVML):** NVAPI-first (`nvapi64.dll`) for utilization, clocks, VRAM, core/hotspot/memory temperatures, voltage, and throttle flags; lazy `nvml.dll` for power, fans, violation duty cycles, and PCIe throughput.
- **Intel (IGCL):** read-only `ControlLib.dll` support for discrete Arc and integrated Iris Xe / UHD adapters (temperatures, clocks, voltage, power via energy counter deltas, fan speed, throttle limits).
- **DXGI / D3DKMT:** vendor-neutral VRAM usage via `IDXGIAdapter3::QueryVideoMemoryInfo`, hardware render adapter filtering via `D3DKMTQueryAdapterInfo`, and PDH `\GPU Engine(*)\Utilization Percentage` fallback.
- **HWiNFO shared memory:** opportunistic, bounds-checked read-only parser for `Global\HWiNFO_SENS_SM2` to fill missing CPU/GPU readings when HWiNFO is already running.

## Installation

This crate is not yet published on crates.io. Add it directly from Git:

```toml
[dependencies]
win-hw-sensors = { git = "https://github.com/latence-labs/win-hw-sensors", tag = "v0.1.0" }
```

## Usage

```rust
use win_hw_sensors::{d3dkmt, Snapshot};

fn main() {
    let (gpu_name, gpu_vendor) = d3dkmt::primary_gpu_hint().unwrap_or_default();
    let snap = Snapshot::collect("CPU", &gpu_name, &gpu_vendor, None);

    for r in &snap.readings {
        if let Some(value) = r.value {
            println!("{:<28} {:>8.2} {:<5} ({})", r.id, value, r.unit, r.source);
        }
    }

    win_hw_sensors::shutdown();
}
```

Run the included live example:

```sh
cargo run --example snapshot
```

## Security

- Zero kernel drivers, zero WMI queries, and zero spawned processes.
- Dynamic libraries (`nvapi64.dll`, `nvml.dll`, `ControlLib.dll`, `pdh.dll`, `powrprof.dll`) are loaded only from canonical `System32` (and `ProgramFiles\NVIDIA Corporation\NVSMI` for `nvml.dll`).
- Relative paths, symlinks, and Windows reparse points are rejected before loading.
- Only read-only symbols are resolved; no clock, power, voltage, or fan setters are bound.
- All HWiNFO shared memory reads are bounds-checked against the mapped region size reported by `VirtualQuery`.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
