//! Pure-Rust user-mode hardware telemetry for Windows.
//!
//! Collects CPU, RAM, NVIDIA (NVAPI + lazy NVML), Intel (read-only IGCL),
//! vendor-neutral DXGI/D3DKMT/PDH fallbacks, and opportunistic HWiNFO shared
//! memory readings without kernel drivers or external binaries.

pub mod cpu_os;
pub mod d3dkmt;
pub mod gpu_load;
pub mod hwinfo_shm;
pub mod intel;
pub mod nvidia;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Hardware category for a [`SensorReading`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SensorCategory {
    Cpu,
    Ram,
    Gpu,
}

/// Single sensor measurement emitted by a backend.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorReading {
    pub id: String,
    pub label: String,
    pub category: SensorCategory,
    pub hardware_name: String,
    pub sensor_type: String,
    pub value: Option<f64>,
    pub unit: String,
    pub vendor: String,
    pub source: String,
    pub available: bool,
}

/// Read-only GPU fan or core temperature entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuFanReading {
    pub hardware_name: String,
    pub sensor_name: String,
    pub sensor_type: String,
    pub id: String,
    pub value: f64,
    pub unit: String,
}

/// Combined hardware telemetry snapshot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub readings: Vec<SensorReading>,
    pub fans: Vec<GpuFanReading>,
}

impl Snapshot {
    /// Collects sensor readings and read-only GPU fan entries.
    pub fn collect(
        cpu_name: &str,
        gpu_name: &str,
        gpu_vendor: &str,
        required_only: Option<&[String]>,
    ) -> Self {
        Self {
            readings: collect_user_sensors(cpu_name, gpu_name, gpu_vendor, required_only),
            fans: gpu_fan_readings(),
        }
    }

    /// Returns the first available finite value matching `id`.
    pub fn get(&self, id: &str) -> Option<f64> {
        self.readings
            .iter()
            .find(|r| r.id == id && r.available)
            .and_then(|r| r.value)
            .filter(|v| v.is_finite())
    }
}

/// Error returned when validating or loading an approved vendor DLL.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum DllLoadError {
    #[error("library not found in approved system directories")]
    NotFound,
    #[error("library path failed canonical root or reparse-point check")]
    UntrustedPath,
    #[error("failed to load library")]
    LoadFailed,
    #[error("required symbol missing: {0}")]
    SymbolMissing(&'static str),
    #[error("library initialization failed")]
    InitializationFailed,
}

/// Returns `true` when `required_only` is `None` or contains at least one of `ids`.
pub fn is_needed(required_only: Option<&[String]>, ids: &[&str]) -> bool {
    match required_only {
        None => true,
        Some(wanted) => ids.iter().any(|id| wanted.iter().any(|w| w == id)),
    }
}

pub(crate) fn is_id_needed(required_only: Option<&[String]>, id: &str) -> bool {
    is_needed(required_only, &[id])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_reading(
    id: &str,
    label: &str,
    category: SensorCategory,
    hardware_name: &str,
    sensor_type: &str,
    value: Option<f64>,
    unit: &str,
    vendor: &str,
    source: &str,
) -> SensorReading {
    let finite_value = value.filter(|v| v.is_finite());
    let available = finite_value.is_some();
    SensorReading {
        id: id.to_string(),
        label: label.to_string(),
        category,
        hardware_name: hardware_name.to_string(),
        sensor_type: sensor_type.to_string(),
        value: finite_value,
        unit: unit.to_string(),
        vendor: vendor.to_string(),
        source: source.to_string(),
        available,
    }
}

#[cfg(any(target_os = "windows", test))]
fn has_available(readings: &[SensorReading], id: &str) -> bool {
    readings
        .iter()
        .any(|r| r.id == id && r.available && r.value.is_some_and(f64::is_finite))
}

/// Collects user-mode hardware readings across all available backends.
#[cfg(target_os = "windows")]
pub fn collect_user_sensors(
    cpu_name: &str,
    gpu_name: &str,
    gpu_vendor: &str,
    required_only: Option<&[String]>,
) -> Vec<SensorReading> {
    let mut readings = cpu_os::collect(cpu_name, required_only);

    let needs_gpu = required_only.is_none_or(|ids| ids.iter().any(|id| id.starts_with("gpu.")));
    if needs_gpu {
        let is_intel = intel::is_intel_hint(gpu_name, gpu_vendor);
        let try_nvidia = nvidia::is_nvidia_hint(gpu_name, gpu_vendor) || !is_intel;

        let mut nvidia_covered = false;
        if try_nvidia {
            let nv = nvidia::collect(gpu_name, gpu_vendor, required_only);
            if !nv.is_empty()
                || nvidia::is_nvidia_hint(gpu_name, gpu_vendor)
                || nvidia::is_nvapi_available()
                || nvidia::is_nvml_available()
            {
                nvidia_covered = true;
                readings.extend(nv);
            }
        }

        if !nvidia_covered && is_intel {
            readings.extend(intel::collect(gpu_name, gpu_vendor, required_only));
        }
    }

    if is_id_needed(required_only, "gpu.usage") && !has_available(&readings, "gpu.usage") {
        if let Some(usage) = d3dkmt::fast_gpu_usage() {
            let hardware_name = if gpu_name.trim().is_empty() {
                "GPU"
            } else {
                gpu_name
            };
            let vendor = if gpu_vendor.trim().is_empty() {
                "GPU"
            } else {
                gpu_vendor
            };
            readings.push(make_reading(
                "gpu.usage",
                "GPU Usage",
                SensorCategory::Gpu,
                hardware_name,
                "Load",
                Some(usage),
                "%",
                vendor,
                "pdh",
            ));
        }
    }

    if is_id_needed(required_only, "gpu.vram_usage") && !has_available(&readings, "gpu.vram_usage")
    {
        if let Some(vram) = d3dkmt::vram_usage_reading(gpu_name, gpu_vendor) {
            readings.push(vram);
        }
    }

    if !hwinfo_shm::is_in_absent_backoff() {
        let hwinfo_missing: Vec<String> = hwinfo_shm::HWINFO_SENSOR_IDS
            .iter()
            .filter(|id| is_id_needed(required_only, id) && !has_available(&readings, id))
            .map(|id| (*id).to_string())
            .collect();
        if !hwinfo_missing.is_empty() {
            for hw_reading in
                hwinfo_shm::collect(cpu_name, gpu_name, gpu_vendor, Some(&hwinfo_missing))
            {
                if !has_available(&readings, &hw_reading.id) {
                    readings.push(hw_reading);
                }
            }
        }
    }

    readings
}

#[cfg(not(target_os = "windows"))]
pub fn collect_user_sensors(
    _cpu_name: &str,
    _gpu_name: &str,
    _gpu_vendor: &str,
    _required_only: Option<&[String]>,
) -> Vec<SensorReading> {
    Vec::new()
}

/// Returns read-only GPU fan and core temperature readings from NVML.
#[cfg(target_os = "windows")]
pub fn gpu_fan_readings() -> Vec<GpuFanReading> {
    nvidia::gpu_fan_readings()
}

#[cfg(not(target_os = "windows"))]
pub fn gpu_fan_readings() -> Vec<GpuFanReading> {
    Vec::new()
}

/// Releases cached NVML, NVAPI, PDH, `powrprof`, IGCL, and HWiNFO SHM handles.
#[cfg(target_os = "windows")]
pub fn shutdown() {
    cpu_os::shutdown();
    nvidia::shutdown();
    intel::shutdown();
    d3dkmt::shutdown();
    hwinfo_shm::shutdown();
}

#[cfg(not(target_os = "windows"))]
pub fn shutdown() {}

#[cfg(test)]
pub(crate) fn sensor_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_needed_respects_none_and_filter_lists() {
        assert!(is_needed(None, &["cpu.usage"]));
        let filter = vec!["cpu.usage".to_string(), "ram.usage".to_string()];
        assert!(is_needed(Some(&filter), &["gpu.usage", "cpu.usage"]));
        assert!(!is_needed(Some(&filter), &["gpu.usage", "gpu.clock"]));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn collect_user_sensors_overlay_mode_skips_pdh_and_nvml() {
        let _lock = sensor_test_lock();
        let (gpu, vendor) = d3dkmt::primary_gpu_hint().unwrap_or_default();
        if !nvidia::is_nvidia_hint(&gpu, &vendor) {
            return;
        }

        shutdown();

        let cpu_ram_only: Vec<String> = ["cpu.usage", "ram.usage"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let cr = collect_user_sensors("Host CPU", &gpu, &vendor, Some(&cpu_ram_only));
        assert_eq!(cr.len(), 2);
        assert!(!nvidia::is_nvapi_loaded());
        assert!(!nvidia::is_nvml_loaded());
        assert!(!intel::is_igcl_probed());

        let stop_busy = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_busy_worker = std::sync::Arc::clone(&stop_busy);
        let busy_worker = std::thread::spawn(move || {
            let mut acc = 1.0_f64;
            while !stop_busy_worker.load(std::sync::atomic::Ordering::Relaxed) {
                for _ in 0..4_000 {
                    acc = (acc * 1.000_001).sin().abs() + 1.0;
                }
            }
            acc
        });

        let overlay_ids: Vec<String> = [
            "cpu.usage",
            "cpu.clock",
            "cpu.effective_clock",
            "ram.usage",
            "gpu.usage",
            "gpu.temperature",
            "gpu.clock",
            "gpu.vram_usage",
            "gpu.hot_spot_temperature",
            "gpu.voltage",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let readings = collect_user_sensors("Host CPU", &gpu, &vendor, Some(&overlay_ids));
        stop_busy.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = busy_worker.join();
        for id in &overlay_ids {
            assert!(has_available(&readings, id), "missing reading for {id}");
        }
        if cpu_os::host_logical_cpu_count() <= 64 {
            assert!(!cpu_os::is_pdh_clock_loaded());
        }
        assert!(nvidia::is_nvapi_loaded());
        assert!(!nvidia::is_nvml_loaded());
        assert!(!intel::is_igcl_probed() && !intel::is_igcl_loaded());
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn collect_user_sensors_reads_cpu_ram_and_nvidia_telemetry() {
        let _lock = sensor_test_lock();
        let (gpu, vendor) = d3dkmt::primary_gpu_hint().unwrap_or_default();
        let readings = collect_user_sensors("Host CPU", &gpu, &vendor, None);

        let assert_finite = |id: &str| {
            let found = readings
                .iter()
                .find(|r| r.id == id && r.available)
                .unwrap_or_else(|| panic!("missing finite reading for {id}"));
            let value = found
                .value
                .unwrap_or_else(|| panic!("missing value for {id}"));
            assert!(value.is_finite(), "non-finite value for {id}: {value}");
        };

        for cpu_ram_id in [
            "cpu.usage",
            "cpu.max_thread_usage",
            "cpu.clock",
            "cpu.effective_clock",
            "ram.usage",
            "ram.available",
        ] {
            assert_finite(cpu_ram_id);
        }

        if nvidia::is_nvidia_hint(&gpu, &vendor) && nvidia::is_nvml_available() {
            for nv_id in [
                "gpu.usage",
                "gpu.clock",
                "gpu.memory_clock",
                "gpu.temperature",
                "gpu.power",
                "gpu.vram_usage",
                "gpu.fan_speed",
                "gpu.limit_power",
                "gpu.limit_thermal",
            ] {
                assert_finite(nv_id);
            }
        }
    }
}
