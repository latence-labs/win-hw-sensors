//! Pure-Rust read-only NVIDIA GPU telemetry via NVAPI (`nvapi64.dll`) and lazy NVML (`nvml.dll`).

use std::path::{Path, PathBuf};

use crate::{
    is_id_needed, is_needed, make_reading, DllLoadError, GpuFanReading, SensorCategory,
    SensorReading,
};

const REPARSE_POINT_ATTRIBUTE: u32 = 0x0000_0400;
const NVML_LIBRARY_NAME: &str = "nvml.dll";
const NVAPI_LIBRARY_NAME: &str = "nvapi64.dll";

// nvml.h clock throttle reason bitflags
#[allow(dead_code)]
const NVML_REASON_GPU_IDLE: u64 = 0x0001;
#[allow(dead_code)]
const NVML_REASON_APP_CLOCKS: u64 = 0x0002;
const NVML_REASON_SW_POWER_CAP: u64 = 0x0004;
#[allow(dead_code)]
const NVML_REASON_HW_SLOWDOWN: u64 = 0x0008;
#[allow(dead_code)]
const NVML_REASON_SYNC_BOOST: u64 = 0x0010;
const NVML_REASON_SW_THERMAL_SLOWDOWN: u64 = 0x0020;
const NVML_REASON_HW_THERMAL_SLOWDOWN: u64 = 0x0040;
const NVML_REASON_HW_POWER_BRAKE_SLOWDOWN: u64 = 0x0080;
#[allow(dead_code)]
const NVML_REASON_DISPLAY_CLOCK_SETTING: u64 = 0x0100;

// nvapi.h PerfDecreaseInfo bitflags
const NVAPI_PERF_DEC_THERMAL_PROTECTION: u32 = 0x0000_0001;
const NVAPI_PERF_DEC_POWER_CONTROL: u32 = 0x0000_0002;
const NVAPI_PERF_DEC_AC_BATT: u32 = 0x0000_0004;
#[allow(dead_code)]
const NVAPI_PERF_DEC_API_TRIGGERED: u32 = 0x0000_0008;
const NVAPI_PERF_DEC_INSUFFICIENT_POWER: u32 = 0x0000_0010;

/// NVIDIA GPU metrics that require NVML.
pub const NVML_ONLY_IDS: &[&str] = &[
    "gpu.power",
    "gpu.fan_speed",
    "gpu.limit_voltage",
    "gpu.limit_reliable_voltage",
    "gpu.limit_operational_voltage",
];

const NVIDIA_SENSOR_IDS: &[&str] = &[
    "gpu.usage",
    "gpu.fb_usage",
    "gpu.vram_usage",
    "gpu.clock",
    "gpu.memory_clock",
    "gpu.temperature",
    "gpu.power",
    "gpu.voltage",
    "gpu.fan_speed",
    "gpu.memory_temperature",
    "gpu.hot_spot_temperature",
    "gpu.limit_power",
    "gpu.limit_thermal",
    "gpu.limit_voltage",
    "gpu.limit_reliable_voltage",
    "gpu.limit_operational_voltage",
    "gpu.bus_interface_usage",
];

// Metrics where NVML can fill in if NVAPI misses them (excludes NVAPI-only diodes).
const NVAPI_FALLBACK_TO_NVML_IDS: &[&str] = &[
    "gpu.usage",
    "gpu.fb_usage",
    "gpu.vram_usage",
    "gpu.clock",
    "gpu.memory_clock",
    "gpu.temperature",
    "gpu.limit_power",
    "gpu.limit_thermal",
    "gpu.bus_interface_usage",
];

/// Alias for NVML/NVAPI DLL load errors.
pub type NvmlLoadError = DllLoadError;

/// Returns `true` when `required_only` is `None` or requests any metric in [`NVML_ONLY_IDS`].
pub fn requires_nvml(required_only: Option<&[String]>) -> bool {
    match required_only {
        None => true,
        Some(_) => is_needed(required_only, NVML_ONLY_IDS),
    }
}

fn lowercased(path: &Path) -> String {
    path.to_string_lossy().to_ascii_lowercase()
}

/// Resolves a DLL candidate inside canonical approved roots, rejecting symlinks and reparse points.
pub fn resolve_from_candidates(
    candidates: &[PathBuf],
    approved_roots: &[PathBuf],
) -> Result<PathBuf, NvmlLoadError> {
    for candidate in candidates {
        if !candidate.is_absolute() {
            continue;
        }
        let Ok(metadata) = std::fs::symlink_metadata(candidate) else {
            continue;
        };
        if metadata.file_type().is_symlink() {
            return Err(NvmlLoadError::UntrustedPath);
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::fs::MetadataExt;
            if metadata.file_attributes() & REPARSE_POINT_ATTRIBUTE != 0 {
                return Err(NvmlLoadError::UntrustedPath);
            }
        }
        if !metadata.is_file() {
            continue;
        }
        let Ok(resolved) = candidate.canonicalize() else {
            continue;
        };
        let resolved_lower = PathBuf::from(lowercased(&resolved));
        let contained = approved_roots.iter().any(|root| {
            let Ok(approved_canonical) = root.canonicalize() else {
                return false;
            };
            resolved_lower.starts_with(PathBuf::from(lowercased(&approved_canonical)))
        });
        if !contained {
            return Err(NvmlLoadError::UntrustedPath);
        }
        return Ok(candidate.clone());
    }
    Err(NvmlLoadError::NotFound)
}

/// Read-only thermal and power safety snapshot from NVAPI.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SafetyTelemetry {
    pub hotspot_temp_c: Option<f64>,
    pub vram_temp_c: Option<f64>,
    pub insufficient_power: bool,
}

/// Decodes the NVAPI insufficient-power flag from `PerfDecreaseInfo`.
pub fn decode_insufficient_power_flag(nvapi_perf_decrease: Option<u32>) -> bool {
    nvapi_perf_decrease.is_some_and(|flags| (flags & NVAPI_PERF_DEC_INSUFFICIENT_POWER) != 0)
}

/// Decodes power-limit throttling (`0.0` or `100.0`) from NVML/NVAPI bitflags.
pub fn decode_limit_power(reasons: u64, nvapi_perf_decrease: Option<u32>) -> f64 {
    let nvml_power =
        (reasons & (NVML_REASON_SW_POWER_CAP | NVML_REASON_HW_POWER_BRAKE_SLOWDOWN)) != 0;
    let nvapi_power = nvapi_perf_decrease.is_some_and(|flags| {
        (flags
            & (NVAPI_PERF_DEC_POWER_CONTROL
                | NVAPI_PERF_DEC_AC_BATT
                | NVAPI_PERF_DEC_INSUFFICIENT_POWER))
            != 0
    });
    if nvml_power || nvapi_power {
        100.0
    } else {
        0.0
    }
}

/// Decodes thermal-limit throttling (`0.0` or `100.0`) from NVML/NVAPI bitflags.
pub fn decode_limit_thermal(reasons: u64, nvapi_perf_decrease: Option<u32>) -> f64 {
    let nvml_thermal =
        (reasons & (NVML_REASON_SW_THERMAL_SLOWDOWN | NVML_REASON_HW_THERMAL_SLOWDOWN)) != 0;
    let nvapi_thermal =
        nvapi_perf_decrease.is_some_and(|flags| (flags & NVAPI_PERF_DEC_THERMAL_PROTECTION) != 0);
    if nvml_thermal || nvapi_thermal {
        100.0
    } else {
        0.0
    }
}

/// Returns `0.0` because throttle reason bitflags lack a reliable voltage-limit bit.
/// Real voltage limiters come from `nvmlDeviceGetViolationStatus`.
pub fn decode_limit_voltage(_reasons: u64, _nvapi_perf_decrease: Option<u32>) -> f64 {
    0.0
}

// nvapi.h ABI structs

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NvGpuThermalSensorsV2 {
    pub version: u32,            // (2 << 16) | 168
    pub mask: u32,               // supported channel bitmask
    pub reserved: [u32; 8],      // 0x08..0x28
    pub temperatures: [i32; 32], // 0x28..0xA8, Q24.8 °C
}

const _: () = assert!(std::mem::size_of::<NvGpuThermalSensorsV2>() == 168);

impl NvGpuThermalSensorsV2 {
    pub(crate) fn new(mask: u32) -> Self {
        Self {
            version: (2u32 << 16) | (std::mem::size_of::<Self>() as u32),
            mask,
            reserved: [0; 8],
            temperatures: [0; 32],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NvGpuClientVoltRailsStatusV1 {
    pub version: u32,            // (1 << 16) | 76
    pub reserved_pre: [u32; 9],  // 0x04..0x28
    pub curr_voltage_uv: u32,    // 0x28 (microvolts)
    pub reserved_post: [u32; 8], // 0x2C..0x4C
}

const _: () = assert!(std::mem::size_of::<NvGpuClientVoltRailsStatusV1>() == 76);

impl NvGpuClientVoltRailsStatusV1 {
    pub(crate) fn new() -> Self {
        Self {
            version: (1u32 << 16) | (std::mem::size_of::<Self>() as u32),
            reserved_pre: [0; 9],
            curr_voltage_uv: 0,
            reserved_post: [0; 8],
        }
    }
}

pub(crate) const NVAPI_GPU_UTIL_DOMAIN_GPU: usize = 0;
pub(crate) const NVAPI_GPU_UTIL_DOMAIN_FB: usize = 1;
pub(crate) const NVAPI_GPU_UTIL_DOMAIN_BUS: usize = 3;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NvGpuDynamicPstateUtil {
    pub b_is_present: u32,
    pub percentage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NvGpuDynamicPstatesInfoExV1 {
    pub version: u32, // (1 << 16) | 72
    pub flags: u32,
    pub utilization: [NvGpuDynamicPstateUtil; 8],
}

const _: () = assert!(std::mem::size_of::<NvGpuDynamicPstatesInfoExV1>() == 72);

impl NvGpuDynamicPstatesInfoExV1 {
    pub(crate) fn new() -> Self {
        Self {
            version: (1u32 << 16) | (std::mem::size_of::<Self>() as u32),
            flags: 0,
            utilization: [NvGpuDynamicPstateUtil::default(); 8],
        }
    }
}

pub(crate) const NVAPI_GPU_PUBLIC_CLOCK_GRAPHICS: usize = 0;
pub(crate) const NVAPI_GPU_PUBLIC_CLOCK_MEMORY: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NvGpuClockDomain {
    pub b_is_present: u32,
    pub frequency_khz: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NvGpuClockFrequenciesV2 {
    pub version: u32,    // (2 << 16) | 264
    pub clock_type: u32, // 0 = CURRENT_FREQ
    pub domain: [NvGpuClockDomain; 32],
}

const _: () = assert!(std::mem::size_of::<NvGpuClockFrequenciesV2>() == 264);

impl NvGpuClockFrequenciesV2 {
    pub(crate) fn new_current() -> Self {
        Self {
            version: (2u32 << 16) | (std::mem::size_of::<Self>() as u32),
            clock_type: 0,
            domain: [NvGpuClockDomain::default(); 32],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NvDisplayDriverMemoryInfoV2 {
    pub version: u32, // (2 << 16) | 24
    pub dedicated_video_memory_kb: u32,
    pub available_dedicated_video_memory_kb: u32,
    pub system_video_memory_kb: u32,
    pub shared_system_memory_kb: u32,
    pub cur_available_dedicated_video_memory_kb: u32,
}

const _: () = assert!(std::mem::size_of::<NvDisplayDriverMemoryInfoV2>() == 24);

impl NvDisplayDriverMemoryInfoV2 {
    pub(crate) fn new() -> Self {
        Self {
            version: (2u32 << 16) | (std::mem::size_of::<Self>() as u32),
            ..Default::default()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NvDisplayDriverMemoryInfoV3 {
    pub version: u32, // (3 << 16) | 32
    pub dedicated_video_memory_kb: u32,
    pub available_dedicated_video_memory_kb: u32,
    pub system_video_memory_kb: u32,
    pub shared_system_memory_kb: u32,
    pub cur_available_dedicated_video_memory_kb: u32,
    pub dedicated_video_memory_evictions_size_kb: u32,
    pub dedicated_video_memory_eviction_count: u32,
}

const _: () = assert!(std::mem::size_of::<NvDisplayDriverMemoryInfoV3>() == 32);

impl NvDisplayDriverMemoryInfoV3 {
    pub(crate) fn new() -> Self {
        Self {
            version: (3u32 << 16) | (std::mem::size_of::<Self>() as u32),
            ..Default::default()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NvGpuMemoryInfoExV1 {
    pub version: u32, // (1 << 16) | 80
    pub dedicated_video_memory: u64,
    pub available_dedicated_video_memory: u64,
    pub system_video_memory: u64,
    pub shared_system_memory: u64,
    pub cur_available_dedicated_video_memory: u64,
    pub dedicated_video_memory_evictions_size: u64,
    pub dedicated_video_memory_eviction_count: u64,
    pub dedicated_video_memory_promotions_size: u64,
    pub dedicated_video_memory_promotion_count: u64,
}

const _: () = assert!(std::mem::size_of::<NvGpuMemoryInfoExV1>() == 80);

impl NvGpuMemoryInfoExV1 {
    pub(crate) fn new() -> Self {
        Self {
            version: (1u32 << 16) | (std::mem::size_of::<Self>() as u32),
            ..Default::default()
        }
    }
}

pub(crate) fn decode_nvapi_pstate_util(
    info: &NvGpuDynamicPstatesInfoExV1,
    domain: usize,
) -> Option<f64> {
    let entry = info.utilization.get(domain)?;
    if (entry.b_is_present & 1) == 0 {
        return None;
    }
    Some((entry.percentage as f64).clamp(0.0, 100.0))
}

pub(crate) fn decode_nvapi_clock_mhz(
    clocks: &NvGpuClockFrequenciesV2,
    domain: usize,
) -> Option<f64> {
    let entry = clocks.domain.get(domain)?;
    if (entry.b_is_present & 1) == 0 || entry.frequency_khz == 0 {
        return None;
    }
    let mhz = f64::from(entry.frequency_khz) / 1000.0;
    (mhz.is_finite() && mhz > 0.0).then_some(mhz)
}

pub(crate) fn decode_nvapi_vram_usage_pct(dedicated: u64, cur_available: u64) -> Option<f64> {
    if dedicated == 0 {
        return None;
    }
    let used = dedicated.saturating_sub(cur_available.min(dedicated));
    let pct = (used as f64 / dedicated as f64 * 100.0).clamp(0.0, 100.0);
    pct.is_finite().then_some(pct)
}

/// NVML violation timestamp pair from `nvmlDeviceGetViolationStatus`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct NvmlViolationTime {
    pub reference_time: u64, // microseconds
    pub violation_time: u64, // nanoseconds
}

const _: () = assert!(std::mem::size_of::<NvmlViolationTime>() == 16);

/// Decodes an NVAPI Q24.8 temperature (`raw / 256.0`), rejecting `<= 0`, `>= 0x7F00`, and values outside `[1.0, 130.0]`.
pub fn decode_q24_8_temp(raw: i32) -> Option<f64> {
    if raw <= 0 || raw >= 0x7F00 {
        return None;
    }
    let temp = f64::from(raw) / 256.0;
    (temp.is_finite() && (1.0..=130.0).contains(&temp)).then_some(temp)
}

/// Selects `(hotspot_temp, memory_junction_temp)` from `NvAPI_GPU_ThermalGetSensors`.
/// Channel 1 is hotspot (validated `>= core - 2.0`); channel 9 (fallback 7) is memory junction.
pub fn select_thermal_sensor_channels(
    valid_mask: u32,
    temperatures: &[i32; 32],
    nvml_core_temp: Option<f64>,
) -> (Option<f64>, Option<f64>) {
    let ch = |idx: usize| -> Option<f64> {
        if (valid_mask & (1u32 << idx)) != 0 {
            decode_q24_8_temp(temperatures[idx])
        } else {
            None
        }
    };
    let core_ref = nvml_core_temp.or_else(|| ch(0));
    let hotspot = ch(1).filter(|&hs| core_ref.is_none_or(|core| hs >= core - 2.0));
    let memory = ch(9).or_else(|| ch(7));
    (hotspot, memory)
}

/// Converts microvolts from `NvAPI_GPU_ClientVoltRailsGetStatus` to Volts within `[0.2, 2.0] V`.
pub fn decode_nvapi_voltage_uv(uv: u32) -> Option<f64> {
    let volts = f64::from(uv) / 1_000_000.0;
    (volts.is_finite() && (0.2..=2.0).contains(&volts)).then_some(volts)
}

/// Computes violation duty cycle `[0.0, 100.0]` from two `NvmlViolationTime` samples.
pub fn compute_violation_pct(prev: NvmlViolationTime, curr: NvmlViolationTime) -> Option<f64> {
    let d_ref_us = curr.reference_time.checked_sub(prev.reference_time)?;
    if d_ref_us == 0 {
        return None;
    }
    let d_ref_ns = d_ref_us.saturating_mul(1_000);
    let d_viol_ns = curr.violation_time.saturating_sub(prev.violation_time);
    let pct = ((d_viol_ns as f64 / d_ref_ns as f64) * 100.0).clamp(0.0, 100.0);
    pct.is_finite().then_some(pct)
}

/// Combines reliable-voltage and operational-voltage violation percentages.
pub fn decode_limit_voltage_from_violations(
    reliable_pct: Option<f64>,
    operational_pct: Option<f64>,
) -> Option<f64> {
    match (reliable_pct, operational_pct) {
        (Some(r), Some(o)) => Some(r.max(o)),
        (Some(r), None) => Some(r),
        (None, Some(o)) => Some(o),
        (None, None) => None,
    }
}

/// Heuristic match for NVIDIA GPUs by vendor or model name.
pub fn is_nvidia_hint(gpu_name: &str, gpu_vendor: &str) -> bool {
    let v = gpu_vendor.to_ascii_lowercase();
    let n = gpu_name.to_ascii_lowercase();
    v.contains("nvidia")
        || n.contains("nvidia")
        || n.contains("geforce")
        || n.contains("rtx")
        || n.contains("gtx")
        || n.contains("quadro")
        || n.contains("titan")
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::ffi::{c_char, c_void, CString};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        LOAD_LIBRARY_SEARCH_SYSTEM32,
    };
    use windows::Win32::System::SystemInformation::GetSystemDirectoryW;
    use windows::Win32::UI::Shell::{FOLDERID_ProgramFiles, SHGetKnownFolderPath, KF_FLAG_DEFAULT};

    // nvml.h constants
    const NVML_SUCCESS: i32 = 0;
    const NVML_ERROR_UNINITIALIZED: i32 = 1;
    const NVML_ERROR_NOT_SUPPORTED: i32 = 3;
    const NVML_ERROR_NOT_FOUND: i32 = 6;
    const NVML_ERROR_DRIVER_NOT_LOADED: i32 = 9;
    const NVML_ERROR_GPU_IS_LOST: i32 = 15;
    const NVML_ERROR_RESET_REQUIRED: i32 = 16;
    const NVML_CLOCK_GRAPHICS: u32 = 0;
    const NVML_CLOCK_MEM: u32 = 2;
    const NVML_TEMPERATURE_GPU: u32 = 0;
    const NVML_PCIE_UTIL_TX_BYTES: u32 = 0;
    const NVML_PCIE_UTIL_RX_BYTES: u32 = 1;
    const NVML_FI_DEV_MEMORY_TEMP: u32 = 82;
    const NVML_PERF_POLICY_POWER: u32 = 0;
    const NVML_PERF_POLICY_THERMAL: u32 = 1;
    const NVML_PERF_POLICY_BOARD_LIMIT: u32 = 3;
    const NVML_PERF_POLICY_RELIABILITY: u32 = 5;

    const NVML_VALUE_TYPE_DOUBLE: u32 = 0;
    const NVML_VALUE_TYPE_UNSIGNED_INT: u32 = 1;
    const NVML_VALUE_TYPE_UNSIGNED_LONG: u32 = 2;
    const NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: u32 = 3;
    const NVML_VALUE_TYPE_SIGNED_LONG_LONG: u32 = 4;
    const NVML_VALUE_TYPE_SIGNED_INT: u32 = 5;

    const UNAVAILABLE_COOLDOWN: Duration = Duration::from_secs(30);

    // Read-only NVAPI QueryInterface IDs (nvapi.h)
    const NVAPI_OK: i32 = 0;
    const NVAPI_API_NOT_INITIALIZED: i32 = -4;
    const NVAPI_NVIDIA_DEVICE_NOT_FOUND: i32 = -6;
    const NVAPI_INVALID_HANDLE: i32 = -8;
    const NVAPI_INCOMPATIBLE_STRUCT_VERSION: i32 = -9;
    const NVAPI_HANDLE_INVALIDATED: i32 = -10;
    const NVAPI_ID_INITIALIZE: u32 = 0x0150_E828;
    const NVAPI_ID_UNLOAD: u32 = 0xD22B_DD7E;
    const NVAPI_ID_ENUM_PHYSICAL_GPUS: u32 = 0xE5AC_921F;
    const NVAPI_ID_GPU_GET_FULL_NAME: u32 = 0xCEEE_8E9F;
    const NVAPI_ID_GPU_GET_BUS_ID: u32 = 0x1BE0_B8E5;
    const NVAPI_ID_GPU_GET_DYNAMIC_PSTATES_INFO_EX: u32 = 0x60DE_D2ED;
    const NVAPI_ID_GPU_GET_ALL_CLOCK_FREQUENCIES: u32 = 0xDCB6_16C3;
    const NVAPI_ID_GPU_GET_MEMORY_INFO: u32 = 0x07F9_B368;
    const NVAPI_ID_GPU_GET_MEMORY_INFO_EX: u32 = 0xC059_9498;
    const NVAPI_ID_GPU_GET_THERMAL_SETTINGS: u32 = 0xE364_0A56;
    const NVAPI_ID_GPU_THERMAL_GET_SENSORS: u32 = 0x65FE_3AAD;
    const NVAPI_ID_GPU_CLIENT_VOLT_RAILS_GET_STATUS: u32 = 0x465F_9BCF;
    const NVAPI_ID_GPU_GET_PERF_DECREASE_INFO: u32 = 0x7F7F_4600;
    const NVAPI_THERMAL_TARGET_GPU: u32 = 1;
    const NVAPI_THERMAL_TARGET_MEMORY: u32 = 2;
    const NVAPI_THERMAL_TARGET_ALL: u32 = 15;

    fn is_fatal_nvml_error(code: i32) -> bool {
        matches!(
            code,
            NVML_ERROR_UNINITIALIZED
                | NVML_ERROR_NOT_FOUND
                | NVML_ERROR_DRIVER_NOT_LOADED
                | NVML_ERROR_GPU_IS_LOST
                | NVML_ERROR_RESET_REQUIRED
        )
    }

    fn requires_nvml_reinit(code: i32) -> bool {
        matches!(
            code,
            NVML_ERROR_UNINITIALIZED
                | NVML_ERROR_DRIVER_NOT_LOADED
                | NVML_ERROR_GPU_IS_LOST
                | NVML_ERROR_RESET_REQUIRED
        )
    }

    fn record_nvml_status(status: i32, fatal_error: &mut Option<i32>) -> bool {
        if status == NVML_SUCCESS {
            return true;
        }
        if fatal_error.is_none() && is_fatal_nvml_error(status) {
            *fatal_error = Some(status);
        }
        false
    }

    fn is_fatal_nvapi_error(code: i32) -> bool {
        matches!(
            code,
            NVAPI_API_NOT_INITIALIZED
                | NVAPI_NVIDIA_DEVICE_NOT_FOUND
                | NVAPI_INVALID_HANDLE
                | NVAPI_HANDLE_INVALIDATED
        )
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlUtilization {
        gpu: u32,
        memory: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct NvmlPciInfoV3 {
        bus_id_legacy: [u8; 16],
        domain: u32,
        bus: u32,
        device: u32,
        pci_device_id: u32,
        pci_sub_system_id: u32,
        bus_id: [u8; 32],
        tail_padding: [u8; 64],
    }

    impl Default for NvmlPciInfoV3 {
        fn default() -> Self {
            // SAFETY: All-zero representation is valid for this C struct.
            unsafe { std::mem::zeroed() }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) union NvmlValue {
        pub d_val: f64,
        pub ui_val: u32,
        pub ul_val: u32,
        pub ull_val: u64,
        pub sll_val: i64,
        pub si_val: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    pub(crate) struct NvmlFieldValue {
        pub field_id: u32,
        pub scope_id: u32,
        pub timestamp: i64,
        pub latency_usec: i64,
        pub value_type: u32,
        pub nvml_return: i32,
        pub value: NvmlValue,
    }

    impl Default for NvmlFieldValue {
        fn default() -> Self {
            // SAFETY: All-zero representation is valid for this C union struct.
            unsafe { std::mem::zeroed() }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    #[allow(dead_code)]
    struct NvThermalSensor {
        controller: u32,
        default_min_temp: i32,
        default_max_temp: i32,
        current_temp: i32,
        target: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvGpuThermalSettingsV2 {
        version: u32,
        count: u32,
        sensors: [NvThermalSensor; 3],
    }

    type NvmlInitV2Fn = unsafe extern "C" fn() -> i32;
    type NvmlShutdownFn = unsafe extern "C" fn() -> i32;
    type NvmlDeviceGetCountV2Fn = unsafe extern "C" fn(*mut u32) -> i32;
    type NvmlDeviceGetHandleByIndexV2Fn = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
    type NvmlDeviceGetNameFn = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> i32;
    type NvmlDeviceGetUtilizationRatesFn =
        unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> i32;
    type NvmlDeviceGetMemoryInfoFn = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32;
    type NvmlDeviceGetClockInfoFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
    type NvmlDeviceGetTemperatureFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
    type NvmlDeviceGetPowerUsageFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
    type NvmlDeviceGetFanSpeedFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
    type NvmlDeviceGetFanSpeedV2Fn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
    type NvmlDeviceGetReasonsFn = unsafe extern "C" fn(*mut c_void, *mut u64) -> i32;
    type NvmlDeviceGetViolationStatusFn =
        unsafe extern "C" fn(*mut c_void, u32, *mut NvmlViolationTime) -> i32;
    type NvmlDeviceGetPcieThroughputFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
    type NvmlDeviceGetFieldValuesFn =
        unsafe extern "C" fn(*mut c_void, i32, *mut NvmlFieldValue) -> i32;
    type NvmlDeviceGetU32Fn = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
    type NvmlDeviceGetPciInfoV3Fn = unsafe extern "C" fn(*mut c_void, *mut NvmlPciInfoV3) -> i32;

    type NvApiQueryInterfaceFn = unsafe extern "C" fn(u32) -> *const c_void;
    type NvApiInitFn = unsafe extern "C" fn() -> i32;
    type NvApiUnloadFn = unsafe extern "C" fn() -> i32;
    type NvApiEnumPhysicalGpusFn = unsafe extern "C" fn(*mut [*mut c_void; 64], *mut u32) -> i32;
    type NvApiGpuGetFullNameFn = unsafe extern "C" fn(*mut c_void, *mut [u8; 64]) -> i32;
    type NvApiGpuGetBusIdFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
    type NvApiGpuGetDynamicPstatesInfoExFn =
        unsafe extern "C" fn(*mut c_void, *mut NvGpuDynamicPstatesInfoExV1) -> i32;
    type NvApiGpuGetAllClockFrequenciesFn =
        unsafe extern "C" fn(*mut c_void, *mut NvGpuClockFrequenciesV2) -> i32;
    type NvApiGpuGetMemoryInfoFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
    type NvApiGpuGetMemoryInfoExFn =
        unsafe extern "C" fn(*mut c_void, *mut NvGpuMemoryInfoExV1) -> i32;
    type NvApiGpuGetThermalSettingsFn =
        unsafe extern "C" fn(*mut c_void, u32, *mut NvGpuThermalSettingsV2) -> i32;
    type NvApiGpuThermalGetSensorsFn =
        unsafe extern "C" fn(*mut c_void, *mut NvGpuThermalSensorsV2) -> i32;
    type NvApiGpuClientVoltRailsGetStatusFn =
        unsafe extern "C" fn(*mut c_void, *mut NvGpuClientVoltRailsStatusV1) -> i32;
    type NvApiGpuGetPerfDecreaseInfoFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;

    struct CachedNvmlDevice {
        handle: *mut c_void,
        hardware_name: String,
        pci_bus_id: Option<u32>,
        hint_key: String,
        pcie_link: Option<Option<(u32, u32)>>,
        pcie_throughput_unsupported: bool,
        mem_temp_nvml_unsupported: bool,
        prev_violations: [Option<NvmlViolationTime>; 6],
        last_violation_pct: [f64; 6],
        violations_unsupported: [bool; 6],
    }

    struct NvmlHandle {
        _lease: SharedNvmlLease,
        device_get_count: NvmlDeviceGetCountV2Fn,
        device_get_handle_by_index: NvmlDeviceGetHandleByIndexV2Fn,
        device_get_name: NvmlDeviceGetNameFn,
        device_get_utilization_rates: Option<NvmlDeviceGetUtilizationRatesFn>,
        device_get_memory_info: Option<NvmlDeviceGetMemoryInfoFn>,
        device_get_clock_info: Option<NvmlDeviceGetClockInfoFn>,
        device_get_temperature: Option<NvmlDeviceGetTemperatureFn>,
        device_get_power_usage: Option<NvmlDeviceGetPowerUsageFn>,
        device_get_fan_speed: Option<NvmlDeviceGetFanSpeedFn>,
        device_get_fan_speed_v2: Option<NvmlDeviceGetFanSpeedV2Fn>,
        device_get_reasons: Option<NvmlDeviceGetReasonsFn>,
        device_get_violation_status: Option<NvmlDeviceGetViolationStatusFn>,
        device_get_pcie_throughput: Option<NvmlDeviceGetPcieThroughputFn>,
        device_get_max_pcie_gen: Option<NvmlDeviceGetU32Fn>,
        device_get_max_pcie_width: Option<NvmlDeviceGetU32Fn>,
        device_get_pcie_gen: Option<NvmlDeviceGetU32Fn>,
        device_get_pcie_width: Option<NvmlDeviceGetU32Fn>,
        device_get_pci_info: Option<NvmlDeviceGetPciInfoV3Fn>,
        device_get_field_values: Option<NvmlDeviceGetFieldValuesFn>,
        cached_device: Option<CachedNvmlDevice>,
    }

    // SAFETY: NVML calls are serialized behind NVML_STATE; function pointers are immutable.
    unsafe impl Send for NvmlHandle {}

    struct SharedNvmlSlot {
        module: HMODULE,
        shutdown_fn: NvmlShutdownFn,
        ref_count: usize,
    }

    // SAFETY: Protected by SHARED_NVML.
    unsafe impl Send for SharedNvmlSlot {}

    static SHARED_NVML: OnceLock<Mutex<Option<SharedNvmlSlot>>> = OnceLock::new();

    struct SharedNvmlLease {
        module: HMODULE,
    }

    // SAFETY: Module handle stays valid while ref-count > 0.
    unsafe impl Send for SharedNvmlLease {}

    impl SharedNvmlLease {
        fn module(&self) -> HMODULE {
            self.module
        }
    }

    impl Drop for SharedNvmlLease {
        fn drop(&mut self) {
            if let Some(lock) = SHARED_NVML.get() {
                if let Ok(mut slot) = lock.lock() {
                    let release = if let Some(entry) = slot.as_mut() {
                        entry.ref_count = entry.ref_count.saturating_sub(1);
                        entry.ref_count == 0
                    } else {
                        false
                    };
                    if release {
                        if let Some(entry) = slot.take() {
                            // SAFETY: Last lease shuts down NVML and frees the module.
                            unsafe {
                                let _ = (entry.shutdown_fn)();
                                if !entry.module.is_invalid() {
                                    let _ = FreeLibrary(entry.module);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn acquire_nvml_lease() -> Result<SharedNvmlLease, NvmlLoadError> {
        let lock = SHARED_NVML.get_or_init(|| Mutex::new(None));
        let mut slot = lock
            .lock()
            .map_err(|_| NvmlLoadError::InitializationFailed)?;
        if let Some(entry) = slot.as_mut() {
            entry.ref_count += 1;
            return Ok(SharedNvmlLease {
                module: entry.module,
            });
        }

        let roots = approved_roots();
        let candidates: Vec<PathBuf> = roots.iter().map(|r| r.join(NVML_LIBRARY_NAME)).collect();
        let path = resolve_from_candidates(&candidates, &roots)?;
        let module = load_approved_dll(&path)?;

        // SAFETY: `nvmlInit_v2` / `nvmlShutdown` match `nvml.h`.
        let init_fn: NvmlInitV2Fn = match unsafe { required_proc(module, "nvmlInit_v2") } {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    let _ = FreeLibrary(module);
                }
                return Err(e);
            }
        };
        let shutdown_fn: NvmlShutdownFn = match unsafe { required_proc(module, "nvmlShutdown") } {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    let _ = FreeLibrary(module);
                }
                return Err(e);
            }
        };

        // SAFETY: Valid NVML initialization call.
        if unsafe { init_fn() } != NVML_SUCCESS {
            unsafe {
                let _ = FreeLibrary(module);
            }
            return Err(NvmlLoadError::InitializationFailed);
        }

        *slot = Some(SharedNvmlSlot {
            module,
            shutdown_fn,
            ref_count: 1,
        });
        Ok(SharedNvmlLease { module })
    }

    #[cfg(target_arch = "x86_64")]
    struct SharedNvApiSlot {
        module: HMODULE,
        qi: NvApiQueryInterfaceFn,
        unload_fn: Option<NvApiUnloadFn>,
        ref_count: usize,
    }

    #[cfg(target_arch = "x86_64")]
    // SAFETY: Protected by SHARED_NVAPI.
    unsafe impl Send for SharedNvApiSlot {}

    #[cfg(target_arch = "x86_64")]
    static SHARED_NVAPI: OnceLock<Mutex<Option<SharedNvApiSlot>>> = OnceLock::new();

    #[cfg(target_arch = "x86_64")]
    struct SharedNvApiLease {
        qi: NvApiQueryInterfaceFn,
    }

    #[cfg(target_arch = "x86_64")]
    // SAFETY: `nvapi_QueryInterface` pointer is immutable while ref-count > 0.
    unsafe impl Send for SharedNvApiLease {}

    #[cfg(target_arch = "x86_64")]
    impl SharedNvApiLease {
        unsafe fn query_interface<T: Copy>(&self, id: u32) -> Option<T> {
            nvapi_query(self.qi, id)
        }
    }

    #[cfg(target_arch = "x86_64")]
    impl Drop for SharedNvApiLease {
        fn drop(&mut self) {
            if let Some(lock) = SHARED_NVAPI.get() {
                if let Ok(mut slot) = lock.lock() {
                    let release = if let Some(entry) = slot.as_mut() {
                        entry.ref_count = entry.ref_count.saturating_sub(1);
                        entry.ref_count == 0
                    } else {
                        false
                    };
                    if release {
                        if let Some(entry) = slot.take() {
                            if let Some(unload) = entry.unload_fn {
                                // SAFETY: Last lease unloads NVAPI.
                                unsafe {
                                    let _ = unload();
                                }
                            }
                            if !entry.module.is_invalid() {
                                // SAFETY: Last lease frees `nvapi64.dll`.
                                unsafe {
                                    let _ = FreeLibrary(entry.module);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn acquire_nvapi_lease() -> Option<SharedNvApiLease> {
        let lock = SHARED_NVAPI.get_or_init(|| Mutex::new(None));
        let mut slot = lock.lock().ok()?;
        if let Some(entry) = slot.as_mut() {
            entry.ref_count += 1;
            return Some(SharedNvApiLease { qi: entry.qi });
        }

        let sys32 = system_directory()?;
        let path = resolve_from_candidates(&[sys32.join(NVAPI_LIBRARY_NAME)], &[sys32]).ok()?;
        let module = load_approved_dll(&path).ok()?;

        // SAFETY: `nvapi_QueryInterface` export from `nvapi64.dll`.
        let Some(qi) =
            (unsafe { optional_proc::<NvApiQueryInterfaceFn>(module, "nvapi_QueryInterface") })
        else {
            unsafe {
                let _ = FreeLibrary(module);
            }
            return None;
        };

        // SAFETY: `NVAPI_ID_INITIALIZE` resolves `NvAPI_Initialize`.
        let Some(init_fn) = (unsafe { nvapi_query::<NvApiInitFn>(qi, NVAPI_ID_INITIALIZE) }) else {
            unsafe {
                let _ = FreeLibrary(module);
            }
            return None;
        };
        // SAFETY: Valid NVAPI initialization call.
        if unsafe { init_fn() } != NVAPI_OK {
            unsafe {
                let _ = FreeLibrary(module);
            }
            return None;
        }

        // SAFETY: `NVAPI_ID_UNLOAD` resolves `NvAPI_Unload`.
        let unload_fn: Option<NvApiUnloadFn> = unsafe { nvapi_query(qi, NVAPI_ID_UNLOAD) };
        *slot = Some(SharedNvApiSlot {
            module,
            qi,
            unload_fn,
            ref_count: 1,
        });
        Some(SharedNvApiLease { qi })
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum NvApiMemInfoMode {
        Unprobed,
        ExV1,
        V3,
        V2,
        Unsupported,
    }

    struct CachedNvApiGpu {
        handle: *mut c_void,
        hardware_name: String,
        bus_id: Option<u32>,
        matched_hint_key: String,
        thermal_sensors_mask: Option<u32>,
        thermal_settings_unsupported: bool,
        thermal_settings_no_extra: bool,
        volt_rails_unsupported: bool,
        perf_decrease_unsupported: bool,
        pstates_unsupported: bool,
        clocks_unsupported: bool,
        mem_info_mode: NvApiMemInfoMode,
    }

    struct NvApiHandle {
        #[cfg(target_arch = "x86_64")]
        _lease: SharedNvApiLease,
        enum_gpus: NvApiEnumPhysicalGpusFn,
        get_full_name: Option<NvApiGpuGetFullNameFn>,
        get_bus_id: Option<NvApiGpuGetBusIdFn>,
        get_dynamic_pstates_info_ex: Option<NvApiGpuGetDynamicPstatesInfoExFn>,
        get_all_clock_frequencies: Option<NvApiGpuGetAllClockFrequenciesFn>,
        get_memory_info: Option<NvApiGpuGetMemoryInfoFn>,
        get_memory_info_ex: Option<NvApiGpuGetMemoryInfoExFn>,
        get_thermal_settings: Option<NvApiGpuGetThermalSettingsFn>,
        thermal_get_sensors: Option<NvApiGpuThermalGetSensorsFn>,
        get_volt_rails_status: Option<NvApiGpuClientVoltRailsGetStatusFn>,
        get_perf_decrease: Option<NvApiGpuGetPerfDecreaseInfoFn>,
        cached_gpu: Option<CachedNvApiGpu>,
    }

    // SAFETY: NVAPI calls are serialized behind NVAPI_STATE.
    unsafe impl Send for NvApiHandle {}

    enum NvmlCache {
        Uninitialized,
        Unavailable(Instant),
        Loaded(Box<NvmlHandle>),
    }

    enum NvApiCache {
        Uninitialized,
        Unavailable(Instant),
        Loaded(NvApiHandle),
    }

    static NVML_STATE: OnceLock<Mutex<NvmlCache>> = OnceLock::new();
    static NVAPI_STATE: OnceLock<Mutex<NvApiCache>> = OnceLock::new();

    fn system_directory() -> Option<PathBuf> {
        let mut buf = vec![0u16; 32_768];
        // SAFETY: `buf` is writable for `buf.len()` UTF-16 code units.
        let len = unsafe { GetSystemDirectoryW(Some(&mut buf)) } as usize;
        if len == 0 || len >= buf.len() {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
    }

    fn program_files_directory() -> Option<PathBuf> {
        // SAFETY: Known folder query returning a CoTaskMem-allocated UTF-16 string.
        let raw =
            unsafe { SHGetKnownFolderPath(&FOLDERID_ProgramFiles, KF_FLAG_DEFAULT, None) }.ok()?;
        if raw.0.is_null() {
            return None;
        }
        let mut len = 0usize;
        // SAFETY: `raw.0` is NUL-terminated.
        unsafe {
            while *raw.0.add(len) != 0 {
                len += 1;
            }
        }
        let text = if len == 0 {
            String::new()
        } else {
            // SAFETY: `len` stops before the terminating NUL.
            unsafe { String::from_utf16_lossy(std::slice::from_raw_parts(raw.0, len)) }
        };
        // SAFETY: `raw.0` was allocated by `SHGetKnownFolderPath`.
        unsafe { CoTaskMemFree(Some(raw.0.cast())) };
        (!text.is_empty()).then(|| PathBuf::from(text))
    }

    fn approved_roots() -> Vec<PathBuf> {
        let mut roots = Vec::new();
        if let Some(sys32) = system_directory() {
            roots.push(sys32);
        }
        if let Some(pf) = program_files_directory() {
            roots.push(pf.join("NVIDIA Corporation").join("NVSMI"));
        }
        roots
    }

    unsafe fn required_proc<T: Copy>(
        module: HMODULE,
        name: &'static str,
    ) -> Result<T, NvmlLoadError> {
        let cname = CString::new(name).map_err(|_| NvmlLoadError::SymbolMissing(name))?;
        let proc = GetProcAddress(module, PCSTR::from_raw(cname.as_ptr().cast()))
            .ok_or(NvmlLoadError::SymbolMissing(name))?;
        Ok(std::mem::transmute_copy(&proc))
    }

    unsafe fn optional_proc<T: Copy>(module: HMODULE, name: &'static str) -> Option<T> {
        required_proc(module, name).ok()
    }

    fn load_approved_dll(path: &Path) -> Result<HMODULE, NvmlLoadError> {
        let wide: Vec<u16> = path
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `path` passed `resolve_from_candidates`; search restricted to its directory and System32.
        unsafe {
            LoadLibraryExW(
                PCWSTR(wide.as_ptr()),
                None,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        }
        .map_err(|_| NvmlLoadError::LoadFailed)
    }

    fn load_nvml() -> Result<NvmlHandle, NvmlLoadError> {
        let lease = acquire_nvml_lease()?;
        let module = lease.module();

        macro_rules! req {
            ($sym:literal) => {
                unsafe { required_proc(module, $sym)? }
            };
        }

        // SAFETY: Read-only NVML symbol lookups matching `nvml.h`.
        let handle = NvmlHandle {
            _lease: lease,
            device_get_count: req!("nvmlDeviceGetCount_v2"),
            device_get_handle_by_index: req!("nvmlDeviceGetHandleByIndex_v2"),
            device_get_name: req!("nvmlDeviceGetName"),
            device_get_utilization_rates: unsafe {
                optional_proc(module, "nvmlDeviceGetUtilizationRates")
            },
            device_get_memory_info: unsafe { optional_proc(module, "nvmlDeviceGetMemoryInfo") },
            device_get_clock_info: unsafe { optional_proc(module, "nvmlDeviceGetClockInfo") },
            device_get_temperature: unsafe { optional_proc(module, "nvmlDeviceGetTemperature") },
            device_get_power_usage: unsafe { optional_proc(module, "nvmlDeviceGetPowerUsage") },
            device_get_fan_speed: unsafe { optional_proc(module, "nvmlDeviceGetFanSpeed") },
            device_get_fan_speed_v2: unsafe { optional_proc(module, "nvmlDeviceGetFanSpeed_v2") },
            device_get_reasons: unsafe {
                optional_proc(module, "nvmlDeviceGetCurrentClocksEventReasons")
                    .or_else(|| optional_proc(module, "nvmlDeviceGetCurrentClocksThrottleReasons"))
            },
            device_get_violation_status: unsafe {
                optional_proc(module, "nvmlDeviceGetViolationStatus")
            },
            device_get_pcie_throughput: unsafe {
                optional_proc(module, "nvmlDeviceGetPcieThroughput")
            },
            device_get_max_pcie_gen: unsafe {
                optional_proc(module, "nvmlDeviceGetMaxPcieLinkGeneration")
            },
            device_get_max_pcie_width: unsafe {
                optional_proc(module, "nvmlDeviceGetMaxPcieLinkWidth")
            },
            device_get_pcie_gen: unsafe {
                optional_proc(module, "nvmlDeviceGetCurrPcieLinkGeneration")
            },
            device_get_pcie_width: unsafe {
                optional_proc(module, "nvmlDeviceGetCurrPcieLinkWidth")
            },
            device_get_pci_info: unsafe { optional_proc(module, "nvmlDeviceGetPciInfo_v3") },
            device_get_field_values: unsafe { optional_proc(module, "nvmlDeviceGetFieldValues") },
            cached_device: None,
        };

        Ok(handle)
    }

    fn with_nvml<T>(f: impl FnOnce(&mut NvmlHandle, &mut bool) -> Option<T>) -> Option<T> {
        let lock = NVML_STATE.get_or_init(|| Mutex::new(NvmlCache::Uninitialized));
        let mut guard = lock.lock().ok()?;
        let should_init = match &*guard {
            NvmlCache::Uninitialized => true,
            NvmlCache::Unavailable(at) => at.elapsed() >= UNAVAILABLE_COOLDOWN,
            NvmlCache::Loaded(_) => false,
        };
        if should_init {
            match load_nvml() {
                Ok(handle) => *guard = NvmlCache::Loaded(Box::new(handle)),
                Err(_) => {
                    *guard = NvmlCache::Unavailable(Instant::now());
                    return None;
                }
            }
        }
        let mut reinit_needed = false;
        let result = match &mut *guard {
            NvmlCache::Loaded(handle) => f(handle, &mut reinit_needed),
            _ => None,
        };
        if reinit_needed {
            *guard = NvmlCache::Uninitialized;
        }
        result
    }

    unsafe fn nvapi_query<T: Copy>(qi: NvApiQueryInterfaceFn, id: u32) -> Option<T> {
        let ptr = qi(id);
        if ptr.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy(&ptr))
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn load_nvapi() -> Option<NvApiHandle> {
        None
    }

    #[cfg(target_arch = "x86_64")]
    fn load_nvapi() -> Option<NvApiHandle> {
        let lease = acquire_nvapi_lease()?;
        // SAFETY: Read-only NVAPI QueryInterface IDs matching `nvapi.h`.
        let enum_gpus = unsafe {
            lease.query_interface::<NvApiEnumPhysicalGpusFn>(NVAPI_ID_ENUM_PHYSICAL_GPUS)
        }?;
        let get_full_name = unsafe { lease.query_interface(NVAPI_ID_GPU_GET_FULL_NAME) };
        let get_bus_id = unsafe { lease.query_interface(NVAPI_ID_GPU_GET_BUS_ID) };
        let get_dynamic_pstates_info_ex =
            unsafe { lease.query_interface(NVAPI_ID_GPU_GET_DYNAMIC_PSTATES_INFO_EX) };
        let get_all_clock_frequencies =
            unsafe { lease.query_interface(NVAPI_ID_GPU_GET_ALL_CLOCK_FREQUENCIES) };
        let get_memory_info = unsafe { lease.query_interface(NVAPI_ID_GPU_GET_MEMORY_INFO) };
        let get_memory_info_ex = unsafe { lease.query_interface(NVAPI_ID_GPU_GET_MEMORY_INFO_EX) };
        let get_thermal_settings =
            unsafe { lease.query_interface(NVAPI_ID_GPU_GET_THERMAL_SETTINGS) };
        let thermal_get_sensors =
            unsafe { lease.query_interface(NVAPI_ID_GPU_THERMAL_GET_SENSORS) };
        let get_volt_rails_status =
            unsafe { lease.query_interface(NVAPI_ID_GPU_CLIENT_VOLT_RAILS_GET_STATUS) };
        let get_perf_decrease =
            unsafe { lease.query_interface(NVAPI_ID_GPU_GET_PERF_DECREASE_INFO) };

        Some(NvApiHandle {
            _lease: lease,
            enum_gpus,
            get_full_name,
            get_bus_id,
            get_dynamic_pstates_info_ex,
            get_all_clock_frequencies,
            get_memory_info,
            get_memory_info_ex,
            get_thermal_settings,
            thermal_get_sensors,
            get_volt_rails_status,
            get_perf_decrease,
            cached_gpu: None,
        })
    }

    #[derive(Default)]
    struct NvApiQueryRequest<'a> {
        gpu_name_hint: &'a str,
        nvml_bus_id: Option<u32>,
        nvml_core_temp: Option<f64>,
        want_pstates: bool,
        want_clocks: bool,
        want_vram: bool,
        want_core_temp: bool,
        want_hotspot: bool,
        want_memory_temp: bool,
        want_voltage: bool,
        want_perf_decrease: bool,
    }

    #[derive(Default)]
    struct NvApiTelemetry {
        gpu_found: bool,
        hardware_name: String,
        usage_pct: Option<f64>,
        fb_usage_pct: Option<f64>,
        bus_usage_pct: Option<f64>,
        clock_mhz: Option<f64>,
        memory_clock_mhz: Option<f64>,
        vram_usage_pct: Option<f64>,
        core_temp: Option<f64>,
        hotspot_temp: Option<f64>,
        memory_temp: Option<f64>,
        voltage_v: Option<f64>,
        perf_decrease_flags: Option<u32>,
    }

    fn clear_nvapi_cached_gpu() {
        if let Some(lock) = NVAPI_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                if let NvApiCache::Loaded(nvapi) = &mut *guard {
                    nvapi.cached_gpu = None;
                }
            }
        }
    }

    fn nvapi_gpu_full_name(nvapi: &NvApiHandle, gpu: *mut c_void) -> Option<String> {
        let get_name = nvapi.get_full_name?;
        let mut buf = [0u8; 64];
        // SAFETY: `gpu` is a valid physical GPU handle and `buf` is 64 writable bytes.
        if unsafe { get_name(gpu, &mut buf) } != NVAPI_OK {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        (!name.is_empty()).then_some(name)
    }

    fn nvapi_read_vram_usage_pct(
        nvapi: &NvApiHandle,
        cached: &mut CachedNvApiGpu,
        fatal_status: &mut Option<i32>,
    ) -> Option<f64> {
        let selected = cached.handle;

        let try_ex_v1 = |fatal: &mut Option<i32>| -> Result<Option<f64>, i32> {
            let Some(get_ex) = nvapi.get_memory_info_ex else {
                return Err(NVAPI_INCOMPATIBLE_STRUCT_VERSION);
            };
            let mut info = NvGpuMemoryInfoExV1::new();
            // SAFETY: `info.version` matches `NvGpuMemoryInfoExV1`.
            let rc = unsafe { get_ex(selected, &mut info) };
            if rc == NVAPI_OK {
                return Ok(decode_nvapi_vram_usage_pct(
                    info.dedicated_video_memory,
                    info.cur_available_dedicated_video_memory,
                ));
            }
            if is_fatal_nvapi_error(rc) {
                *fatal = Some(rc);
            }
            Err(rc)
        };

        let try_v3 = |fatal: &mut Option<i32>| -> Result<Option<f64>, i32> {
            let Some(get_mem) = nvapi.get_memory_info else {
                return Err(NVAPI_INCOMPATIBLE_STRUCT_VERSION);
            };
            let mut info = NvDisplayDriverMemoryInfoV3::new();
            // SAFETY: `info.version` matches `NvDisplayDriverMemoryInfoV3`.
            let rc = unsafe {
                get_mem(
                    selected,
                    (&mut info as *mut NvDisplayDriverMemoryInfoV3).cast(),
                )
            };
            if rc == NVAPI_OK {
                return Ok(decode_nvapi_vram_usage_pct(
                    u64::from(info.dedicated_video_memory_kb),
                    u64::from(info.cur_available_dedicated_video_memory_kb),
                ));
            }
            if is_fatal_nvapi_error(rc) {
                *fatal = Some(rc);
            }
            Err(rc)
        };

        let try_v2 = |fatal: &mut Option<i32>| -> Result<Option<f64>, i32> {
            let Some(get_mem) = nvapi.get_memory_info else {
                return Err(NVAPI_INCOMPATIBLE_STRUCT_VERSION);
            };
            let mut info = NvDisplayDriverMemoryInfoV2::new();
            // SAFETY: `info.version` matches `NvDisplayDriverMemoryInfoV2`.
            let rc = unsafe {
                get_mem(
                    selected,
                    (&mut info as *mut NvDisplayDriverMemoryInfoV2).cast(),
                )
            };
            if rc == NVAPI_OK {
                return Ok(decode_nvapi_vram_usage_pct(
                    u64::from(info.dedicated_video_memory_kb),
                    u64::from(info.cur_available_dedicated_video_memory_kb),
                ));
            }
            if is_fatal_nvapi_error(rc) {
                *fatal = Some(rc);
            }
            Err(rc)
        };

        match cached.mem_info_mode {
            NvApiMemInfoMode::Unsupported => None,
            NvApiMemInfoMode::ExV1 => try_ex_v1(fatal_status).ok().flatten(),
            NvApiMemInfoMode::V3 => try_v3(fatal_status).ok().flatten(),
            NvApiMemInfoMode::V2 => try_v2(fatal_status).ok().flatten(),
            NvApiMemInfoMode::Unprobed => {
                if let Ok(val) = try_ex_v1(fatal_status) {
                    cached.mem_info_mode = NvApiMemInfoMode::ExV1;
                    return val;
                }
                if fatal_status.is_some() {
                    return None;
                }
                if let Ok(val) = try_v3(fatal_status) {
                    cached.mem_info_mode = NvApiMemInfoMode::V3;
                    return val;
                }
                if fatal_status.is_some() {
                    return None;
                }
                if let Ok(val) = try_v2(fatal_status) {
                    cached.mem_info_mode = NvApiMemInfoMode::V2;
                    return val;
                }
                if fatal_status.is_none() {
                    cached.mem_info_mode = NvApiMemInfoMode::Unsupported;
                }
                None
            }
        }
    }

    fn nvapi_read_thermal_settings(
        nvapi: &NvApiHandle,
        cached: &mut CachedNvApiGpu,
        fatal_status: &mut Option<i32>,
    ) -> (Option<f64>, Option<f64>, Option<f64>) {
        if cached.thermal_settings_unsupported {
            return (None, None, None);
        }
        let Some(get_thermal) = nvapi.get_thermal_settings else {
            cached.thermal_settings_unsupported = true;
            return (None, None, None);
        };
        let struct_size = std::mem::size_of::<NvGpuThermalSettingsV2>() as u32;
        let mut settings = NvGpuThermalSettingsV2 {
            version: (2u32 << 16) | struct_size,
            ..Default::default()
        };
        // SAFETY: `settings.version` matches `NvGpuThermalSettingsV2`.
        let mut status =
            unsafe { get_thermal(cached.handle, NVAPI_THERMAL_TARGET_ALL, &mut settings) };
        if status == NVAPI_INCOMPATIBLE_STRUCT_VERSION {
            settings = NvGpuThermalSettingsV2 {
                version: (1u32 << 16) | struct_size,
                ..Default::default()
            };
            // SAFETY: Fallback to v1 struct version.
            status = unsafe { get_thermal(cached.handle, NVAPI_THERMAL_TARGET_ALL, &mut settings) };
        }
        if status != NVAPI_OK {
            if is_fatal_nvapi_error(status) {
                *fatal_status = Some(status);
            } else {
                cached.thermal_settings_unsupported = true;
            }
            return (None, None, None);
        }

        let sensor_count = (settings.count as usize).min(settings.sensors.len());
        let mut gpu_temps = Vec::new();
        let mut mem_temp = None;
        for sensor in &settings.sensors[..sensor_count] {
            let temp = sensor.current_temp as f64;
            if !(1.0..=130.0).contains(&temp) {
                continue;
            }
            if sensor.target == NVAPI_THERMAL_TARGET_MEMORY {
                if mem_temp.is_none() {
                    mem_temp = Some(temp);
                }
            } else if sensor.target == NVAPI_THERMAL_TARGET_GPU {
                gpu_temps.push(temp);
            }
        }
        let core_temp = gpu_temps.first().copied();
        let mut hotspot_temp = None;
        if gpu_temps.len() >= 2 {
            let min_t = gpu_temps.iter().copied().fold(f64::INFINITY, f64::min);
            let max_t = gpu_temps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if max_t > min_t + 1.0 {
                hotspot_temp = Some(max_t);
            }
        }
        if mem_temp.is_none() && hotspot_temp.is_none() {
            cached.thermal_settings_no_extra = true;
        }
        (core_temp, hotspot_temp, mem_temp)
    }

    fn ensure_nvapi_gpu<'a>(
        nvapi: &'a mut NvApiHandle,
        nvml_bus_id: Option<u32>,
        gpu_name_hint: &str,
        reinit_nvapi: &mut bool,
    ) -> Option<&'a mut CachedNvApiGpu> {
        let hint_key = gpu_name_hint.trim().to_ascii_lowercase();
        let cache_matches = match nvapi.cached_gpu.as_ref() {
            Some(cached) => match nvml_bus_id {
                Some(target_bus) => cached.bus_id == Some(target_bus),
                None => hint_key.is_empty() || cached.matched_hint_key == hint_key,
            },
            None => false,
        };
        if !cache_matches {
            let mut handles = [std::ptr::null_mut(); 64];
            let mut count = 0u32;
            // SAFETY: Standard NVAPI physical GPU enumeration into 64-slot array.
            let enum_status = unsafe { (nvapi.enum_gpus)(&mut handles, &mut count) };
            if enum_status != NVAPI_OK || count == 0 {
                nvapi.cached_gpu = None;
                if enum_status == NVAPI_API_NOT_INITIALIZED {
                    *reinit_nvapi = true;
                }
                return None;
            }
            let count = (count as usize).min(handles.len());
            let mut picked = handles[0];
            let mut picked_bus: Option<u32> = None;
            let mut picked_name: Option<String> = None;

            if let (Some(target_bus), Some(get_bus_id)) = (nvml_bus_id, nvapi.get_bus_id) {
                for &gpu in &handles[..count] {
                    if gpu.is_null() {
                        continue;
                    }
                    let mut bus = 0u32;
                    // SAFETY: `gpu` is a valid physical GPU handle.
                    if unsafe { get_bus_id(gpu, &mut bus) } == NVAPI_OK && bus == target_bus {
                        picked = gpu;
                        picked_bus = Some(bus);
                        break;
                    }
                }
            } else if !hint_key.is_empty() {
                for &gpu in &handles[..count] {
                    if gpu.is_null() {
                        continue;
                    }
                    if let Some(name) = nvapi_gpu_full_name(nvapi, gpu) {
                        let name_lower = name.to_ascii_lowercase();
                        if name_lower.contains(&hint_key) || hint_key.contains(&name_lower) {
                            picked = gpu;
                            picked_name = Some(name);
                            break;
                        }
                    }
                }
            }

            if picked.is_null() {
                nvapi.cached_gpu = None;
                return None;
            }
            if picked_bus.is_none() {
                if let Some(get_bus_id) = nvapi.get_bus_id {
                    let mut bus = 0u32;
                    // SAFETY: `picked` is non-null and from `enum_gpus`.
                    if unsafe { get_bus_id(picked, &mut bus) } == NVAPI_OK {
                        picked_bus = Some(bus);
                    }
                }
            }
            let hardware_name = picked_name
                .or_else(|| nvapi_gpu_full_name(nvapi, picked))
                .unwrap_or_else(|| "NVIDIA GPU".to_string());

            nvapi.cached_gpu = Some(CachedNvApiGpu {
                handle: picked,
                hardware_name,
                bus_id: picked_bus,
                matched_hint_key: hint_key,
                thermal_sensors_mask: None,
                thermal_settings_unsupported: false,
                thermal_settings_no_extra: false,
                volt_rails_unsupported: false,
                perf_decrease_unsupported: false,
                pstates_unsupported: false,
                clocks_unsupported: false,
                mem_info_mode: NvApiMemInfoMode::Unprobed,
            });
        }
        nvapi.cached_gpu.as_mut()
    }

    fn query_nvapi_telemetry(req: &NvApiQueryRequest<'_>) -> NvApiTelemetry {
        let mut out = NvApiTelemetry::default();
        if !req.want_pstates
            && !req.want_clocks
            && !req.want_vram
            && !req.want_core_temp
            && !req.want_hotspot
            && !req.want_memory_temp
            && !req.want_voltage
            && !req.want_perf_decrease
        {
            return out;
        }
        let lock = NVAPI_STATE.get_or_init(|| Mutex::new(NvApiCache::Uninitialized));
        let Ok(mut guard) = lock.lock() else {
            return out;
        };
        let should_init = match &*guard {
            NvApiCache::Uninitialized => true,
            NvApiCache::Unavailable(at) => at.elapsed() >= UNAVAILABLE_COOLDOWN,
            NvApiCache::Loaded(_) => false,
        };
        if should_init {
            match load_nvapi() {
                Some(h) => *guard = NvApiCache::Loaded(h),
                None => {
                    *guard = NvApiCache::Unavailable(Instant::now());
                    return out;
                }
            }
        }
        let mut reinit_nvapi = false;
        if let NvApiCache::Loaded(nvapi) = &mut *guard {
            if ensure_nvapi_gpu(nvapi, req.nvml_bus_id, req.gpu_name_hint, &mut reinit_nvapi)
                .is_some()
            {
                let mut fatal_status = None;
                let mut cached = nvapi.cached_gpu.take().unwrap();
                let selected = cached.handle;
                out.gpu_found = true;
                out.hardware_name = cached.hardware_name.clone();

                if fatal_status.is_none() && req.want_pstates && !cached.pstates_unsupported {
                    if let Some(get_pstates) = nvapi.get_dynamic_pstates_info_ex {
                        let mut info = NvGpuDynamicPstatesInfoExV1::new();
                        // SAFETY: `info.version` matches `NvGpuDynamicPstatesInfoExV1`.
                        let rc = unsafe { get_pstates(selected, &mut info) };
                        if rc == NVAPI_OK {
                            out.usage_pct =
                                decode_nvapi_pstate_util(&info, NVAPI_GPU_UTIL_DOMAIN_GPU);
                            out.fb_usage_pct =
                                decode_nvapi_pstate_util(&info, NVAPI_GPU_UTIL_DOMAIN_FB);
                            out.bus_usage_pct =
                                decode_nvapi_pstate_util(&info, NVAPI_GPU_UTIL_DOMAIN_BUS);
                        } else if is_fatal_nvapi_error(rc) {
                            fatal_status = Some(rc);
                        } else {
                            cached.pstates_unsupported = true;
                        }
                    } else {
                        cached.pstates_unsupported = true;
                    }
                }

                if fatal_status.is_none() && req.want_clocks && !cached.clocks_unsupported {
                    if let Some(get_clocks) = nvapi.get_all_clock_frequencies {
                        let mut clocks = NvGpuClockFrequenciesV2::new_current();
                        // SAFETY: `clocks.version` matches `NvGpuClockFrequenciesV2`.
                        let rc = unsafe { get_clocks(selected, &mut clocks) };
                        if rc == NVAPI_OK {
                            out.clock_mhz =
                                decode_nvapi_clock_mhz(&clocks, NVAPI_GPU_PUBLIC_CLOCK_GRAPHICS);
                            out.memory_clock_mhz =
                                decode_nvapi_clock_mhz(&clocks, NVAPI_GPU_PUBLIC_CLOCK_MEMORY);
                        } else if is_fatal_nvapi_error(rc) {
                            fatal_status = Some(rc);
                        } else {
                            cached.clocks_unsupported = true;
                        }
                    } else {
                        cached.clocks_unsupported = true;
                    }
                }

                if fatal_status.is_none() && req.want_vram {
                    out.vram_usage_pct =
                        nvapi_read_vram_usage_pct(nvapi, &mut cached, &mut fatal_status);
                }

                if fatal_status.is_none()
                    && req.want_perf_decrease
                    && !cached.perf_decrease_unsupported
                {
                    if let Some(get_perf) = nvapi.get_perf_decrease {
                        let mut flags = 0u32;
                        // SAFETY: `selected` is valid and `flags` is stack storage.
                        let status = unsafe { get_perf(selected, &mut flags) };
                        if status == NVAPI_OK {
                            out.perf_decrease_flags = Some(flags);
                        } else if is_fatal_nvapi_error(status) {
                            fatal_status = Some(status);
                        } else {
                            cached.perf_decrease_unsupported = true;
                        }
                    } else {
                        cached.perf_decrease_unsupported = true;
                    }
                }

                let mut queried_public_thermal = false;
                let mut pub_hotspot = None;
                let mut pub_mem = None;
                if fatal_status.is_none() && req.want_core_temp {
                    queried_public_thermal = true;
                    let (core, hs, mem) =
                        nvapi_read_thermal_settings(nvapi, &mut cached, &mut fatal_status);
                    out.core_temp = core;
                    pub_hotspot = hs;
                    pub_mem = mem;
                }

                if fatal_status.is_none()
                    && (req.want_hotspot
                        || req.want_memory_temp
                        || (req.want_core_temp && out.core_temp.is_none()))
                {
                    if let Some(thermal_get_sensors) = nvapi.thermal_get_sensors {
                        if cached.thermal_sensors_mask.is_none() {
                            let mut valid_mask = 0u32;
                            for bit in 0..32u32 {
                                let mut probe = NvGpuThermalSensorsV2::new(1u32 << bit);
                                // SAFETY: `probe.version` matches `NvGpuThermalSensorsV2`.
                                let rc = unsafe { thermal_get_sensors(selected, &mut probe) };
                                if rc == NVAPI_OK {
                                    valid_mask |= 1u32 << bit;
                                } else if is_fatal_nvapi_error(rc) {
                                    fatal_status = Some(rc);
                                    break;
                                }
                            }
                            if fatal_status.is_none() {
                                cached.thermal_sensors_mask = Some(valid_mask);
                            }
                        }

                        if fatal_status.is_none() {
                            if let Some(valid_mask) =
                                cached.thermal_sensors_mask.filter(|&m| m != 0)
                            {
                                let mut sensors = NvGpuThermalSensorsV2::new(valid_mask);
                                // SAFETY: `sensors.version` matches `NvGpuThermalSensorsV2`.
                                let rc = unsafe { thermal_get_sensors(selected, &mut sensors) };
                                if rc == NVAPI_OK {
                                    let core_ref = req.nvml_core_temp.or(out.core_temp);
                                    let (hs, mem) = select_thermal_sensor_channels(
                                        valid_mask,
                                        &sensors.temperatures,
                                        core_ref,
                                    );
                                    if req.want_core_temp
                                        && out.core_temp.is_none()
                                        && (valid_mask & 1) != 0
                                    {
                                        out.core_temp = decode_q24_8_temp(sensors.temperatures[0]);
                                    }
                                    if req.want_hotspot {
                                        out.hotspot_temp = hs;
                                    }
                                    if req.want_memory_temp {
                                        out.memory_temp = mem;
                                    }
                                } else if is_fatal_nvapi_error(rc) {
                                    fatal_status = Some(rc);
                                }
                            }
                        }
                    }
                }

                if fatal_status.is_none() {
                    if req.want_hotspot && out.hotspot_temp.is_none() {
                        out.hotspot_temp = pub_hotspot;
                    }
                    if req.want_memory_temp && out.memory_temp.is_none() {
                        out.memory_temp = pub_mem;
                    }
                    let need_public_fallback = !queried_public_thermal
                        && !cached.thermal_settings_unsupported
                        && !cached.thermal_settings_no_extra
                        && ((req.want_hotspot && out.hotspot_temp.is_none())
                            || (req.want_memory_temp && out.memory_temp.is_none()));
                    if need_public_fallback {
                        let (_, hs, mem) =
                            nvapi_read_thermal_settings(nvapi, &mut cached, &mut fatal_status);
                        if req.want_hotspot && out.hotspot_temp.is_none() {
                            out.hotspot_temp = hs;
                        }
                        if req.want_memory_temp && out.memory_temp.is_none() {
                            out.memory_temp = mem;
                        }
                    }
                }

                if fatal_status.is_none() && req.want_voltage && !cached.volt_rails_unsupported {
                    if let Some(get_volt) = nvapi.get_volt_rails_status {
                        let mut status = NvGpuClientVoltRailsStatusV1::new();
                        // SAFETY: `status.version` matches `NvGpuClientVoltRailsStatusV1`.
                        let rc = unsafe { get_volt(selected, &mut status) };
                        if rc == NVAPI_OK {
                            out.voltage_v = decode_nvapi_voltage_uv(status.curr_voltage_uv);
                        } else if is_fatal_nvapi_error(rc) {
                            fatal_status = Some(rc);
                        } else {
                            cached.volt_rails_unsupported = true;
                        }
                    } else {
                        cached.volt_rails_unsupported = true;
                    }
                }

                if let Some(status) = fatal_status {
                    nvapi.cached_gpu = None;
                    if status == NVAPI_API_NOT_INITIALIZED {
                        reinit_nvapi = true;
                    }
                } else {
                    nvapi.cached_gpu = Some(cached);
                }
            }
        }
        if reinit_nvapi {
            *guard = NvApiCache::Uninitialized;
        }
        out
    }

    fn device_name_string(nvml: &NvmlHandle, device: *mut c_void) -> Option<String> {
        let mut buf = [0u8; 128];
        // SAFETY: `device` is valid and `buf` holds 128 writable bytes.
        if unsafe { (nvml.device_get_name)(device, buf.as_mut_ptr().cast(), buf.len() as u32) }
            != NVML_SUCCESS
        {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        (!name.is_empty()).then_some(name)
    }

    fn select_device(nvml: &NvmlHandle, gpu_name: &str) -> Option<(u32, *mut c_void, String)> {
        let mut count = 0u32;
        // SAFETY: Valid NVML device count query.
        if unsafe { (nvml.device_get_count)(&mut count) } != NVML_SUCCESS || count == 0 {
            return None;
        }
        let target_lower = gpu_name.trim().to_ascii_lowercase();
        let mut first: Option<(u32, *mut c_void, String)> = None;

        for idx in 0..count {
            let mut handle = std::ptr::null_mut();
            // SAFETY: `idx < count`.
            if unsafe { (nvml.device_get_handle_by_index)(idx, &mut handle) } != NVML_SUCCESS
                || handle.is_null()
            {
                continue;
            }
            let name = device_name_string(nvml, handle).unwrap_or_else(|| "NVIDIA GPU".to_string());
            let name_lower = name.to_ascii_lowercase();
            if !target_lower.is_empty()
                && (name_lower.contains(&target_lower) || target_lower.contains(&name_lower))
            {
                return Some((idx, handle, name));
            }
            if first.is_none() {
                first = Some((idx, handle, name));
            }
        }
        first
    }

    fn resolve_primary_device(
        nvml: &mut NvmlHandle,
        gpu_name: &str,
    ) -> Option<(*mut c_void, String, Option<u32>)> {
        let hint_key = gpu_name.trim().to_ascii_lowercase();
        if let Some(cached) = nvml.cached_device.as_ref() {
            if hint_key.is_empty() || cached.hint_key == hint_key {
                return Some((
                    cached.handle,
                    cached.hardware_name.clone(),
                    cached.pci_bus_id,
                ));
            }
        }
        let (_idx, handle, detected_name) = select_device(nvml, gpu_name)?;
        let pci_bus_id = nvml.device_get_pci_info.and_then(|get_pci| {
            let mut info = NvmlPciInfoV3::default();
            // SAFETY: `handle` is valid and `info` matches `nvmlPciInfo_t`.
            (unsafe { get_pci(handle, &mut info) } == NVML_SUCCESS).then_some(info.bus)
        });
        nvml.cached_device = Some(CachedNvmlDevice {
            handle,
            hardware_name: detected_name.clone(),
            pci_bus_id,
            hint_key,
            pcie_link: None,
            pcie_throughput_unsupported: false,
            mem_temp_nvml_unsupported: false,
            prev_violations: [None; 6],
            last_violation_pct: [0.0; 6],
            violations_unsupported: [false; 6],
        });
        Some((handle, detected_name, pci_bus_id))
    }

    fn read_memory_temperature(
        nvml: &mut NvmlHandle,
        device: *mut c_void,
        fatal_error: &mut Option<i32>,
    ) -> Option<f64> {
        if nvml
            .cached_device
            .as_ref()
            .is_some_and(|d| d.mem_temp_nvml_unsupported)
        {
            return None;
        }
        let get_fields = nvml.device_get_field_values?;
        let mut fv = NvmlFieldValue {
            field_id: NVML_FI_DEV_MEMORY_TEMP,
            scope_id: 0,
            ..Default::default()
        };
        // SAFETY: `device` is valid and `fv` matches `nvmlFieldValue_t`.
        let status = unsafe { get_fields(device, 1, &mut fv) };
        if status == NVML_ERROR_NOT_SUPPORTED {
            if let Some(d) = nvml.cached_device.as_mut() {
                d.mem_temp_nvml_unsupported = true;
            }
            return None;
        }
        if !record_nvml_status(status, fatal_error) {
            return None;
        }
        if fv.nvml_return == NVML_ERROR_NOT_SUPPORTED {
            if let Some(d) = nvml.cached_device.as_mut() {
                d.mem_temp_nvml_unsupported = true;
            }
            return None;
        }
        if !record_nvml_status(fv.nvml_return, fatal_error) {
            return None;
        }
        // SAFETY: Union variant matches `fv.value_type` returned by NVML.
        let temp = unsafe {
            match fv.value_type {
                NVML_VALUE_TYPE_DOUBLE => fv.value.d_val,
                NVML_VALUE_TYPE_UNSIGNED_INT => fv.value.ui_val as f64,
                NVML_VALUE_TYPE_UNSIGNED_LONG => fv.value.ul_val as f64,
                NVML_VALUE_TYPE_UNSIGNED_LONG_LONG => fv.value.ull_val as f64,
                NVML_VALUE_TYPE_SIGNED_LONG_LONG => fv.value.sll_val as f64,
                NVML_VALUE_TYPE_SIGNED_INT => fv.value.si_val as f64,
                _ => return None,
            }
        };
        (temp.is_finite() && (1.0..=130.0).contains(&temp)).then_some(temp)
    }

    fn read_violation_pct(
        nvml: &mut NvmlHandle,
        device: *mut c_void,
        policy: u32,
        fatal_error: &mut Option<i32>,
    ) -> Option<f64> {
        let idx = policy as usize;
        if idx >= 6 {
            return None;
        }
        if nvml
            .cached_device
            .as_ref()
            .is_some_and(|d| d.violations_unsupported[idx])
        {
            return None;
        }
        let get_viol = nvml.device_get_violation_status?;
        let mut curr = NvmlViolationTime::default();
        // SAFETY: `device` is valid and `curr` matches `nvmlViolationTime_t`.
        let status = unsafe { get_viol(device, policy, &mut curr) };
        if status == NVML_ERROR_NOT_SUPPORTED {
            if let Some(d) = nvml.cached_device.as_mut() {
                d.violations_unsupported[idx] = true;
            }
            return None;
        }
        if !record_nvml_status(status, fatal_error) {
            return None;
        }
        let Some(cached) = nvml.cached_device.as_mut() else {
            return Some(0.0);
        };
        let pct = match cached.prev_violations[idx] {
            None => {
                cached.prev_violations[idx] = Some(curr);
                cached.last_violation_pct[idx] = 0.0;
                0.0
            }
            Some(prev) => {
                if let Some(delta_pct) = compute_violation_pct(prev, curr) {
                    cached.prev_violations[idx] = Some(curr);
                    cached.last_violation_pct[idx] = delta_pct;
                    delta_pct
                } else {
                    if curr.reference_time < prev.reference_time {
                        cached.prev_violations[idx] = Some(curr);
                    }
                    cached.last_violation_pct[idx]
                }
            }
        };
        Some(pct)
    }

    fn pcie_per_lane_kbps(gen: u32) -> Option<f64> {
        match gen {
            1 => Some(250_000.0),
            2 => Some(500_000.0),
            3 => Some(984_600.0),
            4 => Some(1_969_200.0),
            5 => Some(3_938_500.0),
            6 => Some(7_877_000.0),
            _ => None,
        }
    }

    fn resolve_cached_pcie_link(
        nvml: &mut NvmlHandle,
        device: *mut c_void,
        fatal_error: &mut Option<i32>,
    ) -> Option<(u32, u32)> {
        if let Some(Some(link)) = nvml.cached_device.as_ref().and_then(|d| d.pcie_link) {
            return Some(link);
        }
        if let Some(Some(None)) = nvml.cached_device.as_ref().map(|d| d.pcie_link) {
            return None;
        }
        let get_gen = nvml.device_get_max_pcie_gen.or(nvml.device_get_pcie_gen)?;
        let get_width = nvml
            .device_get_max_pcie_width
            .or(nvml.device_get_pcie_width)?;

        let mut gen = 0u32;
        let mut width = 0u32;
        // SAFETY: `device` is a valid NVML device handle.
        let gen_status = unsafe { get_gen(device, &mut gen) };
        let width_status = unsafe { get_width(device, &mut width) };
        if gen_status == NVML_ERROR_NOT_SUPPORTED || width_status == NVML_ERROR_NOT_SUPPORTED {
            if let Some(d) = nvml.cached_device.as_mut() {
                d.pcie_link = Some(None);
            }
            return None;
        }
        if !record_nvml_status(gen_status, fatal_error)
            || !record_nvml_status(width_status, fatal_error)
            || width == 0
            || pcie_per_lane_kbps(gen).is_none()
        {
            return None;
        }
        let link = (gen, width);
        if let Some(d) = nvml.cached_device.as_mut() {
            d.pcie_link = Some(Some(link));
        }
        Some(link)
    }

    fn read_pcie_bus_usage(
        nvml: &mut NvmlHandle,
        device: *mut c_void,
        fatal_error: &mut Option<i32>,
    ) -> Option<f64> {
        if nvml
            .cached_device
            .as_ref()
            .is_some_and(|d| d.pcie_throughput_unsupported)
        {
            return None;
        }
        let get_tp = nvml.device_get_pcie_throughput?;
        let (gen, width) = resolve_cached_pcie_link(nvml, device, fatal_error)?;
        let per_lane = pcie_per_lane_kbps(gen)?;

        let mut tx_kbps = 0u32;
        let mut rx_kbps = 0u32;
        // SAFETY: `device` is a valid NVML device handle.
        let tx_status = unsafe { get_tp(device, NVML_PCIE_UTIL_TX_BYTES, &mut tx_kbps) };
        let rx_status = unsafe { get_tp(device, NVML_PCIE_UTIL_RX_BYTES, &mut rx_kbps) };
        if tx_status == NVML_ERROR_NOT_SUPPORTED && rx_status == NVML_ERROR_NOT_SUPPORTED {
            if let Some(d) = nvml.cached_device.as_mut() {
                d.pcie_throughput_unsupported = true;
            }
            return None;
        }
        let tx_ok = record_nvml_status(tx_status, fatal_error);
        let rx_ok = record_nvml_status(rx_status, fatal_error);
        if !tx_ok && !rx_ok {
            return None;
        }
        let peak_kbps = match (tx_ok, rx_ok) {
            (true, true) => tx_kbps.max(rx_kbps) as f64,
            (true, false) => tx_kbps as f64,
            (false, true) => rx_kbps as f64,
            (false, false) => return None,
        };
        let max_dir_kbps = per_lane * width as f64;
        let pct = (peak_kbps / max_dir_kbps * 100.0).clamp(0.0, 100.0);
        pct.is_finite().then_some(pct)
    }

    fn read_fan_pct(
        nvml: &NvmlHandle,
        device: *mut c_void,
        fan_idx: u32,
        fatal_error: &mut Option<i32>,
    ) -> Option<u32> {
        let mut speed = 0u32;
        if let Some(v2) = nvml.device_get_fan_speed_v2 {
            // SAFETY: `device` is a valid NVML device handle.
            if record_nvml_status(unsafe { v2(device, fan_idx, &mut speed) }, fatal_error) {
                return Some(speed);
            }
            if fatal_error.is_some() {
                return None;
            }
        }
        if fan_idx == 0 {
            if let Some(v1) = nvml.device_get_fan_speed {
                // SAFETY: `device` is a valid NVML device handle.
                if record_nvml_status(unsafe { v1(device, &mut speed) }, fatal_error) {
                    return Some(speed);
                }
            }
        }
        None
    }

    /// Returns `true` if NVAPI can be initialized and exposes at least one physical GPU.
    pub fn is_nvapi_available() -> bool {
        let lock = NVAPI_STATE.get_or_init(|| Mutex::new(NvApiCache::Uninitialized));
        let Ok(mut guard) = lock.lock() else {
            return false;
        };
        let should_init = match &*guard {
            NvApiCache::Uninitialized => true,
            NvApiCache::Unavailable(at) => at.elapsed() >= UNAVAILABLE_COOLDOWN,
            NvApiCache::Loaded(_) => false,
        };
        if should_init {
            match load_nvapi() {
                Some(h) => *guard = NvApiCache::Loaded(h),
                None => {
                    *guard = NvApiCache::Unavailable(Instant::now());
                    return false;
                }
            }
        }
        let mut reinit_nvapi = false;
        let available = match &mut *guard {
            NvApiCache::Loaded(nvapi) => {
                ensure_nvapi_gpu(nvapi, None, "", &mut reinit_nvapi).is_some()
            }
            _ => false,
        };
        if reinit_nvapi {
            *guard = NvApiCache::Uninitialized;
        }
        available
    }

    /// Returns `true` if NVML can be initialized and reports at least one device.
    pub fn is_nvml_available() -> bool {
        with_nvml(|nvml, reinit| {
            if nvml.cached_device.is_some() {
                return Some(true);
            }
            let mut count = 0u32;
            // SAFETY: Valid NVML device count call.
            let status = unsafe { (nvml.device_get_count)(&mut count) };
            if status == NVML_SUCCESS {
                (count > 0).then_some(true)
            } else {
                if requires_nvml_reinit(status) {
                    *reinit = true;
                }
                None
            }
        })
        .unwrap_or(false)
    }

    fn try_collect_nvapi_only(
        gpu_name: &str,
        gpu_vendor: &str,
        required_only: Option<&[String]>,
    ) -> Option<Vec<SensorReading>> {
        let want_usage = is_id_needed(required_only, "gpu.usage");
        let want_fb = is_id_needed(required_only, "gpu.fb_usage");
        let want_bus = is_id_needed(required_only, "gpu.bus_interface_usage");
        let want_clock = is_id_needed(required_only, "gpu.clock");
        let want_mem_clock = is_id_needed(required_only, "gpu.memory_clock");
        let want_vram = is_id_needed(required_only, "gpu.vram_usage");
        let want_core_temp = is_id_needed(required_only, "gpu.temperature");
        let want_hotspot = is_id_needed(required_only, "gpu.hot_spot_temperature");
        let want_mem_temp = is_id_needed(required_only, "gpu.memory_temperature");
        let want_voltage = is_id_needed(required_only, "gpu.voltage");
        let want_lim_power = is_id_needed(required_only, "gpu.limit_power");
        let want_lim_thermal = is_id_needed(required_only, "gpu.limit_thermal");

        let data = query_nvapi_telemetry(&NvApiQueryRequest {
            gpu_name_hint: gpu_name,
            nvml_bus_id: None,
            nvml_core_temp: None,
            want_pstates: want_usage || want_fb || want_bus,
            want_clocks: want_clock || want_mem_clock,
            want_vram,
            want_core_temp,
            want_hotspot,
            want_memory_temp: want_mem_temp,
            want_voltage,
            want_perf_decrease: want_lim_power || want_lim_thermal,
        });
        if !data.gpu_found {
            return None;
        }

        let hardware_name = if gpu_name.trim().is_empty() {
            data.hardware_name.as_str()
        } else {
            gpu_name
        };
        let vendor = if gpu_vendor.trim().is_empty() {
            "NVIDIA"
        } else {
            gpu_vendor
        };
        const NVAPI_SOURCE: &str = "nvapi";
        let mut out = Vec::with_capacity(12);

        if want_usage {
            if let Some(val) = data.usage_pct {
                out.push(make_reading(
                    "gpu.usage",
                    "GPU Usage",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Load",
                    Some(val),
                    "%",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_fb {
            if let Some(val) = data.fb_usage_pct {
                out.push(make_reading(
                    "gpu.fb_usage",
                    "GPU Frame Buffer Usage",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Load",
                    Some(val),
                    "%",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_vram {
            if let Some(val) = data.vram_usage_pct {
                out.push(make_reading(
                    "gpu.vram_usage",
                    "GPU VRAM Usage",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Load",
                    Some(val),
                    "%",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_clock {
            if let Some(val) = data.clock_mhz {
                out.push(make_reading(
                    "gpu.clock",
                    "GPU Clock",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Clock",
                    Some(val),
                    "MHz",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_mem_clock {
            if let Some(val) = data.memory_clock_mhz {
                out.push(make_reading(
                    "gpu.memory_clock",
                    "GPU Memory Clock",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Clock",
                    Some(val),
                    "MHz",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_core_temp {
            if let Some(val) = data.core_temp {
                out.push(make_reading(
                    "gpu.temperature",
                    "GPU Temperature",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Temperature",
                    Some(val),
                    "degC",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_mem_temp {
            if let Some(val) = data.memory_temp {
                out.push(make_reading(
                    "gpu.memory_temperature",
                    "GPU Memory Temperature",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Temperature",
                    Some(val),
                    "degC",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_hotspot {
            if let Some(val) = data.hotspot_temp {
                out.push(make_reading(
                    "gpu.hot_spot_temperature",
                    "GPU Hot Spot Temperature",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Temperature",
                    Some(val),
                    "degC",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_voltage {
            if let Some(val) = data.voltage_v {
                out.push(make_reading(
                    "gpu.voltage",
                    "GPU Voltage",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Voltage",
                    Some(val),
                    "V",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_lim_power {
            if let Some(flags) = data.perf_decrease_flags {
                out.push(make_reading(
                    "gpu.limit_power",
                    "GPU Power Limit",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Load",
                    Some(decode_limit_power(0, Some(flags))),
                    "%",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_lim_thermal {
            if let Some(flags) = data.perf_decrease_flags {
                out.push(make_reading(
                    "gpu.limit_thermal",
                    "GPU Thermal Limit",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Load",
                    Some(decode_limit_thermal(0, Some(flags))),
                    "%",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }
        if want_bus {
            if let Some(val) = data.bus_usage_pct {
                out.push(make_reading(
                    "gpu.bus_interface_usage",
                    "GPU Bus Interface Usage",
                    SensorCategory::Gpu,
                    hardware_name,
                    "Load",
                    Some(val),
                    "%",
                    vendor,
                    NVAPI_SOURCE,
                ));
            }
        }

        for &id in NVAPI_FALLBACK_TO_NVML_IDS {
            if is_id_needed(required_only, id)
                && !out
                    .iter()
                    .any(|r| r.id == id && r.available && r.value.is_some())
            {
                return None;
            }
        }

        Some(out)
    }

    /// Collects NVIDIA GPU telemetry (NVAPI-first, lazy NVML fallback).
    pub fn collect(
        gpu_name: &str,
        gpu_vendor: &str,
        required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        if !is_needed(required_only, NVIDIA_SENSOR_IDS) {
            return Vec::new();
        }

        if !requires_nvml(required_only) {
            if let Some(readings) = try_collect_nvapi_only(gpu_name, gpu_vendor, required_only) {
                return readings;
            }
        }

        collect_with_nvml(gpu_name, gpu_vendor, required_only)
    }

    fn collect_with_nvml(
        gpu_name: &str,
        gpu_vendor: &str,
        required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        with_nvml(|nvml, reinit_needed| {
            let (device, detected_name, pci_bus_id) = resolve_primary_device(nvml, gpu_name)?;
            let hardware_name = if gpu_name.trim().is_empty() {
                detected_name.as_str()
            } else {
                gpu_name
            };
            let vendor = if gpu_vendor.trim().is_empty() {
                "NVIDIA"
            } else {
                gpu_vendor
            };
            const SOURCE: &str = "nvml";
            const NVAPI_SOURCE: &str = "nvapi";

            let mut out = Vec::with_capacity(17);
            let mut fatal_error: Option<i32> = None;

            if fatal_error.is_none() && is_needed(required_only, &["gpu.usage", "gpu.fb_usage"]) {
                if let Some(get_util) = nvml.device_get_utilization_rates {
                    let mut util = NvmlUtilization::default();
                    // SAFETY: `device` is a valid NVML device handle.
                    if record_nvml_status(unsafe { get_util(device, &mut util) }, &mut fatal_error)
                    {
                        if is_id_needed(required_only, "gpu.usage") {
                            out.push(make_reading(
                                "gpu.usage",
                                "GPU Usage",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Load",
                                Some((util.gpu as f64).clamp(0.0, 100.0)),
                                "%",
                                vendor,
                                SOURCE,
                            ));
                        }
                        if is_id_needed(required_only, "gpu.fb_usage") {
                            out.push(make_reading(
                                "gpu.fb_usage",
                                "GPU Frame Buffer Usage",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Load",
                                Some((util.memory as f64).clamp(0.0, 100.0)),
                                "%",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                }
            }

            if fatal_error.is_none() && is_id_needed(required_only, "gpu.vram_usage") {
                if let Some(get_mem) = nvml.device_get_memory_info {
                    let mut mem = NvmlMemory::default();
                    // SAFETY: `device` is a valid NVML device handle.
                    if record_nvml_status(unsafe { get_mem(device, &mut mem) }, &mut fatal_error)
                        && mem.total > 0
                    {
                        let pct = (mem.used as f64 / mem.total as f64 * 100.0).clamp(0.0, 100.0);
                        out.push(make_reading(
                            "gpu.vram_usage",
                            "GPU VRAM Usage",
                            SensorCategory::Gpu,
                            hardware_name,
                            "Load",
                            Some(pct),
                            "%",
                            vendor,
                            SOURCE,
                        ));
                    }
                }
            }

            if fatal_error.is_none() {
                if let Some(get_clock) = nvml.device_get_clock_info {
                    if is_id_needed(required_only, "gpu.clock") {
                        let mut mhz = 0u32;
                        // SAFETY: `device` is a valid NVML device handle.
                        if record_nvml_status(
                            unsafe { get_clock(device, NVML_CLOCK_GRAPHICS, &mut mhz) },
                            &mut fatal_error,
                        ) {
                            out.push(make_reading(
                                "gpu.clock",
                                "GPU Clock",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Clock",
                                Some(mhz as f64),
                                "MHz",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                    if fatal_error.is_none() && is_id_needed(required_only, "gpu.memory_clock") {
                        let mut mhz = 0u32;
                        // SAFETY: `device` is a valid NVML device handle.
                        if record_nvml_status(
                            unsafe { get_clock(device, NVML_CLOCK_MEM, &mut mhz) },
                            &mut fatal_error,
                        ) {
                            out.push(make_reading(
                                "gpu.memory_clock",
                                "GPU Memory Clock",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Clock",
                                Some(mhz as f64),
                                "MHz",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                }
            }

            let mut core_temp: Option<f64> = None;
            if fatal_error.is_none() && is_id_needed(required_only, "gpu.temperature") {
                if let Some(get_temp) = nvml.device_get_temperature {
                    let mut temp = 0u32;
                    // SAFETY: `device` is a valid NVML device handle.
                    if record_nvml_status(
                        unsafe { get_temp(device, NVML_TEMPERATURE_GPU, &mut temp) },
                        &mut fatal_error,
                    ) {
                        core_temp = Some(temp as f64);
                        out.push(make_reading(
                            "gpu.temperature",
                            "GPU Temperature",
                            SensorCategory::Gpu,
                            hardware_name,
                            "Temperature",
                            core_temp,
                            "degC",
                            vendor,
                            SOURCE,
                        ));
                    }
                }
            }

            if fatal_error.is_none() && is_id_needed(required_only, "gpu.power") {
                if let Some(get_power) = nvml.device_get_power_usage {
                    let mut mw = 0u32;
                    // SAFETY: `device` is a valid NVML device handle.
                    if record_nvml_status(unsafe { get_power(device, &mut mw) }, &mut fatal_error) {
                        out.push(make_reading(
                            "gpu.power",
                            "GPU Power",
                            SensorCategory::Gpu,
                            hardware_name,
                            "Power",
                            Some(mw as f64 / 1000.0),
                            "W",
                            vendor,
                            SOURCE,
                        ));
                    }
                }
            }

            if fatal_error.is_none() && is_id_needed(required_only, "gpu.fan_speed") {
                if let Some(speed) = read_fan_pct(nvml, device, 0, &mut fatal_error) {
                    out.push(make_reading(
                        "gpu.fan_speed",
                        "GPU Fan Speed",
                        SensorCategory::Gpu,
                        hardware_name,
                        "Control",
                        Some((speed as f64).clamp(0.0, 100.0)),
                        "%",
                        vendor,
                        SOURCE,
                    ));
                }
            }

            let need_mem_temp = is_id_needed(required_only, "gpu.memory_temperature");
            let need_hotspot = is_id_needed(required_only, "gpu.hot_spot_temperature");
            let need_voltage = is_id_needed(required_only, "gpu.voltage");

            let nvml_mem_temp = if fatal_error.is_none() && need_mem_temp {
                read_memory_temperature(nvml, device, &mut fatal_error)
            } else {
                None
            };

            let need_lim_power = is_id_needed(required_only, "gpu.limit_power");
            let need_lim_thermal = is_id_needed(required_only, "gpu.limit_thermal");
            let need_lim_voltage = is_id_needed(required_only, "gpu.limit_voltage");
            let need_lim_rel = is_id_needed(required_only, "gpu.limit_reliable_voltage");
            let need_lim_op = is_id_needed(required_only, "gpu.limit_operational_voltage");

            let power_viol = if fatal_error.is_none() && need_lim_power {
                read_violation_pct(nvml, device, NVML_PERF_POLICY_POWER, &mut fatal_error)
            } else {
                None
            };
            let thermal_viol = if fatal_error.is_none() && need_lim_thermal {
                read_violation_pct(nvml, device, NVML_PERF_POLICY_THERMAL, &mut fatal_error)
            } else {
                None
            };
            let rel_viol = if fatal_error.is_none() && (need_lim_rel || need_lim_voltage) {
                read_violation_pct(nvml, device, NVML_PERF_POLICY_RELIABILITY, &mut fatal_error)
            } else {
                None
            };
            let op_viol = if fatal_error.is_none() && (need_lim_op || need_lim_voltage) {
                read_violation_pct(nvml, device, NVML_PERF_POLICY_BOARD_LIMIT, &mut fatal_error)
            } else {
                None
            };

            let needs_limit_fallback = (need_lim_power && power_viol.is_none())
                || (need_lim_thermal && thermal_viol.is_none())
                || (need_lim_voltage && rel_viol.is_none() && op_viol.is_none());

            let nvapi_sup = if fatal_error.is_none() {
                query_nvapi_telemetry(&NvApiQueryRequest {
                    gpu_name_hint: gpu_name,
                    nvml_bus_id: pci_bus_id,
                    nvml_core_temp: core_temp,
                    want_hotspot: need_hotspot,
                    want_memory_temp: need_mem_temp && nvml_mem_temp.is_none(),
                    want_voltage: need_voltage,
                    want_perf_decrease: needs_limit_fallback,
                    ..Default::default()
                })
            } else {
                NvApiTelemetry::default()
            };

            if fatal_error.is_none() && need_mem_temp {
                let (mem_val, mem_src) = match nvml_mem_temp {
                    Some(t) => (Some(t), SOURCE),
                    None => (nvapi_sup.memory_temp, NVAPI_SOURCE),
                };
                if let Some(t) = mem_val {
                    out.push(make_reading(
                        "gpu.memory_temperature",
                        "GPU Memory Temperature",
                        SensorCategory::Gpu,
                        hardware_name,
                        "Temperature",
                        Some(t),
                        "degC",
                        vendor,
                        mem_src,
                    ));
                }
            }

            if fatal_error.is_none() && need_hotspot {
                if let Some(t) = nvapi_sup.hotspot_temp {
                    out.push(make_reading(
                        "gpu.hot_spot_temperature",
                        "GPU Hot Spot Temperature",
                        SensorCategory::Gpu,
                        hardware_name,
                        "Temperature",
                        Some(t),
                        "degC",
                        vendor,
                        NVAPI_SOURCE,
                    ));
                }
            }

            if fatal_error.is_none() && need_voltage {
                if let Some(v) = nvapi_sup.voltage_v {
                    out.push(make_reading(
                        "gpu.voltage",
                        "GPU Voltage",
                        SensorCategory::Gpu,
                        hardware_name,
                        "Voltage",
                        Some(v),
                        "V",
                        vendor,
                        NVAPI_SOURCE,
                    ));
                }
            }

            if fatal_error.is_none() {
                let fallback_reasons = if needs_limit_fallback {
                    nvml.device_get_reasons.and_then(|get_reasons| {
                        let mut reasons = 0u64;
                        // SAFETY: `device` is a valid NVML device handle.
                        record_nvml_status(
                            unsafe { get_reasons(device, &mut reasons) },
                            &mut fatal_error,
                        )
                        .then_some(reasons)
                    })
                } else {
                    None
                };
                let has_fallback =
                    fallback_reasons.is_some() || nvapi_sup.perf_decrease_flags.is_some();

                if fatal_error.is_none() {
                    if need_lim_power {
                        let val = power_viol.or_else(|| {
                            has_fallback.then(|| {
                                decode_limit_power(
                                    fallback_reasons.unwrap_or(0),
                                    nvapi_sup.perf_decrease_flags,
                                )
                            })
                        });
                        if let Some(pct) = val {
                            out.push(make_reading(
                                "gpu.limit_power",
                                "GPU Power Limit",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Load",
                                Some(pct),
                                "%",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                    if need_lim_thermal {
                        let val = thermal_viol.or_else(|| {
                            has_fallback.then(|| {
                                decode_limit_thermal(
                                    fallback_reasons.unwrap_or(0),
                                    nvapi_sup.perf_decrease_flags,
                                )
                            })
                        });
                        if let Some(pct) = val {
                            out.push(make_reading(
                                "gpu.limit_thermal",
                                "GPU Thermal Limit",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Load",
                                Some(pct),
                                "%",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                    if need_lim_rel {
                        if let Some(pct) = rel_viol {
                            out.push(make_reading(
                                "gpu.limit_reliable_voltage",
                                "GPU Limit Reliable Voltage",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Load",
                                Some(pct),
                                "%",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                    if need_lim_op {
                        if let Some(pct) = op_viol {
                            out.push(make_reading(
                                "gpu.limit_operational_voltage",
                                "GPU Limit Operational Voltage",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Load",
                                Some(pct),
                                "%",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                    if need_lim_voltage {
                        let val =
                            decode_limit_voltage_from_violations(rel_viol, op_viol).or_else(|| {
                                has_fallback.then(|| {
                                    decode_limit_voltage(
                                        fallback_reasons.unwrap_or(0),
                                        nvapi_sup.perf_decrease_flags,
                                    )
                                })
                            });
                        if let Some(pct) = val {
                            out.push(make_reading(
                                "gpu.limit_voltage",
                                "GPU Voltage Limit",
                                SensorCategory::Gpu,
                                hardware_name,
                                "Load",
                                Some(pct),
                                "%",
                                vendor,
                                SOURCE,
                            ));
                        }
                    }
                }
            }

            if fatal_error.is_none() && is_id_needed(required_only, "gpu.bus_interface_usage") {
                if let Some(bus_pct) = read_pcie_bus_usage(nvml, device, &mut fatal_error) {
                    out.push(make_reading(
                        "gpu.bus_interface_usage",
                        "GPU Bus Interface Usage",
                        SensorCategory::Gpu,
                        hardware_name,
                        "Load",
                        Some(bus_pct),
                        "%",
                        vendor,
                        SOURCE,
                    ));
                }
            }

            if let Some(code) = fatal_error {
                nvml.cached_device = None;
                clear_nvapi_cached_gpu();
                if requires_nvml_reinit(code) {
                    *reinit_needed = true;
                }
            }

            Some(out)
        })
        .unwrap_or_default()
    }

    /// Returns read-only GPU fan speed and core temperature readings from NVML.
    pub fn gpu_fan_readings() -> Vec<GpuFanReading> {
        with_nvml(|nvml, reinit_needed| {
            let mut count = 0u32;
            // SAFETY: Valid NVML device count call.
            let count_status = unsafe { (nvml.device_get_count)(&mut count) };
            if count_status != NVML_SUCCESS || count == 0 {
                if requires_nvml_reinit(count_status) {
                    nvml.cached_device = None;
                    clear_nvapi_cached_gpu();
                    *reinit_needed = true;
                }
                return None;
            }
            let mut out = Vec::new();
            let mut fatal_error: Option<i32> = None;
            for dev_idx in 0..count {
                let mut device = std::ptr::null_mut();
                // SAFETY: `dev_idx < count`.
                if unsafe { (nvml.device_get_handle_by_index)(dev_idx, &mut device) }
                    != NVML_SUCCESS
                    || device.is_null()
                {
                    continue;
                }
                let hardware_name =
                    device_name_string(nvml, device).unwrap_or_else(|| "NVIDIA GPU".to_string());

                for fan_idx in 0..4u32 {
                    let Some(speed) = read_fan_pct(nvml, device, fan_idx, &mut fatal_error) else {
                        break;
                    };
                    let sensor_name = if fan_idx == 0 {
                        "GPU Fan".to_string()
                    } else {
                        format!("GPU Fan {}", fan_idx + 1)
                    };
                    out.push(GpuFanReading {
                        hardware_name: hardware_name.clone(),
                        sensor_name,
                        sensor_type: "Control".to_string(),
                        id: format!("gpu.{dev_idx}.fan.{fan_idx}"),
                        value: (speed as f64).clamp(0.0, 100.0),
                        unit: "%".to_string(),
                    });
                }

                if fatal_error.is_none() {
                    if let Some(get_temp) = nvml.device_get_temperature {
                        let mut temp = 0u32;
                        // SAFETY: `device` is a valid NVML device handle.
                        if record_nvml_status(
                            unsafe { get_temp(device, NVML_TEMPERATURE_GPU, &mut temp) },
                            &mut fatal_error,
                        ) {
                            out.push(GpuFanReading {
                                hardware_name,
                                sensor_name: "GPU Core".to_string(),
                                sensor_type: "Temperature".to_string(),
                                id: format!("gpu.{dev_idx}.temperature"),
                                value: temp as f64,
                                unit: "degC".to_string(),
                            });
                        }
                    }
                }
            }
            if let Some(code) = fatal_error {
                nvml.cached_device = None;
                clear_nvapi_cached_gpu();
                if requires_nvml_reinit(code) {
                    *reinit_needed = true;
                }
            }
            Some(out)
        })
        .unwrap_or_default()
    }

    /// Reads NVAPI hotspot temperature, VRAM temperature, and insufficient-power flag.
    pub fn read_safety_telemetry(
        pci_bus_id: Option<u32>,
        core_temp_c: Option<f64>,
    ) -> SafetyTelemetry {
        let nvapi = query_nvapi_telemetry(&NvApiQueryRequest {
            gpu_name_hint: "",
            nvml_bus_id: pci_bus_id,
            nvml_core_temp: core_temp_c,
            want_hotspot: true,
            want_memory_temp: true,
            want_perf_decrease: true,
            ..Default::default()
        });
        SafetyTelemetry {
            hotspot_temp_c: nvapi.hotspot_temp,
            vram_temp_c: nvapi.memory_temp,
            insufficient_power: decode_insufficient_power_flag(nvapi.perf_decrease_flags),
        }
    }

    /// Releases cached NVAPI and NVML handles and unloads their DLLs when ref-counts hit zero.
    pub fn shutdown() {
        if let Some(lock) = NVAPI_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = NvApiCache::Uninitialized;
            }
        }
        if let Some(lock) = NVML_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = NvmlCache::Uninitialized;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn field_value_layout() -> (usize, usize) {
        (
            std::mem::size_of::<NvmlFieldValue>(),
            std::mem::offset_of!(NvmlFieldValue, value),
        )
    }

    #[cfg(test)]
    pub(crate) fn is_nvml_loaded() -> bool {
        NVML_STATE
            .get()
            .and_then(|lock| lock.lock().ok())
            .is_some_and(|guard| matches!(*guard, NvmlCache::Loaded(_)))
    }

    #[cfg(test)]
    pub(crate) fn is_nvapi_loaded() -> bool {
        NVAPI_STATE
            .get()
            .and_then(|lock| lock.lock().ok())
            .is_some_and(|guard| matches!(*guard, NvApiCache::Loaded(_)))
    }

    #[cfg(test)]
    pub(crate) fn is_nvml_dll_in_process() -> bool {
        use windows::Win32::System::LibraryLoader::GetModuleHandleW;
        let name: Vec<u16> = "nvml.dll"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: Query-only check for already loaded module.
        unsafe { GetModuleHandleW(PCWSTR(name.as_ptr())) }.is_ok()
    }

    #[cfg(test)]
    pub(crate) fn active_nvapi_mem_info_mode() -> &'static str {
        NVAPI_STATE
            .get()
            .and_then(|lock| lock.lock().ok())
            .and_then(|guard| match &*guard {
                NvApiCache::Loaded(nvapi) => {
                    nvapi.cached_gpu.as_ref().map(|c| match c.mem_info_mode {
                        NvApiMemInfoMode::Unprobed => "Unprobed",
                        NvApiMemInfoMode::ExV1 => "ExV1",
                        NvApiMemInfoMode::V3 => "V3",
                        NvApiMemInfoMode::V2 => "V2",
                        NvApiMemInfoMode::Unsupported => "Unsupported",
                    })
                }
                _ => None,
            })
            .unwrap_or("NotLoaded")
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub fn is_nvapi_available() -> bool {
        false
    }

    pub fn is_nvml_available() -> bool {
        false
    }

    pub fn collect(
        _gpu_name: &str,
        _gpu_vendor: &str,
        _required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        Vec::new()
    }

    pub fn gpu_fan_readings() -> Vec<GpuFanReading> {
        Vec::new()
    }

    pub fn read_safety_telemetry(
        _pci_bus_id: Option<u32>,
        _core_temp_c: Option<f64>,
    ) -> SafetyTelemetry {
        SafetyTelemetry::default()
    }

    pub fn shutdown() {}
}

pub use imp::{
    collect, gpu_fan_readings, is_nvapi_available, is_nvml_available, read_safety_telemetry,
    shutdown,
};
#[cfg(all(test, target_os = "windows"))]
pub(crate) use imp::{is_nvapi_loaded, is_nvml_loaded};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "win-hw-sensors-nvml-{}-{}-{}",
                label,
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn throttle_reason_decoding_matches_nvml_bits() {
        assert_eq!(decode_limit_power(0x01, None), 0.0);
        assert_eq!(decode_limit_thermal(0x01, None), 0.0);
        assert_eq!(decode_limit_voltage(0x01, None), 0.0);

        assert_eq!(decode_limit_power(0x04, None), 100.0);
        assert_eq!(decode_limit_power(0x80, None), 100.0);
        assert_eq!(decode_limit_thermal(0x04, None), 0.0);
        assert_eq!(decode_limit_voltage(0x04, None), 0.0);

        assert_eq!(decode_limit_thermal(0x20, None), 100.0);
        assert_eq!(decode_limit_thermal(0x40, None), 100.0);
        assert_eq!(decode_limit_power(0x20, None), 0.0);
        assert_eq!(decode_limit_voltage(0x40, None), 0.0);

        assert_eq!(decode_limit_voltage(0x02, None), 0.0);
        assert_eq!(decode_limit_voltage(0x08, None), 0.0);
        assert_eq!(decode_limit_voltage(0x10, None), 0.0);
        assert_eq!(decode_limit_voltage(0x0100, None), 0.0);

        assert_eq!(
            decode_limit_power(0x00, Some(NVAPI_PERF_DEC_POWER_CONTROL)),
            100.0
        );
        assert_eq!(
            decode_limit_thermal(0x00, Some(NVAPI_PERF_DEC_THERMAL_PROTECTION)),
            100.0
        );
    }

    #[test]
    fn nvapi_thermal_sensors_and_volt_rails_structs_and_decoders_are_exact() {
        assert_eq!(std::mem::size_of::<NvGpuThermalSensorsV2>(), 168);
        assert_eq!(NvGpuThermalSensorsV2::new(0xFF).version, (2u32 << 16) | 168);
        assert_eq!(std::mem::size_of::<NvGpuClientVoltRailsStatusV1>(), 76);
        assert_eq!(
            std::mem::offset_of!(NvGpuClientVoltRailsStatusV1, curr_voltage_uv),
            0x28
        );
        assert_eq!(
            NvGpuClientVoltRailsStatusV1::new().version,
            (1u32 << 16) | 76
        );

        assert_eq!(decode_q24_8_temp(0), None);
        assert_eq!(decode_q24_8_temp(-256), None);
        assert_eq!(decode_q24_8_temp(0x7F00), None);
        assert_eq!(decode_q24_8_temp(0xFF00), None);
        assert_eq!(decode_q24_8_temp(13_888), Some(54.25));
        assert_eq!(decode_q24_8_temp(12_288), Some(48.0));

        let mut ada_temps = [0i32; 32];
        ada_temps[0] = (45.0 * 256.0) as i32;
        ada_temps[1] = (54.25 * 256.0) as i32;
        ada_temps[7] = (48.0 * 256.0) as i32;
        assert_eq!(
            select_thermal_sensor_channels(0xFF, &ada_temps, Some(45.0)),
            (Some(54.25), Some(48.0))
        );

        let mut ampere_temps = ada_temps;
        ampere_temps[9] = (76.0 * 256.0) as i32;
        assert_eq!(
            select_thermal_sensor_channels(0x3FF, &ampere_temps, Some(45.0)),
            (Some(54.25), Some(76.0))
        );

        let mut blackwell_temps = ada_temps;
        blackwell_temps[1] = 0xFF00;
        assert_eq!(
            select_thermal_sensor_channels(0xFF, &blackwell_temps, Some(45.0)),
            (None, Some(48.0))
        );

        let mut bogus_hotspot = ada_temps;
        bogus_hotspot[1] = (30.0 * 256.0) as i32;
        assert_eq!(
            select_thermal_sensor_channels(0xFF, &bogus_hotspot, Some(50.0)),
            (None, Some(48.0))
        );

        assert_eq!(
            select_thermal_sensor_channels(0x03, &ada_temps, Some(45.0)),
            (Some(54.25), None)
        );

        assert_eq!(decode_nvapi_voltage_uv(880_000), Some(0.88));
        assert_eq!(decode_nvapi_voltage_uv(0), None);
        assert_eq!(decode_nvapi_voltage_uv(100_000), None);
        assert_eq!(decode_nvapi_voltage_uv(2_500_000), None);
    }

    #[test]
    fn nvml_violation_delta_math_and_voltage_limit_combination() {
        let prev = NvmlViolationTime {
            reference_time: 1_000_000,
            violation_time: 500_000_000,
        };
        let curr = NvmlViolationTime {
            reference_time: 2_000_000,
            violation_time: 750_000_000,
        };
        let pct = compute_violation_pct(prev, curr).expect("delta pct");
        assert!((pct - 25.0).abs() < 1e-6);

        assert_eq!(compute_violation_pct(prev, prev), None);
        assert_eq!(compute_violation_pct(curr, prev), None);

        let clamped = compute_violation_pct(
            prev,
            NvmlViolationTime {
                reference_time: 1_100_000,
                violation_time: 900_000_000,
            },
        )
        .unwrap();
        assert_eq!(clamped, 100.0);

        assert_eq!(
            decode_limit_voltage_from_violations(Some(12.5), Some(40.0)),
            Some(40.0)
        );
        assert_eq!(
            decode_limit_voltage_from_violations(Some(12.5), None),
            Some(12.5)
        );
        assert_eq!(decode_limit_voltage_from_violations(None, None), None);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn live_host_nvidia_reads_hotspot_memory_temp_voltage_and_limiters() {
        let _lock = crate::sensor_test_lock();
        let (gpu, vendor) = crate::d3dkmt::primary_gpu_hint().unwrap_or_default();
        if !is_nvidia_hint(&gpu, &vendor) || !is_nvml_available() {
            return;
        }
        let _ = collect(&gpu, &vendor, None);
        std::thread::sleep(std::time::Duration::from_millis(50));
        let readings = collect(&gpu, &vendor, None);
        let find = |id: &str| {
            readings
                .iter()
                .find(|r| r.id == id && r.available)
                .and_then(|r| r.value)
        };

        let core = find("gpu.temperature").expect("gpu.temperature");
        let hotspot = find("gpu.hot_spot_temperature").expect("gpu.hot_spot_temperature");
        let mem = find("gpu.memory_temperature").expect("gpu.memory_temperature");
        let voltage = find("gpu.voltage").expect("gpu.voltage");
        let lim_pwr = find("gpu.limit_power").expect("gpu.limit_power");
        let lim_th = find("gpu.limit_thermal").expect("gpu.limit_thermal");
        let lim_v = find("gpu.limit_voltage").expect("gpu.limit_voltage");
        let lim_rel = find("gpu.limit_reliable_voltage").expect("gpu.limit_reliable_voltage");
        let lim_op = find("gpu.limit_operational_voltage").expect("gpu.limit_operational_voltage");

        assert!((1.0..=130.0).contains(&hotspot) && hotspot >= core - 2.0);
        assert!((1.0..=130.0).contains(&mem));
        assert!((0.2..=2.0).contains(&voltage));
        assert!((0.0..=100.0).contains(&lim_pwr));
        assert!((0.0..=100.0).contains(&lim_th));
        assert!((0.0..=100.0).contains(&lim_v));
        assert!((0.0..=100.0).contains(&lim_rel));
        assert!((0.0..=100.0).contains(&lim_op));
    }

    #[test]
    fn approved_root_validation_rejects_relative_and_outside_paths() {
        let temp = TempDir::new("roots");
        let approved = temp.0.join("approved");
        let outside = temp.0.join("outside");
        fs::create_dir_all(&approved).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let outside_dll = outside.join(NVML_LIBRARY_NAME);
        fs::write(&outside_dll, b"MZ").unwrap();

        assert_eq!(
            resolve_from_candidates(
                &[PathBuf::from(NVML_LIBRARY_NAME)],
                std::slice::from_ref(&approved)
            ),
            Err(NvmlLoadError::NotFound)
        );
        assert_eq!(
            resolve_from_candidates(&[outside_dll], std::slice::from_ref(&approved)),
            Err(NvmlLoadError::UntrustedPath)
        );

        let valid_dll = approved.join(NVML_LIBRARY_NAME);
        fs::write(&valid_dll, b"MZ").unwrap();
        assert_eq!(
            resolve_from_candidates(std::slice::from_ref(&valid_dll), &[approved]),
            Ok(valid_dll)
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn nvml_field_value_c_abi_layout_is_exact() {
        assert_eq!(imp::field_value_layout(), (40, 32));
    }

    #[test]
    fn nvapi_pstates_clocks_memory_structs_and_lazy_nvml_gate_are_exact() {
        assert_eq!(std::mem::size_of::<NvGpuDynamicPstatesInfoExV1>(), 72);
        assert_eq!(
            NvGpuDynamicPstatesInfoExV1::new().version,
            (1u32 << 16) | 72
        );
        assert_eq!(std::mem::size_of::<NvGpuClockFrequenciesV2>(), 264);
        assert_eq!(
            NvGpuClockFrequenciesV2::new_current().version,
            (2u32 << 16) | 264
        );
        assert_eq!(std::mem::size_of::<NvDisplayDriverMemoryInfoV2>(), 24);
        assert_eq!(
            NvDisplayDriverMemoryInfoV2::new().version,
            (2u32 << 16) | 24
        );
        assert_eq!(std::mem::size_of::<NvDisplayDriverMemoryInfoV3>(), 32);
        assert_eq!(
            NvDisplayDriverMemoryInfoV3::new().version,
            (3u32 << 16) | 32
        );
        assert_eq!(std::mem::size_of::<NvGpuMemoryInfoExV1>(), 80);
        assert_eq!(NvGpuMemoryInfoExV1::new().version, (1u32 << 16) | 80);

        let mut pstates = NvGpuDynamicPstatesInfoExV1::new();
        pstates.utilization[NVAPI_GPU_UTIL_DOMAIN_GPU] = NvGpuDynamicPstateUtil {
            b_is_present: 1,
            percentage: 67,
        };
        pstates.utilization[NVAPI_GPU_UTIL_DOMAIN_FB] = NvGpuDynamicPstateUtil {
            b_is_present: 1,
            percentage: 42,
        };
        pstates.utilization[NVAPI_GPU_UTIL_DOMAIN_BUS] = NvGpuDynamicPstateUtil {
            b_is_present: 0,
            percentage: 99,
        };
        assert_eq!(
            decode_nvapi_pstate_util(&pstates, NVAPI_GPU_UTIL_DOMAIN_GPU),
            Some(67.0)
        );
        assert_eq!(
            decode_nvapi_pstate_util(&pstates, NVAPI_GPU_UTIL_DOMAIN_FB),
            Some(42.0)
        );
        assert_eq!(
            decode_nvapi_pstate_util(&pstates, NVAPI_GPU_UTIL_DOMAIN_BUS),
            None
        );

        let mut clocks = NvGpuClockFrequenciesV2::new_current();
        clocks.domain[NVAPI_GPU_PUBLIC_CLOCK_GRAPHICS] = NvGpuClockDomain {
            b_is_present: 1,
            frequency_khz: 2_610_000,
        };
        clocks.domain[NVAPI_GPU_PUBLIC_CLOCK_MEMORY] = NvGpuClockDomain {
            b_is_present: 1,
            frequency_khz: 10_501_000,
        };
        assert_eq!(
            decode_nvapi_clock_mhz(&clocks, NVAPI_GPU_PUBLIC_CLOCK_GRAPHICS),
            Some(2610.0)
        );
        assert_eq!(
            decode_nvapi_clock_mhz(&clocks, NVAPI_GPU_PUBLIC_CLOCK_MEMORY),
            Some(10501.0)
        );

        assert_eq!(decode_nvapi_vram_usage_pct(0, 0), None);
        assert!((decode_nvapi_vram_usage_pct(12_000, 9_000).unwrap() - 25.0).abs() < 1e-6);
        assert_eq!(decode_nvapi_vram_usage_pct(12_000, 15_000), Some(0.0));

        assert!(requires_nvml(None));
        let overlay: Vec<String> = [
            "gpu.usage",
            "gpu.temperature",
            "gpu.clock",
            "gpu.memory_clock",
            "gpu.vram_usage",
            "gpu.hot_spot_temperature",
            "gpu.memory_temperature",
            "gpu.voltage",
            "gpu.fb_usage",
            "gpu.bus_interface_usage",
            "gpu.limit_power",
            "gpu.limit_thermal",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(!requires_nvml(Some(&overlay)));

        for &nvml_only in NVML_ONLY_IDS {
            let filter = vec!["gpu.usage".to_string(), nvml_only.to_string()];
            assert!(requires_nvml(Some(&filter)));
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn live_host_nvidia_nvapi_first_skips_nvml_and_matches_nvml_clocks() {
        let _lock = crate::sensor_test_lock();
        let (gpu, vendor) = crate::d3dkmt::primary_gpu_hint().unwrap_or_default();
        if !is_nvidia_hint(&gpu, &vendor) {
            return;
        }

        shutdown();
        assert!(!imp::is_nvml_loaded());
        assert!(!imp::is_nvapi_loaded());
        let nvml_was_mapped = imp::is_nvml_dll_in_process();

        let overlay_6: Vec<String> = [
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

        let r6 = collect(&gpu, &vendor, Some(&overlay_6));
        assert!(imp::is_nvapi_loaded());
        assert!(!imp::is_nvml_loaded());
        if !nvml_was_mapped {
            assert!(!imp::is_nvml_dll_in_process());
        }
        let find_in = |rows: &[SensorReading], id: &str| {
            rows.iter()
                .find(|r| r.id == id && r.available)
                .and_then(|r| r.value)
        };
        for id in &overlay_6 {
            let reading = r6
                .iter()
                .find(|r| r.id == *id && r.available)
                .unwrap_or_else(|| panic!("missing overlay NVAPI reading for {id}"));
            assert_eq!(reading.source, "nvapi");
            assert!(reading.value.is_some_and(f64::is_finite));
        }

        let overlay_all: Vec<String> = [
            "gpu.usage",
            "gpu.fb_usage",
            "gpu.bus_interface_usage",
            "gpu.clock",
            "gpu.memory_clock",
            "gpu.vram_usage",
            "gpu.temperature",
            "gpu.hot_spot_temperature",
            "gpu.memory_temperature",
            "gpu.voltage",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let r_nvapi = collect(&gpu, &vendor, Some(&overlay_all));
        assert!(!imp::is_nvml_loaded());
        let _ = imp::active_nvapi_mem_info_mode();

        let nvapi_clk = find_in(&r_nvapi, "gpu.clock").expect("nvapi gpu.clock");
        let nvapi_mclk = find_in(&r_nvapi, "gpu.memory_clock").expect("nvapi gpu.memory_clock");
        let nvapi_vram = find_in(&r_nvapi, "gpu.vram_usage").expect("nvapi gpu.vram_usage");
        let nvapi_temp = find_in(&r_nvapi, "gpu.temperature").expect("nvapi gpu.temperature");
        let _ = find_in(&r_nvapi, "gpu.usage").expect("nvapi gpu.usage");
        let _ = find_in(&r_nvapi, "gpu.fb_usage").expect("nvapi gpu.fb_usage");
        let _ =
            find_in(&r_nvapi, "gpu.bus_interface_usage").expect("nvapi gpu.bus_interface_usage");
        let _ = find_in(&r_nvapi, "gpu.hot_spot_temperature").expect("nvapi hotspot");
        let _ = find_in(&r_nvapi, "gpu.memory_temperature").expect("nvapi mem_temp");
        let _ = find_in(&r_nvapi, "gpu.voltage").expect("nvapi voltage");

        let r_nvml = collect(&gpu, &vendor, None);
        assert!(imp::is_nvml_loaded());

        let nvml_clk = find_in(&r_nvml, "gpu.clock").expect("nvml gpu.clock");
        let nvml_mclk = find_in(&r_nvml, "gpu.memory_clock").expect("nvml gpu.memory_clock");
        let nvml_vram = find_in(&r_nvml, "gpu.vram_usage").expect("nvml gpu.vram_usage");
        let nvml_temp = find_in(&r_nvml, "gpu.temperature").expect("nvml gpu.temperature");
        let _ = find_in(&r_nvml, "gpu.power").expect("nvml gpu.power");
        let _ = find_in(&r_nvml, "gpu.fan_speed").expect("nvml gpu.fan_speed");

        assert!((nvapi_temp - nvml_temp).abs() <= 5.0);
        assert!((nvapi_vram - nvml_vram).abs() <= 15.0);
        assert!((100.0..=5_000.0).contains(&nvapi_clk) && (100.0..=5_000.0).contains(&nvml_clk));
        assert!(
            (100.0..=20_000.0).contains(&nvapi_mclk) && (100.0..=20_000.0).contains(&nvml_mclk)
        );
        let mclk_ratio = nvapi_mclk / nvml_mclk;
        if !(0.85..=1.15).contains(&mclk_ratio) {
            let r_nvapi_2 = collect(&gpu, &vendor, Some(&overlay_all));
            let r_nvml_2 = collect(&gpu, &vendor, None);
            let a2 = find_in(&r_nvapi_2, "gpu.memory_clock").expect("nvapi mclk retry");
            let m2 = find_in(&r_nvml_2, "gpu.memory_clock").expect("nvml mclk retry");
            assert!((0.85..=1.15).contains(&(a2 / m2)));
        }

        shutdown();
        assert!(!imp::is_nvml_loaded());
        assert!(!imp::is_nvapi_loaded());
        let r_reinit = collect(&gpu, &vendor, Some(&overlay_6));
        assert_eq!(r_reinit.len(), 6);
        assert!(imp::is_nvapi_loaded());
        assert!(!imp::is_nvml_loaded());
    }
}
