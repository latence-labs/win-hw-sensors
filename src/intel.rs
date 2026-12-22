//! Pure-Rust read-only Intel GPU telemetry via Intel Graphics Control Library (`ControlLib.dll`).

use std::cmp::Reverse;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

use crate::{is_id_needed, is_needed, make_reading, DllLoadError, SensorCategory, SensorReading};

#[cfg(target_os = "windows")]
const REPARSE_POINT_ATTRIBUTE: u32 = 0x0000_0400;
#[cfg(any(target_os = "windows", test))]
const IGCL_LIBRARY_NAME: &str = "ControlLib.dll";

pub const IGCL_SOURCE: &str = "igcl";
pub const IGCL_VENDOR: &str = "Intel";

// igcl_api.h constants
pub const CTL_RESULT_SUCCESS: u32 = 0x0000_0000;
#[allow(dead_code)]
const CTL_RESULT_ERROR_NOT_INITIALIZED: u32 = 0x4000_0001;
#[allow(dead_code)]
const CTL_RESULT_ERROR_DEVICE_LOST: u32 = 0x4000_0003;
#[allow(dead_code)]
const CTL_RESULT_ERROR_UNINITIALIZED: u32 = 0x4000_0008;
#[allow(dead_code)]
const CTL_RESULT_ERROR_INVALID_API_HANDLE: u32 = 0x4000_000C;

#[allow(dead_code)]
const CTL_INIT_FLAG_USE_LEVEL_ZERO: u32 = 1 << 0;
#[allow(dead_code)]
const CTL_DEVICE_TYPE_GRAPHICS: u32 = 1;
pub const CTL_ADAPTER_PROPERTIES_FLAG_INTEGRATED: u32 = 1 << 0;
#[allow(dead_code)]
const INTEL_PCI_VENDOR_ID: u32 = 0x8086;

pub const CTL_TEMP_SENSORS_GLOBAL: u32 = 0;
pub const CTL_TEMP_SENSORS_GPU: u32 = 1;
pub const CTL_TEMP_SENSORS_MEMORY: u32 = 2;

pub const CTL_FREQ_DOMAIN_GPU: u32 = 0;
pub const CTL_FREQ_DOMAIN_MEMORY: u32 = 1;

pub const CTL_FREQ_THROTTLE_REASON_FLAG_AVE_PWR_CAP: u32 = 1 << 0;
pub const CTL_FREQ_THROTTLE_REASON_FLAG_BURST_PWR_CAP: u32 = 1 << 1;
pub const CTL_FREQ_THROTTLE_REASON_FLAG_CURRENT_LIMIT: u32 = 1 << 2;
pub const CTL_FREQ_THROTTLE_REASON_FLAG_THERMAL_LIMIT: u32 = 1 << 3;
pub const CTL_FREQ_THROTTLE_REASON_FLAG_PSU_ALERT: u32 = 1 << 4;
pub const CTL_FREQ_THROTTLE_REASON_FLAG_SW_RANGE: u32 = 1 << 5;
pub const CTL_FREQ_THROTTLE_REASON_FLAG_HW_RANGE: u32 = 1 << 6;

pub const CTL_FAN_SPEED_UNITS_RPM: u32 = 0;
pub const CTL_FAN_SPEED_UNITS_PERCENT: u32 = 1;

const CTL_MAX_DEVICE_NAME_LEN: usize = 100;
const CTL_MAX_RESERVED_SIZE: usize = 108;

/// Minimum energy counter sampling interval (`0.05 s` in microseconds).
pub const MIN_ENERGY_DELTA_US: u64 = 50_000;
/// Maximum energy counter sampling interval (`30.0 s` in microseconds).
pub const MAX_ENERGY_DELTA_US: u64 = 30_000_000;
/// Upper sanity bound for GPU power in Watts.
pub const MAX_GPU_POWER_WATTS: f64 = 800.0;

/// Sensor IDs emitted by [`collect`].
pub const INTEL_SENSOR_IDS: &[&str] = &[
    "gpu.temperature",
    "gpu.memory_temperature",
    "gpu.clock",
    "gpu.memory_clock",
    "gpu.voltage",
    "gpu.power",
    "gpu.fan_speed",
    "gpu.limit_power",
    "gpu.limit_thermal",
    "gpu.limit_voltage",
];

/// Alias for IGCL DLL load errors.
pub type IgclLoadError = DllLoadError;

/// Returns `true` when `required_only` is `None` or requests at least one IGCL sensor.
pub fn needs_any_intel_metric(required_only: Option<&[String]>) -> bool {
    is_needed(required_only, INTEL_SENSOR_IDS)
}

/// Heuristic match for discrete Intel Arc and integrated Iris Xe / UHD / HD Graphics GPUs.
pub fn is_intel_hint(gpu_name: &str, gpu_vendor: &str) -> bool {
    let v = gpu_vendor.to_ascii_lowercase();
    let n = gpu_name.to_ascii_lowercase();
    v.contains("intel")
        || n.contains("intel")
        || n.contains("arc ")
        || n.contains("arc(")
        || n.contains("iris")
        || n.contains("uhd")
        || n.contains("hd graphics")
}

fn lowercased(path: &Path) -> String {
    path.to_string_lossy().to_ascii_lowercase()
}

/// Resolves an IGCL DLL candidate inside canonical approved roots, rejecting symlinks and reparse points.
pub fn resolve_from_candidates(
    candidates: &[PathBuf],
    approved_roots: &[PathBuf],
) -> Result<PathBuf, IgclLoadError> {
    for candidate in candidates {
        if !candidate.is_absolute() {
            continue;
        }
        let Ok(metadata) = std::fs::symlink_metadata(candidate) else {
            continue;
        };
        if metadata.file_type().is_symlink() {
            return Err(IgclLoadError::UntrustedPath);
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::fs::MetadataExt;
            if metadata.file_attributes() & REPARSE_POINT_ATTRIBUTE != 0 {
                return Err(IgclLoadError::UntrustedPath);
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
            return Err(IgclLoadError::UntrustedPath);
        }
        return Ok(candidate.clone());
    }
    Err(IgclLoadError::NotFound)
}

// igcl_api.h C ABI structs

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlApplicationId {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlInitArgs {
    pub size: u32,
    pub version: u8,
    pub app_version: u32,
    pub flags: u32,
    pub supported_version: u32,
    pub application_uid: CtlApplicationId,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlFirmwareVersion {
    pub major_version: u64,
    pub minor_version: u64,
    pub build_number: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlAdapterBdf {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CtlDeviceAdapterProperties {
    pub size: u32,
    pub version: u8,
    pub p_device_id: *mut c_void,
    pub device_id_size: u32,
    pub device_type: u32,
    pub supported_subfunction_flags: u32,
    pub driver_version: u64,
    pub firmware_version: CtlFirmwareVersion,
    pub pci_vendor_id: u32,
    pub pci_device_id: u32,
    pub rev_id: u32,
    pub num_eus_per_sub_slice: u32,
    pub num_sub_slices_per_slice: u32,
    pub num_slices: u32,
    pub name: [u8; CTL_MAX_DEVICE_NAME_LEN],
    pub graphics_adapter_properties: u32,
    pub frequency: u32,
    pub pci_subsys_id: u16,
    pub pci_subsys_vendor_id: u16,
    pub adapter_bdf: CtlAdapterBdf,
    pub num_xe_cores: u32,
    pub reserved: [u8; CTL_MAX_RESERVED_SIZE],
}

impl Default for CtlDeviceAdapterProperties {
    fn default() -> Self {
        // SAFETY: All-zero representation is valid for this C ABI struct.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlTempProperties {
    pub size: u32,
    pub version: u8,
    pub sensor_type: u32,
    pub max_temperature: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlFreqProperties {
    pub size: u32,
    pub version: u8,
    pub kind: u32,
    pub can_control: u8,
    pub min: f64,
    pub max: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlFreqState {
    pub size: u32,
    pub version: u8,
    pub current_voltage: f64,
    pub request: f64,
    pub tdp: f64,
    pub efficient: f64,
    pub actual: f64,
    pub throttle_reasons: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlPowerProperties {
    pub size: u32,
    pub version: u8,
    pub can_control: u8,
    pub default_limit: i32,
    pub min_limit: i32,
    pub max_limit: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlPowerEnergyCounter {
    pub size: u32,
    pub version: u8,
    pub energy: u64,
    pub timestamp: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CtlFanProperties {
    pub size: u32,
    pub version: u8,
    pub can_control: u8,
    pub supported_modes: u32,
    pub supported_units: u32,
    pub max_rpm: i32,
    pub max_points: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct RawLuid {
    pub low_part: u32,
    pub high_part: i32,
}

const _: () = assert!(std::mem::size_of::<CtlApplicationId>() == 16);
const _: () = assert!(std::mem::size_of::<CtlInitArgs>() == 36);
const _: () = assert!(std::mem::size_of::<CtlTempProperties>() == 24);
const _: () = assert!(std::mem::size_of::<CtlFreqProperties>() == 32);
const _: () = assert!(std::mem::size_of::<CtlFreqState>() == 56);
const _: () = assert!(std::mem::size_of::<CtlPowerProperties>() == 20);
const _: () = assert!(std::mem::size_of::<CtlPowerEnergyCounter>() == 24);
const _: () = assert!(std::mem::size_of::<CtlFanProperties>() == 24);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<CtlDeviceAdapterProperties>() == 320);

/// Adapter descriptor used by [`select_primary_intel_adapter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelAdapterCandidate {
    pub name: String,
    pub is_integrated: bool,
}

/// Selects the primary Intel graphics adapter, preferring hint matches then discrete GPUs.
pub fn select_primary_intel_adapter(
    candidates: &[IntelAdapterCandidate],
    gpu_name_hint: &str,
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }
    let hint = gpu_name_hint.trim().to_ascii_lowercase();
    candidates
        .iter()
        .enumerate()
        .max_by_key(|(idx, cand)| {
            let name_lower = cand.name.trim().to_ascii_lowercase();
            let name_match = !hint.is_empty()
                && !name_lower.is_empty()
                && (name_lower.contains(&hint) || hint.contains(&name_lower));
            let is_discrete = !cand.is_integrated;
            (name_match, is_discrete, Reverse(*idx))
        })
        .map(|(idx, _)| idx)
}

/// Validates a temperature reading in degrees Celsius within `[0.0, 130.0]`.
pub fn decode_temperature_c(raw_c: f64) -> Option<f64> {
    (raw_c.is_finite() && (0.0..=130.0).contains(&raw_c)).then_some(raw_c)
}

/// Extracts a valid MHz clock from `ctl_freq_state_t` (`actual` preferred, fallback `request`).
pub fn decode_freq_mhz(actual: f64, request: f64) -> Option<f64> {
    if actual.is_finite() && actual > 0.0 && actual <= 50_000.0 {
        Some(actual)
    } else if request.is_finite() && request > 0.0 && request <= 50_000.0 {
        Some(request)
    } else {
        None
    }
}

/// Validates `ctl_freq_state_t.currentVoltage` within `[0.2, 2.0] V`.
pub fn decode_voltage_volts(raw_volts: f64) -> Option<f64> {
    (raw_volts.is_finite() && (0.2..=2.0).contains(&raw_volts)).then_some(raw_volts)
}

/// Decoded IGCL throttle limit flags (`0.0` or `100.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrottleLimits {
    pub power: f64,
    pub thermal: f64,
    pub voltage: f64,
}

/// Decodes IGCL `ctl_freq_throttle_reason_flags_t` into power, thermal, and voltage limits.
pub fn decode_throttle_limits(throttle_reasons: u32) -> ThrottleLimits {
    let power_mask = CTL_FREQ_THROTTLE_REASON_FLAG_AVE_PWR_CAP
        | CTL_FREQ_THROTTLE_REASON_FLAG_BURST_PWR_CAP
        | CTL_FREQ_THROTTLE_REASON_FLAG_PSU_ALERT;
    let power = if (throttle_reasons & power_mask) != 0 {
        100.0
    } else {
        0.0
    };
    let thermal = if (throttle_reasons & CTL_FREQ_THROTTLE_REASON_FLAG_THERMAL_LIMIT) != 0 {
        100.0
    } else {
        0.0
    };
    let voltage = if (throttle_reasons & CTL_FREQ_THROTTLE_REASON_FLAG_CURRENT_LIMIT) != 0 {
        100.0
    } else {
        0.0
    };
    ThrottleLimits {
        power,
        thermal,
        voltage,
    }
}

/// Monotonic energy counter snapshot from `ctlPowerGetEnergyCounter` (µJ, µs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnergySample {
    pub energy_uj: u64,
    pub timestamp_us: u64,
}

/// Computes average GPU power in Watts from two IGCL energy counter snapshots.
pub fn compute_power_watts(prev: EnergySample, curr: EnergySample) -> Option<f64> {
    let dt_us = curr.timestamp_us.checked_sub(prev.timestamp_us)?;
    if !(MIN_ENERGY_DELTA_US..=MAX_ENERGY_DELTA_US).contains(&dt_us) {
        return None;
    }
    let de_uj = curr.energy_uj.checked_sub(prev.energy_uj)?;
    let watts = de_uj as f64 / dt_us as f64;
    if !watts.is_finite() || !(0.0..=MAX_GPU_POWER_WATTS).contains(&watts) {
        return None;
    }
    Some(watts)
}

/// Validates a fan speed percentage `[0.0, 100.0]`, preferring native percent over RPM/maxRPM.
pub fn decode_fan_speed_percent(
    percent_raw: Option<i32>,
    rpm_raw: Option<i32>,
    max_rpm: Option<i32>,
) -> Option<f64> {
    if let Some(pct) = percent_raw {
        if (0..=100).contains(&pct) {
            return Some(f64::from(pct));
        }
    }
    if let (Some(rpm), Some(max)) = (rpm_raw, max_rpm) {
        if rpm >= 0 && max >= 500 && rpm <= max.saturating_mul(2) {
            let pct = (f64::from(rpm) / f64::from(max) * 100.0).clamp(0.0, 100.0);
            if pct.is_finite() {
                return Some(pct);
            }
        }
    }
    None
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };
    use windows::Win32::System::SystemInformation::GetSystemDirectoryW;

    const UNAVAILABLE_COOLDOWN: Duration = Duration::from_secs(60);

    // Read-only IGCL symbols (igcl_api.h)
    type FnInit = unsafe extern "C" fn(*mut CtlInitArgs, *mut *mut c_void) -> u32;
    type FnClose = unsafe extern "C" fn(*mut c_void) -> u32;
    type FnEnumHandles = unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> u32;
    type FnGetDeviceProperties =
        unsafe extern "C" fn(*mut c_void, *mut CtlDeviceAdapterProperties) -> u32;
    type FnTempGetProperties = unsafe extern "C" fn(*mut c_void, *mut CtlTempProperties) -> u32;
    type FnTempGetState = unsafe extern "C" fn(*mut c_void, *mut f64) -> u32;
    type FnFreqGetProperties = unsafe extern "C" fn(*mut c_void, *mut CtlFreqProperties) -> u32;
    type FnFreqGetState = unsafe extern "C" fn(*mut c_void, *mut CtlFreqState) -> u32;
    type FnPowerGetProperties = unsafe extern "C" fn(*mut c_void, *mut CtlPowerProperties) -> u32;
    type FnPowerGetEnergy = unsafe extern "C" fn(*mut c_void, *mut CtlPowerEnergyCounter) -> u32;
    type FnFanGetProperties = unsafe extern "C" fn(*mut c_void, *mut CtlFanProperties) -> u32;
    type FnFanGetState = unsafe extern "C" fn(*mut c_void, u32, *mut i32) -> u32;

    fn is_fatal_igcl_error(code: u32) -> bool {
        matches!(
            code,
            CTL_RESULT_ERROR_NOT_INITIALIZED
                | CTL_RESULT_ERROR_DEVICE_LOST
                | CTL_RESULT_ERROR_UNINITIALIZED
                | CTL_RESULT_ERROR_INVALID_API_HANDLE
        )
    }

    fn record_igcl_status(code: u32, fatal_error: &mut Option<u32>) -> bool {
        if code == CTL_RESULT_SUCCESS {
            return true;
        }
        if fatal_error.is_none() && is_fatal_igcl_error(code) {
            *fatal_error = Some(code);
        }
        false
    }

    struct IgclApi {
        module: HMODULE,
        api_handle: *mut c_void,
        close: FnClose,
        enum_devices: FnEnumHandles,
        get_device_props: FnGetDeviceProperties,
        enum_temps: Option<FnEnumHandles>,
        temp_get_props: Option<FnTempGetProperties>,
        temp_get_state: Option<FnTempGetState>,
        enum_freqs: Option<FnEnumHandles>,
        freq_get_props: Option<FnFreqGetProperties>,
        freq_get_state: Option<FnFreqGetState>,
        enum_power: Option<FnEnumHandles>,
        power_get_props: Option<FnPowerGetProperties>,
        power_get_energy: Option<FnPowerGetEnergy>,
        enum_fans: Option<FnEnumHandles>,
        fan_get_props: Option<FnFanGetProperties>,
        fan_get_state: Option<FnFanGetState>,
    }

    // SAFETY: All IGCL calls are serialized behind IGCL_STATE; function pointers are immutable.
    unsafe impl Send for IgclApi {}

    impl Drop for IgclApi {
        fn drop(&mut self) {
            if !self.api_handle.is_null() {
                // SAFETY: `api_handle` was initialized by `ctlInit` and is closed once.
                unsafe {
                    let _ = (self.close)(self.api_handle);
                }
                self.api_handle = std::ptr::null_mut();
            }
            if !self.module.is_invalid() {
                // SAFETY: `module` is owned by this struct and freed once.
                unsafe {
                    let _ = FreeLibrary(self.module);
                }
            }
        }
    }

    struct CachedFan {
        handle: *mut c_void,
        supports_percent: bool,
        supports_rpm: bool,
        max_rpm: Option<i32>,
    }

    struct CachedIntelAdapter {
        display_name: String,
        hint_key: String,
        gpu_temp_handles: Vec<*mut c_void>,
        global_temp_handles: Vec<*mut c_void>,
        fallback_temp_handles: Vec<*mut c_void>,
        mem_temp_handles: Vec<*mut c_void>,
        gpu_freq_handles: Vec<*mut c_void>,
        mem_freq_handles: Vec<*mut c_void>,
        power_handle: Option<*mut c_void>,
        last_energy: Option<EnergySample>,
        last_power_watts: Option<f64>,
        fans: Vec<CachedFan>,
    }

    // SAFETY: Handles belong to IgclApi and are only accessed while holding IGCL_STATE.
    unsafe impl Send for CachedIntelAdapter {}

    struct IgclSession {
        api: IgclApi,
        adapter: CachedIntelAdapter,
    }

    enum IgclCache {
        Uninitialized,
        Unavailable(Instant),
        Loaded(Box<IgclSession>),
    }

    static IGCL_STATE: OnceLock<Mutex<IgclCache>> = OnceLock::new();

    fn system_directory() -> Option<PathBuf> {
        let mut buf = vec![0u16; 32_768];
        // SAFETY: `buf` is writable for `buf.len()` UTF-16 code units.
        let len = unsafe { GetSystemDirectoryW(Some(&mut buf)) } as usize;
        if len == 0 || len >= buf.len() {
            return None;
        }
        Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
    }

    unsafe fn required_proc<T: Copy>(
        module: HMODULE,
        name: &'static str,
    ) -> Result<T, IgclLoadError> {
        let cname = CString::new(name).map_err(|_| IgclLoadError::SymbolMissing(name))?;
        let proc = GetProcAddress(module, PCSTR::from_raw(cname.as_ptr().cast()))
            .ok_or(IgclLoadError::SymbolMissing(name))?;
        Ok(std::mem::transmute_copy(&proc))
    }

    unsafe fn optional_proc<T: Copy>(module: HMODULE, name: &'static str) -> Option<T> {
        required_proc(module, name).ok()
    }

    fn load_approved_dll(path: &Path) -> Result<HMODULE, IgclLoadError> {
        let wide: Vec<u16> = path
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `path` passed `resolve_from_candidates`; search restricted to System32.
        unsafe { LoadLibraryExW(PCWSTR(wide.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .map_err(|_| IgclLoadError::LoadFailed)
    }

    fn load_igcl_api() -> Result<IgclApi, IgclLoadError> {
        let sys32 = system_directory().ok_or(IgclLoadError::NotFound)?;
        let path = resolve_from_candidates(&[sys32.join(IGCL_LIBRARY_NAME)], &[sys32])?;
        let module = load_approved_dll(&path)?;

        macro_rules! req {
            ($sym:literal) => {
                match unsafe { required_proc(module, $sym) } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe {
                            let _ = FreeLibrary(module);
                        }
                        return Err(e);
                    }
                }
            };
        }

        let init: FnInit = req!("ctlInit");
        let close: FnClose = req!("ctlClose");
        let enum_devices: FnEnumHandles = req!("ctlEnumerateDevices");
        let get_device_props: FnGetDeviceProperties = req!("ctlGetDeviceProperties");

        let mut api_handle: *mut c_void = std::ptr::null_mut();
        let mut init_ok = false;
        for (ver, flags) in [
            (1u8, CTL_INIT_FLAG_USE_LEVEL_ZERO),
            (0u8, CTL_INIT_FLAG_USE_LEVEL_ZERO),
            (1u8, 0u32),
            (0u8, 0u32),
        ] {
            let mut args = CtlInitArgs {
                size: std::mem::size_of::<CtlInitArgs>() as u32,
                version: ver,
                app_version: (1u32 << 16) | 1,
                flags,
                supported_version: 0,
                application_uid: CtlApplicationId::default(),
            };
            // SAFETY: `args` and `api_handle` are valid stack locals.
            if unsafe { init(&mut args, &mut api_handle) } == CTL_RESULT_SUCCESS
                && !api_handle.is_null()
            {
                init_ok = true;
                break;
            }
        }
        if !init_ok {
            // SAFETY: `module` is owned locally and released on failure.
            unsafe {
                let _ = FreeLibrary(module);
            }
            return Err(IgclLoadError::InitializationFailed);
        }

        // SAFETY: Read-only IGCL symbol lookups matching `igcl_api.h`.
        Ok(IgclApi {
            module,
            api_handle,
            close,
            enum_devices,
            get_device_props,
            enum_temps: unsafe { optional_proc(module, "ctlEnumTemperatureSensors") },
            temp_get_props: unsafe { optional_proc(module, "ctlTemperatureGetProperties") },
            temp_get_state: unsafe { optional_proc(module, "ctlTemperatureGetState") },
            enum_freqs: unsafe { optional_proc(module, "ctlEnumFrequencyDomains") },
            freq_get_props: unsafe { optional_proc(module, "ctlFrequencyGetProperties") },
            freq_get_state: unsafe { optional_proc(module, "ctlFrequencyGetState") },
            enum_power: unsafe { optional_proc(module, "ctlEnumPowerDomains") },
            power_get_props: unsafe { optional_proc(module, "ctlPowerGetProperties") },
            power_get_energy: unsafe { optional_proc(module, "ctlPowerGetEnergyCounter") },
            enum_fans: unsafe { optional_proc(module, "ctlEnumFans") },
            fan_get_props: unsafe { optional_proc(module, "ctlFanGetProperties") },
            fan_get_state: unsafe { optional_proc(module, "ctlFanGetState") },
        })
    }

    fn enum_sub_handles(enum_fn: FnEnumHandles, parent: *mut c_void) -> Vec<*mut c_void> {
        let mut count = 0u32;
        // SAFETY: Two-step IGCL enumeration pattern.
        if unsafe { enum_fn(parent, &mut count, std::ptr::null_mut()) } != CTL_RESULT_SUCCESS
            || count == 0
        {
            return Vec::new();
        }
        let mut handles = vec![std::ptr::null_mut(); count as usize];
        // SAFETY: `handles` has capacity for `count` pointers.
        if unsafe { enum_fn(parent, &mut count, handles.as_mut_ptr()) } != CTL_RESULT_SUCCESS {
            return Vec::new();
        }
        handles.truncate(count as usize);
        handles.retain(|h| !h.is_null());
        handles
    }

    fn read_device_properties(
        api: &IgclApi,
        handle: *mut c_void,
    ) -> Option<CtlDeviceAdapterProperties> {
        let mut luid = RawLuid::default();
        for version in [2u8, 1u8, 0u8] {
            let mut props = CtlDeviceAdapterProperties {
                size: std::mem::size_of::<CtlDeviceAdapterProperties>() as u32,
                version,
                p_device_id: (&mut luid as *mut RawLuid).cast(),
                device_id_size: std::mem::size_of::<RawLuid>() as u32,
                ..Default::default()
            };
            // SAFETY: `props` and `luid` remain valid for the duration of the call.
            if unsafe { (api.get_device_props)(handle, &mut props) } == CTL_RESULT_SUCCESS {
                return Some(props);
            }
        }
        None
    }

    fn discover_primary_adapter(api: &IgclApi, gpu_name_hint: &str) -> Option<CachedIntelAdapter> {
        let handles = enum_sub_handles(api.enum_devices, api.api_handle);
        if handles.is_empty() {
            return None;
        }

        let mut discovered: Vec<(*mut c_void, IntelAdapterCandidate)> = Vec::new();
        for handle in handles {
            let Some(props) = read_device_properties(api, handle) else {
                continue;
            };
            if props.device_type != CTL_DEVICE_TYPE_GRAPHICS
                || props.pci_vendor_id != INTEL_PCI_VENDOR_ID
            {
                continue;
            }
            let is_integrated =
                (props.graphics_adapter_properties & CTL_ADAPTER_PROPERTIES_FLAG_INTEGRATED) != 0;
            let name = CStr::from_bytes_until_nul(&props.name)
                .ok()
                .and_then(|s| s.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(if is_integrated {
                    "Intel Graphics"
                } else {
                    "Intel Arc GPU"
                })
                .to_string();
            discovered.push((
                handle,
                IntelAdapterCandidate {
                    name,
                    is_integrated,
                },
            ));
        }

        let candidates: Vec<IntelAdapterCandidate> =
            discovered.iter().map(|(_, c)| c.clone()).collect();
        let chosen_idx = select_primary_intel_adapter(&candidates, gpu_name_hint)?;
        let (adapter_handle, chosen) = &discovered[chosen_idx];
        let adapter_handle = *adapter_handle;

        let mut gpu_temp_handles = Vec::new();
        let mut global_temp_handles = Vec::new();
        let mut fallback_temp_handles = Vec::new();
        let mut mem_temp_handles = Vec::new();
        if let Some(enum_t) = api.enum_temps {
            for th in enum_sub_handles(enum_t, adapter_handle) {
                if let Some(get_props) = api.temp_get_props {
                    let mut p = CtlTempProperties {
                        size: std::mem::size_of::<CtlTempProperties>() as u32,
                        version: 0,
                        ..Default::default()
                    };
                    // SAFETY: `th` is a valid temperature sensor handle.
                    if unsafe { get_props(th, &mut p) } == CTL_RESULT_SUCCESS {
                        match p.sensor_type {
                            CTL_TEMP_SENSORS_GPU => gpu_temp_handles.push(th),
                            CTL_TEMP_SENSORS_GLOBAL => global_temp_handles.push(th),
                            CTL_TEMP_SENSORS_MEMORY => mem_temp_handles.push(th),
                            _ => {}
                        }
                        continue;
                    }
                }
                fallback_temp_handles.push(th);
            }
        }

        let mut gpu_freq_handles = Vec::new();
        let mut mem_freq_handles = Vec::new();
        if let (Some(enum_f), Some(get_props)) = (api.enum_freqs, api.freq_get_props) {
            for fh in enum_sub_handles(enum_f, adapter_handle) {
                let mut p = CtlFreqProperties {
                    size: std::mem::size_of::<CtlFreqProperties>() as u32,
                    version: 0,
                    ..Default::default()
                };
                // SAFETY: `fh` is a valid frequency domain handle.
                if unsafe { get_props(fh, &mut p) } == CTL_RESULT_SUCCESS {
                    match p.kind {
                        CTL_FREQ_DOMAIN_GPU => gpu_freq_handles.push(fh),
                        CTL_FREQ_DOMAIN_MEMORY => mem_freq_handles.push(fh),
                        _ => {}
                    }
                }
            }
        }

        let mut power_handle: Option<*mut c_void> = None;
        let mut best_tdp: i32 = -1;
        if let Some(enum_p) = api.enum_power {
            for ph in enum_sub_handles(enum_p, adapter_handle) {
                let tdp = api
                    .power_get_props
                    .and_then(|get_props| {
                        let mut p = CtlPowerProperties {
                            size: std::mem::size_of::<CtlPowerProperties>() as u32,
                            version: 0,
                            ..Default::default()
                        };
                        // SAFETY: `ph` is a valid power domain handle.
                        (unsafe { get_props(ph, &mut p) } == CTL_RESULT_SUCCESS)
                            .then_some(p.default_limit)
                    })
                    .unwrap_or(-1);
                if power_handle.is_none() || (tdp > 0 && tdp > best_tdp) {
                    power_handle = Some(ph);
                    best_tdp = tdp;
                }
            }
        }
        let last_energy = power_handle.and_then(|ph| {
            let get_e = api.power_get_energy?;
            let mut counter = CtlPowerEnergyCounter {
                size: std::mem::size_of::<CtlPowerEnergyCounter>() as u32,
                version: 0,
                energy: 0,
                timestamp: 0,
            };
            // SAFETY: `ph` is a valid power domain handle.
            (unsafe { get_e(ph, &mut counter) } == CTL_RESULT_SUCCESS && counter.timestamp > 0)
                .then_some(EnergySample {
                    energy_uj: counter.energy,
                    timestamp_us: counter.timestamp,
                })
        });

        let mut fans = Vec::new();
        if let Some(enum_fans) = api.enum_fans {
            for fh in enum_sub_handles(enum_fans, adapter_handle) {
                let (supports_percent, supports_rpm, max_rpm) = api
                    .fan_get_props
                    .and_then(|get_props| {
                        let mut p = CtlFanProperties {
                            size: std::mem::size_of::<CtlFanProperties>() as u32,
                            version: 0,
                            ..Default::default()
                        };
                        // SAFETY: `fh` is a valid fan handle.
                        (unsafe { get_props(fh, &mut p) } == CTL_RESULT_SUCCESS).then(|| {
                            let pct =
                                (p.supported_units & (1u32 << CTL_FAN_SPEED_UNITS_PERCENT)) != 0;
                            let rpm = (p.supported_units & (1u32 << CTL_FAN_SPEED_UNITS_RPM)) != 0;
                            let max = (p.max_rpm > 0).then_some(p.max_rpm);
                            (pct, rpm, max)
                        })
                    })
                    .unwrap_or((true, false, None));
                fans.push(CachedFan {
                    handle: fh,
                    supports_percent,
                    supports_rpm,
                    max_rpm,
                });
            }
        }

        Some(CachedIntelAdapter {
            display_name: chosen.name.clone(),
            hint_key: gpu_name_hint.trim().to_ascii_lowercase(),
            gpu_temp_handles,
            global_temp_handles,
            fallback_temp_handles,
            mem_temp_handles,
            gpu_freq_handles,
            mem_freq_handles,
            power_handle,
            last_energy,
            last_power_watts: None,
            fans,
        })
    }

    fn read_max_temp(
        get_temp: FnTempGetState,
        handles: &[*mut c_void],
        fatal_error: &mut Option<u32>,
    ) -> Option<f64> {
        let mut best: Option<f64> = None;
        for &th in handles {
            if fatal_error.is_some() {
                break;
            }
            let mut raw = 0.0f64;
            // SAFETY: `th` belongs to the active IGCL session.
            if record_igcl_status(unsafe { get_temp(th, &mut raw) }, fatal_error) {
                if let Some(c) = decode_temperature_c(raw) {
                    best = Some(best.map_or(c, |cur| cur.max(c)));
                }
            }
        }
        best
    }

    fn read_power_watts(
        get_energy: FnPowerGetEnergy,
        adapter: &mut CachedIntelAdapter,
        fatal_error: &mut Option<u32>,
    ) -> Option<f64> {
        let ph = adapter.power_handle?;
        let mut counter = CtlPowerEnergyCounter {
            size: std::mem::size_of::<CtlPowerEnergyCounter>() as u32,
            version: 0,
            energy: 0,
            timestamp: 0,
        };
        // SAFETY: `ph` belongs to the active IGCL session.
        if !record_igcl_status(unsafe { get_energy(ph, &mut counter) }, fatal_error) {
            return None;
        }
        if counter.timestamp == 0 {
            return None;
        }
        let curr = EnergySample {
            energy_uj: counter.energy,
            timestamp_us: counter.timestamp,
        };
        let Some(prev) = adapter.last_energy else {
            adapter.last_energy = Some(curr);
            return None;
        };

        if curr.timestamp_us <= prev.timestamp_us {
            if curr.timestamp_us < prev.timestamp_us {
                adapter.last_energy = Some(curr);
                adapter.last_power_watts = None;
            }
            return adapter.last_power_watts;
        }

        let dt_us = curr.timestamp_us - prev.timestamp_us;
        if dt_us < MIN_ENERGY_DELTA_US {
            return adapter.last_power_watts;
        }

        adapter.last_energy = Some(curr);
        if dt_us > MAX_ENERGY_DELTA_US {
            adapter.last_power_watts = None;
            return None;
        }

        let watts = compute_power_watts(prev, curr);
        adapter.last_power_watts = watts;
        watts
    }

    fn read_fan_percent(
        get_fan_state: FnFanGetState,
        fans: &[CachedFan],
        fatal_error: &mut Option<u32>,
    ) -> Option<f64> {
        for fan in fans {
            if fatal_error.is_some() {
                break;
            }
            let percent_raw = if fan.supports_percent {
                let mut speed = -1i32;
                // SAFETY: `fan.handle` belongs to the active IGCL session.
                record_igcl_status(
                    unsafe { get_fan_state(fan.handle, CTL_FAN_SPEED_UNITS_PERCENT, &mut speed) },
                    fatal_error,
                )
                .then_some(speed)
            } else {
                None
            };
            if let Some(pct) = decode_fan_speed_percent(percent_raw, None, None) {
                return Some(pct);
            }
            if fatal_error.is_some() {
                break;
            }
            if fan.supports_rpm && fan.max_rpm.is_some() {
                let mut rpm = -1i32;
                // SAFETY: `fan.handle` belongs to the active IGCL session.
                let rpm_raw = record_igcl_status(
                    unsafe { get_fan_state(fan.handle, CTL_FAN_SPEED_UNITS_RPM, &mut rpm) },
                    fatal_error,
                )
                .then_some(rpm);
                if let Some(pct) = decode_fan_speed_percent(None, rpm_raw, fan.max_rpm) {
                    return Some(pct);
                }
            }
        }
        None
    }

    /// Collects Intel GPU telemetry via read-only IGCL.
    pub fn collect(
        gpu_name: &str,
        _gpu_vendor: &str,
        required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        if !needs_any_intel_metric(required_only) {
            return Vec::new();
        }

        let lock = IGCL_STATE.get_or_init(|| Mutex::new(IgclCache::Uninitialized));
        let Ok(mut guard) = lock.lock() else {
            return Vec::new();
        };

        let should_init = match &*guard {
            IgclCache::Uninitialized => true,
            IgclCache::Unavailable(at) => at.elapsed() >= UNAVAILABLE_COOLDOWN,
            IgclCache::Loaded(_) => false,
        };
        if should_init {
            match load_igcl_api() {
                Ok(api) => match discover_primary_adapter(&api, gpu_name) {
                    Some(adapter) => {
                        *guard = IgclCache::Loaded(Box::new(IgclSession { api, adapter }));
                    }
                    None => {
                        drop(api);
                        *guard = IgclCache::Unavailable(Instant::now());
                        return Vec::new();
                    }
                },
                Err(_) => {
                    *guard = IgclCache::Unavailable(Instant::now());
                    return Vec::new();
                }
            }
        }

        let IgclCache::Loaded(session) = &mut *guard else {
            return Vec::new();
        };

        let hint_key = gpu_name.trim().to_ascii_lowercase();
        if !hint_key.is_empty() && session.adapter.hint_key != hint_key {
            if let Some(refreshed) = discover_primary_adapter(&session.api, gpu_name) {
                session.adapter = refreshed;
            } else {
                session.adapter.hint_key = hint_key;
            }
        }

        let hardware_name = if gpu_name.trim().is_empty() {
            session.adapter.display_name.clone()
        } else {
            gpu_name.to_string()
        };

        let want_gpu_temp = is_id_needed(required_only, "gpu.temperature");
        let want_mem_temp = is_id_needed(required_only, "gpu.memory_temperature");
        let want_gpu_clock = is_id_needed(required_only, "gpu.clock");
        let want_mem_clock = is_id_needed(required_only, "gpu.memory_clock");
        let want_voltage = is_id_needed(required_only, "gpu.voltage");
        let want_power = is_id_needed(required_only, "gpu.power");
        let want_fan = is_id_needed(required_only, "gpu.fan_speed");
        let want_lim_power = is_id_needed(required_only, "gpu.limit_power");
        let want_lim_thermal = is_id_needed(required_only, "gpu.limit_thermal");
        let want_lim_voltage = is_id_needed(required_only, "gpu.limit_voltage");

        let mut out = Vec::with_capacity(INTEL_SENSOR_IDS.len());
        let mut fatal_error: Option<u32> = None;

        if fatal_error.is_none() && (want_gpu_temp || want_mem_temp) {
            if let Some(get_temp) = session.api.temp_get_state {
                if want_gpu_temp {
                    let gpu_temp = read_max_temp(
                        get_temp,
                        &session.adapter.gpu_temp_handles,
                        &mut fatal_error,
                    )
                    .or_else(|| {
                        if fatal_error.is_none() {
                            read_max_temp(
                                get_temp,
                                &session.adapter.global_temp_handles,
                                &mut fatal_error,
                            )
                        } else {
                            None
                        }
                    })
                    .or_else(|| {
                        if fatal_error.is_none() {
                            read_max_temp(
                                get_temp,
                                &session.adapter.fallback_temp_handles,
                                &mut fatal_error,
                            )
                        } else {
                            None
                        }
                    });
                    if let Some(temp_c) = gpu_temp {
                        out.push(make_reading(
                            "gpu.temperature",
                            "GPU Temperature",
                            SensorCategory::Gpu,
                            &hardware_name,
                            "Temperature",
                            Some(temp_c),
                            "degC",
                            IGCL_VENDOR,
                            IGCL_SOURCE,
                        ));
                    }
                }
                if fatal_error.is_none() && want_mem_temp {
                    if let Some(mem_temp_c) = read_max_temp(
                        get_temp,
                        &session.adapter.mem_temp_handles,
                        &mut fatal_error,
                    ) {
                        out.push(make_reading(
                            "gpu.memory_temperature",
                            "GPU Memory Temperature",
                            SensorCategory::Gpu,
                            &hardware_name,
                            "Temperature",
                            Some(mem_temp_c),
                            "degC",
                            IGCL_VENDOR,
                            IGCL_SOURCE,
                        ));
                    }
                }
            }
        }

        let want_gpu_freq = want_gpu_clock
            || want_voltage
            || want_lim_power
            || want_lim_thermal
            || want_lim_voltage;
        if fatal_error.is_none() && want_gpu_freq {
            if let Some(get_freq) = session.api.freq_get_state {
                let mut clock_mhz: Option<f64> = None;
                let mut voltage_v: Option<f64> = None;
                let mut throttle_mask: u32 = 0;
                let mut freq_state_ok = false;

                for &fh in &session.adapter.gpu_freq_handles {
                    if fatal_error.is_some() {
                        break;
                    }
                    let mut st = CtlFreqState {
                        size: std::mem::size_of::<CtlFreqState>() as u32,
                        version: 0,
                        ..Default::default()
                    };
                    // SAFETY: `fh` belongs to the active IGCL session.
                    if record_igcl_status(unsafe { get_freq(fh, &mut st) }, &mut fatal_error) {
                        freq_state_ok = true;
                        if let Some(mhz) = decode_freq_mhz(st.actual, st.request) {
                            clock_mhz = Some(clock_mhz.map_or(mhz, |cur| cur.max(mhz)));
                        }
                        if let Some(v) = decode_voltage_volts(st.current_voltage) {
                            voltage_v = Some(voltage_v.map_or(v, |cur| cur.max(v)));
                        }
                        throttle_mask |= st.throttle_reasons;
                    }
                }

                if want_gpu_clock {
                    if let Some(mhz) = clock_mhz {
                        out.push(make_reading(
                            "gpu.clock",
                            "GPU Clock",
                            SensorCategory::Gpu,
                            &hardware_name,
                            "Clock",
                            Some(mhz),
                            "MHz",
                            IGCL_VENDOR,
                            IGCL_SOURCE,
                        ));
                    }
                }
                if want_voltage {
                    if let Some(v) = voltage_v {
                        out.push(make_reading(
                            "gpu.voltage",
                            "GPU Voltage",
                            SensorCategory::Gpu,
                            &hardware_name,
                            "Voltage",
                            Some(v),
                            "V",
                            IGCL_VENDOR,
                            IGCL_SOURCE,
                        ));
                    }
                }
                if freq_state_ok {
                    let limits = decode_throttle_limits(throttle_mask);
                    if want_lim_power {
                        out.push(make_reading(
                            "gpu.limit_power",
                            "GPU Power Limit",
                            SensorCategory::Gpu,
                            &hardware_name,
                            "Load",
                            Some(limits.power),
                            "%",
                            IGCL_VENDOR,
                            IGCL_SOURCE,
                        ));
                    }
                    if want_lim_thermal {
                        out.push(make_reading(
                            "gpu.limit_thermal",
                            "GPU Thermal Limit",
                            SensorCategory::Gpu,
                            &hardware_name,
                            "Load",
                            Some(limits.thermal),
                            "%",
                            IGCL_VENDOR,
                            IGCL_SOURCE,
                        ));
                    }
                    if want_lim_voltage {
                        out.push(make_reading(
                            "gpu.limit_voltage",
                            "GPU Voltage Limit",
                            SensorCategory::Gpu,
                            &hardware_name,
                            "Load",
                            Some(limits.voltage),
                            "%",
                            IGCL_VENDOR,
                            IGCL_SOURCE,
                        ));
                    }
                }
            }
        }

        if fatal_error.is_none() && want_mem_clock {
            if let Some(get_freq) = session.api.freq_get_state {
                let mut mem_mhz: Option<f64> = None;
                for &fh in &session.adapter.mem_freq_handles {
                    if fatal_error.is_some() {
                        break;
                    }
                    let mut st = CtlFreqState {
                        size: std::mem::size_of::<CtlFreqState>() as u32,
                        version: 0,
                        ..Default::default()
                    };
                    // SAFETY: `fh` belongs to the active IGCL session.
                    if record_igcl_status(unsafe { get_freq(fh, &mut st) }, &mut fatal_error) {
                        if let Some(mhz) = decode_freq_mhz(st.actual, st.request) {
                            mem_mhz = Some(mem_mhz.map_or(mhz, |cur| cur.max(mhz)));
                        }
                    }
                }
                if let Some(mhz) = mem_mhz {
                    out.push(make_reading(
                        "gpu.memory_clock",
                        "GPU Memory Clock",
                        SensorCategory::Gpu,
                        &hardware_name,
                        "Clock",
                        Some(mhz),
                        "MHz",
                        IGCL_VENDOR,
                        IGCL_SOURCE,
                    ));
                }
            }
        }

        if fatal_error.is_none() && want_power {
            if let Some(get_energy) = session.api.power_get_energy {
                if let Some(watts) =
                    read_power_watts(get_energy, &mut session.adapter, &mut fatal_error)
                {
                    out.push(make_reading(
                        "gpu.power",
                        "GPU Power",
                        SensorCategory::Gpu,
                        &hardware_name,
                        "Power",
                        Some(watts),
                        "W",
                        IGCL_VENDOR,
                        IGCL_SOURCE,
                    ));
                }
            }
        }

        if fatal_error.is_none() && want_fan && !session.adapter.fans.is_empty() {
            if let Some(get_fan) = session.api.fan_get_state {
                if let Some(pct) =
                    read_fan_percent(get_fan, &session.adapter.fans, &mut fatal_error)
                {
                    out.push(make_reading(
                        "gpu.fan_speed",
                        "GPU Fan Speed",
                        SensorCategory::Gpu,
                        &hardware_name,
                        "Control",
                        Some(pct),
                        "%",
                        IGCL_VENDOR,
                        IGCL_SOURCE,
                    ));
                }
            }
        }

        if fatal_error.is_some() {
            *guard = IgclCache::Uninitialized;
        }

        out
    }

    /// Closes the cached IGCL handle and unloads `ControlLib.dll`.
    pub fn shutdown() {
        if let Some(lock) = IGCL_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = IgclCache::Uninitialized;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_igcl_probed() -> bool {
        IGCL_STATE
            .get()
            .and_then(|lock| lock.lock().ok())
            .is_some_and(|guard| !matches!(*guard, IgclCache::Uninitialized))
    }

    #[cfg(test)]
    pub(crate) fn is_igcl_loaded() -> bool {
        IGCL_STATE
            .get()
            .and_then(|lock| lock.lock().ok())
            .is_some_and(|guard| matches!(*guard, IgclCache::Loaded(_)))
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub fn collect(
        _gpu_name: &str,
        _gpu_vendor: &str,
        _required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        Vec::new()
    }

    pub fn shutdown() {}
}

pub use imp::{collect, shutdown};
#[cfg(all(test, target_os = "windows"))]
pub(crate) use imp::{is_igcl_loaded, is_igcl_probed};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "win-hw-sensors-igcl-{}-{}-{}",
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
    fn igcl_abi_struct_sizes_match_reference() {
        assert_eq!(std::mem::size_of::<CtlApplicationId>(), 16);
        assert_eq!(std::mem::size_of::<CtlInitArgs>(), 36);
        assert_eq!(std::mem::size_of::<CtlTempProperties>(), 24);
        assert_eq!(std::mem::size_of::<CtlFreqProperties>(), 32);
        assert_eq!(std::mem::size_of::<CtlFreqState>(), 56);
        assert_eq!(std::mem::size_of::<CtlPowerProperties>(), 20);
        assert_eq!(std::mem::size_of::<CtlPowerEnergyCounter>(), 24);
        assert_eq!(std::mem::size_of::<CtlFanProperties>(), 24);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<CtlDeviceAdapterProperties>(), 320);
    }

    #[test]
    fn decode_throttle_limits_covers_power_thermal_voltage_none_and_combined() {
        assert_eq!(
            decode_throttle_limits(0),
            ThrottleLimits {
                power: 0.0,
                thermal: 0.0,
                voltage: 0.0,
            }
        );

        for flag in [
            CTL_FREQ_THROTTLE_REASON_FLAG_AVE_PWR_CAP,
            CTL_FREQ_THROTTLE_REASON_FLAG_BURST_PWR_CAP,
            CTL_FREQ_THROTTLE_REASON_FLAG_PSU_ALERT,
        ] {
            assert_eq!(
                decode_throttle_limits(flag),
                ThrottleLimits {
                    power: 100.0,
                    thermal: 0.0,
                    voltage: 0.0,
                }
            );
        }

        assert_eq!(
            decode_throttle_limits(CTL_FREQ_THROTTLE_REASON_FLAG_THERMAL_LIMIT),
            ThrottleLimits {
                power: 0.0,
                thermal: 100.0,
                voltage: 0.0,
            }
        );

        assert_eq!(
            decode_throttle_limits(CTL_FREQ_THROTTLE_REASON_FLAG_CURRENT_LIMIT),
            ThrottleLimits {
                power: 0.0,
                thermal: 0.0,
                voltage: 100.0,
            }
        );

        assert_eq!(
            decode_throttle_limits(
                CTL_FREQ_THROTTLE_REASON_FLAG_SW_RANGE | CTL_FREQ_THROTTLE_REASON_FLAG_HW_RANGE
            ),
            ThrottleLimits {
                power: 0.0,
                thermal: 0.0,
                voltage: 0.0,
            }
        );

        assert_eq!(
            decode_throttle_limits(
                CTL_FREQ_THROTTLE_REASON_FLAG_AVE_PWR_CAP
                    | CTL_FREQ_THROTTLE_REASON_FLAG_CURRENT_LIMIT
                    | CTL_FREQ_THROTTLE_REASON_FLAG_THERMAL_LIMIT
            ),
            ThrottleLimits {
                power: 100.0,
                thermal: 100.0,
                voltage: 100.0,
            }
        );
    }

    #[test]
    fn compute_power_watts_handles_normal_zero_dt_wraparound_and_bounds() {
        let prev = EnergySample {
            energy_uj: 10_000_000,
            timestamp_us: 1_000_000,
        };

        let curr = EnergySample {
            energy_uj: 135_000_000,
            timestamp_us: 2_000_000,
        };
        let watts = compute_power_watts(prev, curr).expect("valid delta");
        assert!((watts - 125.0).abs() < 1e-6);

        let idle = EnergySample {
            energy_uj: 10_000_000,
            timestamp_us: 1_050_000,
        };
        assert_eq!(compute_power_watts(prev, idle), Some(0.0));
        assert_eq!(compute_power_watts(prev, prev), None);
        assert_eq!(
            compute_power_watts(
                prev,
                EnergySample {
                    energy_uj: 20_000_000,
                    timestamp_us: 900_000,
                }
            ),
            None
        );
        assert_eq!(
            compute_power_watts(
                prev,
                EnergySample {
                    energy_uj: 12_000_000,
                    timestamp_us: 1_049_999,
                }
            ),
            None
        );
        assert_eq!(
            compute_power_watts(
                prev,
                EnergySample {
                    energy_uj: 500_000_000,
                    timestamp_us: 31_000_001,
                }
            ),
            None
        );
        assert_eq!(
            compute_power_watts(
                prev,
                EnergySample {
                    energy_uj: 9_999_999,
                    timestamp_us: 2_000_000,
                }
            ),
            None
        );
        assert_eq!(
            compute_power_watts(
                prev,
                EnergySample {
                    energy_uj: 810_000_000,
                    timestamp_us: 2_000_000,
                }
            ),
            Some(800.0)
        );
        assert_eq!(
            compute_power_watts(
                prev,
                EnergySample {
                    energy_uj: 810_000_001,
                    timestamp_us: 2_000_000,
                }
            ),
            None
        );
    }

    #[test]
    fn select_primary_intel_adapter_prefers_discrete_arc_and_accepts_integrated_uhd() {
        let uhd = IntelAdapterCandidate {
            name: "Intel(R) UHD Graphics 770".to_string(),
            is_integrated: true,
        };
        let iris = IntelAdapterCandidate {
            name: "Intel(R) Iris(R) Xe Graphics".to_string(),
            is_integrated: true,
        };
        let arc = IntelAdapterCandidate {
            name: "Intel(R) Arc(TM) A770 Graphics".to_string(),
            is_integrated: false,
        };

        assert_eq!(select_primary_intel_adapter(&[], ""), None);
        assert_eq!(
            select_primary_intel_adapter(&[uhd.clone(), arc.clone()], ""),
            Some(1)
        );
        assert_eq!(
            select_primary_intel_adapter(&[uhd.clone(), arc.clone()], "Intel"),
            Some(1)
        );
        assert_eq!(
            select_primary_intel_adapter(&[arc.clone(), uhd.clone()], "Intel"),
            Some(0)
        );
        assert_eq!(
            select_primary_intel_adapter(&[uhd.clone(), arc.clone()], "Intel(R) UHD Graphics 770"),
            Some(0)
        );
        assert_eq!(
            select_primary_intel_adapter(
                &[uhd.clone(), arc.clone()],
                "Intel(R) Arc(TM) A770 Graphics"
            ),
            Some(1)
        );
        assert_eq!(select_primary_intel_adapter(&[uhd], ""), Some(0));
        assert_eq!(
            select_primary_intel_adapter(&[iris], "Intel(R) Iris(R) Xe Graphics"),
            Some(0)
        );
    }

    #[test]
    fn needs_any_intel_metric_respects_required_only_gating() {
        assert!(needs_any_intel_metric(None));

        let cpu_only = vec!["cpu.usage".to_string(), "ram.usage".to_string()];
        assert!(!needs_any_intel_metric(Some(&cpu_only)));

        let d3dkmt_only = vec!["gpu.usage".to_string(), "gpu.vram_usage".to_string()];
        assert!(!needs_any_intel_metric(Some(&d3dkmt_only)));

        for &id in INTEL_SENSOR_IDS {
            let single = vec![id.to_string()];
            assert!(needs_any_intel_metric(Some(&single)));
        }
    }

    #[test]
    fn scalar_decoders_and_intel_hints_validate_bounds() {
        assert_eq!(decode_temperature_c(-1.0), None);
        assert_eq!(decode_temperature_c(0.0), Some(0.0));
        assert_eq!(decode_temperature_c(64.5), Some(64.5));
        assert_eq!(decode_temperature_c(130.0), Some(130.0));
        assert_eq!(decode_temperature_c(130.1), None);
        assert_eq!(decode_temperature_c(f64::NAN), None);

        assert_eq!(decode_freq_mhz(2400.0, 2100.0), Some(2400.0));
        assert_eq!(decode_freq_mhz(0.0, 1800.0), Some(1800.0));
        assert_eq!(decode_freq_mhz(-1.0, 1500.0), Some(1500.0));
        assert_eq!(decode_freq_mhz(0.0, 0.0), None);
        assert_eq!(decode_freq_mhz(f64::INFINITY, -1.0), None);

        assert_eq!(decode_voltage_volts(-1.0), None);
        assert_eq!(decode_voltage_volts(0.19), None);
        assert_eq!(decode_voltage_volts(0.85), Some(0.85));
        assert_eq!(decode_voltage_volts(2.0), Some(2.0));
        assert_eq!(decode_voltage_volts(2.01), None);

        assert_eq!(decode_fan_speed_percent(Some(45), None, None), Some(45.0));
        assert_eq!(decode_fan_speed_percent(Some(0), None, None), Some(0.0));
        assert_eq!(decode_fan_speed_percent(Some(100), None, None), Some(100.0));
        assert_eq!(decode_fan_speed_percent(Some(-1), None, None), None);
        assert_eq!(decode_fan_speed_percent(Some(101), None, None), None);
        assert_eq!(
            decode_fan_speed_percent(None, Some(1500), Some(3000)),
            Some(50.0)
        );
        assert_eq!(decode_fan_speed_percent(None, Some(-1), Some(3000)), None);

        assert!(is_intel_hint("Intel(R) Arc(TM) A770 Graphics", "Intel"));
        assert!(is_intel_hint("Intel(R) Iris(R) Xe Graphics", ""));
        assert!(is_intel_hint("UHD Graphics 770", ""));
        assert!(is_intel_hint("Arc B580", ""));
        assert!(!is_intel_hint("NVIDIA GeForce RTX 4090", "NVIDIA"));
        assert!(!is_intel_hint("AMD Radeon RX 7900 XTX", "AMD"));
    }

    #[test]
    fn approved_root_validation_rejects_relative_and_outside_paths() {
        let temp = TempDir::new("roots");
        let approved = temp.0.join("approved");
        let outside = temp.0.join("outside");
        fs::create_dir_all(&approved).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let outside_dll = outside.join(IGCL_LIBRARY_NAME);
        fs::write(&outside_dll, b"MZ").unwrap();

        assert_eq!(
            resolve_from_candidates(
                &[PathBuf::from(IGCL_LIBRARY_NAME)],
                std::slice::from_ref(&approved)
            ),
            Err(IgclLoadError::NotFound)
        );
        assert_eq!(
            resolve_from_candidates(&[outside_dll], std::slice::from_ref(&approved)),
            Err(IgclLoadError::UntrustedPath)
        );

        let missing_dll = approved.join("missing.dll");
        assert_eq!(
            resolve_from_candidates(&[missing_dll], std::slice::from_ref(&approved)),
            Err(IgclLoadError::NotFound)
        );

        let valid_dll = approved.join(IGCL_LIBRARY_NAME);
        fs::write(&valid_dll, b"MZ").unwrap();
        assert_eq!(
            resolve_from_candidates(std::slice::from_ref(&valid_dll), &[approved]),
            Ok(valid_dll)
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn collect_skips_igcl_probe_when_required_only_excludes_intel_metrics() {
        let _lock = crate::sensor_test_lock();
        shutdown();
        assert!(!is_igcl_probed());

        let d3dkmt_only = vec!["gpu.usage".to_string(), "gpu.vram_usage".to_string()];
        let readings = collect(
            "Intel(R) Arc(TM) A770 Graphics",
            "Intel",
            Some(&d3dkmt_only),
        );
        assert!(readings.is_empty());
        assert!(!is_igcl_probed());
    }
}
