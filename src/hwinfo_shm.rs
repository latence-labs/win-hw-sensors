//! Opportunistic read-only HWiNFO shared memory parser (`Global\HWiNFO_SENS_SM2`).

use crate::{is_id_needed, is_needed, make_reading, SensorCategory, SensorReading};

const HWINFO_MAGIC: u32 = 0x5369_5748; // "HWiS" LE
const HEADER_SIZE: usize = 44;
const MIN_SENSOR_ELEMENT_SIZE: usize = 264;
const MIN_READING_ELEMENT_SIZE: usize = 316;
const MAX_SENSOR_ELEMENTS: usize = 4096;
const MAX_READING_ELEMENTS: usize = 65_536;

const READING_TYPE_TEMP: u32 = 1;
const READING_TYPE_VOLT: u32 = 2;
const READING_TYPE_POWER: u32 = 5;
const READING_TYPE_USAGE: u32 = 7;
const READING_TYPE_OTHER: u32 = 8;

/// Sensor IDs that can be supplemented from HWiNFO shared memory.
pub const HWINFO_SENSOR_IDS: &[&str] = &[
    "cpu.temperature",
    "cpu.max_core_temperature",
    "cpu.l3_temperature",
    "cpu.power",
    "cpu.soc_power",
    "cpu.voltage",
    "gpu.hot_spot_temperature",
    "gpu.memory_temperature",
    "gpu.voltage",
    "gpu.limit_reliable_voltage",
    "gpu.limit_operational_voltage",
];

#[derive(Clone, Debug)]
struct ShmSensor {
    name_orig: String,
    name_user: String,
}

#[derive(Clone, Debug)]
struct ShmReading {
    reading_type: u32,
    sensor_index: usize,
    label_orig: String,
    unit: String,
    value: f64,
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_i64_le(buf: &[u8], offset: usize) -> Option<i64> {
    let bytes: [u8; 8] = buf.get(offset..offset + 8)?.try_into().ok()?;
    Some(i64::from_le_bytes(bytes))
}

fn read_f64_le(buf: &[u8], offset: usize) -> Option<f64> {
    let bytes: [u8; 8] = buf.get(offset..offset + 8)?.try_into().ok()?;
    Some(f64::from_le_bytes(bytes))
}

/// Validates the 44-byte `HWiNFO_SENS_SM2` header and returns `(poll_time, used_bytes)`.
pub fn parse_shm_header(hdr: &[u8]) -> Option<(i64, usize)> {
    if hdr.len() < HEADER_SIZE {
        return None;
    }
    if read_u32_le(hdr, 0)? != HWINFO_MAGIC || read_u32_le(hdr, 4)? < 1 {
        return None;
    }
    let poll_time = read_i64_le(hdr, 12)?;
    let sensor_offset = read_u32_le(hdr, 20)? as usize;
    let sensor_elem_size = read_u32_le(hdr, 24)? as usize;
    let num_sensors = read_u32_le(hdr, 28)? as usize;
    let reading_offset = read_u32_le(hdr, 32)? as usize;
    let reading_elem_size = read_u32_le(hdr, 36)? as usize;
    let num_readings = read_u32_le(hdr, 40)? as usize;

    if sensor_elem_size < MIN_SENSOR_ELEMENT_SIZE || reading_elem_size < MIN_READING_ELEMENT_SIZE {
        return None;
    }
    if num_sensors > MAX_SENSOR_ELEMENTS || num_readings > MAX_READING_ELEMENTS {
        return None;
    }
    let sensor_end = sensor_offset.checked_add(sensor_elem_size.checked_mul(num_sensors)?)?;
    let reading_end = reading_offset.checked_add(reading_elem_size.checked_mul(num_readings)?)?;
    let used_bytes = HEADER_SIZE.max(sensor_end).max(reading_end);
    Some((poll_time, used_bytes))
}

fn normalize_limit_pct(value: f64, unit: &str) -> f64 {
    if unit.eq_ignore_ascii_case("%") {
        value.clamp(0.0, 100.0)
    } else if value > 0.0 {
        100.0
    } else {
        0.0
    }
}

fn decode_c_str(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).trim().to_string()
}

fn parse_raw_shm(buf: &[u8]) -> Option<(Vec<ShmSensor>, Vec<ShmReading>)> {
    if buf.len() < HEADER_SIZE {
        return None;
    }
    if read_u32_le(buf, 0)? != HWINFO_MAGIC || read_u32_le(buf, 4)? < 1 {
        return None;
    }

    let sensor_offset = read_u32_le(buf, 20)? as usize;
    let sensor_elem_size = read_u32_le(buf, 24)? as usize;
    let num_sensors = read_u32_le(buf, 28)? as usize;
    let reading_offset = read_u32_le(buf, 32)? as usize;
    let reading_elem_size = read_u32_le(buf, 36)? as usize;
    let num_readings = read_u32_le(buf, 40)? as usize;

    if sensor_elem_size < MIN_SENSOR_ELEMENT_SIZE || reading_elem_size < MIN_READING_ELEMENT_SIZE {
        return None;
    }
    if num_sensors > MAX_SENSOR_ELEMENTS || num_readings > MAX_READING_ELEMENTS {
        return None;
    }

    let sensor_end = sensor_offset.checked_add(sensor_elem_size.checked_mul(num_sensors)?)?;
    let reading_end = reading_offset.checked_add(reading_elem_size.checked_mul(num_readings)?)?;
    if sensor_end > buf.len() || reading_end > buf.len() {
        return None;
    }

    let mut sensors = Vec::with_capacity(num_sensors);
    for i in 0..num_sensors {
        let base = sensor_offset + i * sensor_elem_size;
        sensors.push(ShmSensor {
            name_orig: decode_c_str(&buf[base + 8..base + 136]),
            name_user: decode_c_str(&buf[base + 136..base + 264]),
        });
    }

    let mut readings = Vec::with_capacity(num_readings);
    for i in 0..num_readings {
        let base = reading_offset + i * reading_elem_size;
        let reading_type = read_u32_le(buf, base)?;
        let sensor_index = read_u32_le(buf, base + 4)? as usize;
        if sensor_index >= sensors.len() {
            continue;
        }
        let label_orig = decode_c_str(&buf[base + 12..base + 140]);
        let unit = decode_c_str(&buf[base + 268..base + 284]);
        let value = read_f64_le(buf, base + 284)?;
        if !value.is_finite() {
            continue;
        }
        readings.push(ShmReading {
            reading_type,
            sensor_index,
            label_orig,
            unit,
            value,
        });
    }

    Some((sensors, readings))
}

fn is_cpu_sensor(sensor: &ShmSensor) -> bool {
    let orig = sensor.name_orig.to_ascii_lowercase();
    let user = sensor.name_user.to_ascii_lowercase();
    (orig.contains("cpu") || user.contains("cpu")) && !orig.contains("gpu") && !user.contains("gpu")
}

fn is_gpu_sensor(sensor: &ShmSensor) -> bool {
    let orig = sensor.name_orig.to_ascii_lowercase();
    let user = sensor.name_user.to_ascii_lowercase();
    orig.contains("gpu")
        || user.contains("gpu")
        || orig.contains("geforce")
        || orig.contains("radeon")
        || orig.contains("arc ")
}

fn normalize_volts(value: f64, unit: &str) -> f64 {
    if unit.eq_ignore_ascii_case("mv") {
        value / 1000.0
    } else {
        value
    }
}

fn cpu_voltage_score(label: &str, volts: f64) -> u8 {
    if !(0.2..=2.2).contains(&volts)
        || label.contains("soc")
        || label.contains("uncore")
        || label.contains("io")
        || label.contains("vddio")
        || label.contains("offset")
        || label.contains("dram")
        || label.contains("pll")
        || label.contains("1.8v")
        || label.contains("misc")
    {
        return 0;
    }
    if label == "vcore"
        || label == "cpu vcore"
        || label == "core voltage"
        || label.contains("cpu core voltage")
        || label.contains("svi2 tfn")
    {
        120
    } else if label.contains("core vid") || label == "vid" {
        105
    } else if label.contains("vcore") || label.contains("core") {
        90
    } else {
        0
    }
}

/// Parses a raw `HWiNFO_SENS_SM2` buffer into normalized [`SensorReading`] entries.
pub fn parse_shm_bytes(
    buf: &[u8],
    cpu_name: &str,
    gpu_name: &str,
    gpu_vendor: &str,
    required_only: Option<&[String]>,
) -> Vec<SensorReading> {
    let Some((sensors, raw_readings)) = parse_raw_shm(buf) else {
        return Vec::new();
    };

    let cpu_hw = if cpu_name.trim().is_empty() {
        "CPU"
    } else {
        cpu_name
    };
    let gpu_hw = if gpu_name.trim().is_empty() {
        "GPU"
    } else {
        gpu_name
    };
    let gpu_vendor_str = if gpu_vendor.trim().is_empty() {
        "GPU"
    } else {
        gpu_vendor
    };
    const SOURCE: &str = "hwinfo";

    let mut cpu_temp: Option<(u8, f64)> = None;
    let mut cpu_max_core_temp: Option<f64> = None;
    let mut cpu_l3_temp: Option<f64> = None;
    let mut cpu_power: Option<(u8, f64)> = None;
    let mut cpu_soc_power: Option<(u8, f64)> = None;
    let mut cpu_voltage: Option<(u8, f64)> = None;
    let mut gpu_hotspot_temp: Option<f64> = None;
    let mut gpu_memory_temp: Option<f64> = None;
    let mut gpu_voltage: Option<(u8, f64)> = None;
    let mut gpu_limit_rel_v: Option<f64> = None;
    let mut gpu_limit_op_v: Option<f64> = None;

    for r in raw_readings {
        let sensor = &sensors[r.sensor_index];
        let label = r.label_orig.to_ascii_lowercase();
        let is_cpu = is_cpu_sensor(sensor);
        let is_gpu = is_gpu_sensor(sensor);

        match r.reading_type {
            READING_TYPE_TEMP if is_cpu => {
                if label.contains("distance") || label.contains("throttl") {
                    continue;
                }
                if !(0.0..=125.0).contains(&r.value) {
                    continue;
                }
                if label.contains("l3") {
                    cpu_l3_temp = Some(cpu_l3_temp.map_or(r.value, |cur| cur.max(r.value)));
                    continue;
                }
                let pkg_score = if label.contains("tctl/tdie") || label.contains("cpu package") {
                    100
                } else if label.contains("package") || label.contains("die (average)") {
                    90
                } else if label == "core max" {
                    70
                } else {
                    0
                };
                if pkg_score > 0 && cpu_temp.is_none_or(|(s, _)| pkg_score > s) {
                    cpu_temp = Some((pkg_score, r.value));
                }

                if label == "core max"
                    || label.starts_with("core ")
                    || label.starts_with("p-core")
                    || label.starts_with("e-core")
                    || label.contains("ccd")
                {
                    cpu_max_core_temp =
                        Some(cpu_max_core_temp.map_or(r.value, |cur| cur.max(r.value)));
                }
            }
            READING_TYPE_POWER if is_cpu => {
                if !(0.0..=1000.0).contains(&r.value) {
                    continue;
                }
                if label.contains("soc power")
                    || label.contains("vddcr_soc")
                    || (label.contains("soc") && label.contains("power"))
                {
                    if (0.0..=250.0).contains(&r.value) {
                        let soc_score = if label.contains("cpu soc power") || label == "soc power" {
                            100
                        } else {
                            80
                        };
                        if cpu_soc_power.is_none_or(|(s, _)| soc_score > s) {
                            cpu_soc_power = Some((soc_score, r.value));
                        }
                    }
                    continue;
                }
                let score = if label.contains("cpu package power") || label == "cpu ppt" {
                    100
                } else if label.contains("package") || label.contains("ppt") {
                    85
                } else if label == "cpu power" {
                    70
                } else {
                    0
                };
                if score > 0 && cpu_power.is_none_or(|(s, _)| score > s) {
                    cpu_power = Some((score, r.value));
                }
            }
            READING_TYPE_VOLT if is_cpu => {
                let volts = normalize_volts(r.value, &r.unit);
                let score = cpu_voltage_score(&label, volts);
                if score > 0 && cpu_voltage.is_none_or(|(s, _)| score > s) {
                    cpu_voltage = Some((score, volts));
                }
            }
            READING_TYPE_TEMP if is_gpu => {
                if !(0.0..=130.0).contains(&r.value) {
                    continue;
                }
                if label.contains("hot spot") || label.contains("hotspot") {
                    if gpu_hotspot_temp.is_none() {
                        gpu_hotspot_temp = Some(r.value);
                    }
                } else if (label.contains("memory junction")
                    || label.contains("vram")
                    || label.contains("memory"))
                    && gpu_memory_temp.is_none()
                {
                    gpu_memory_temp = Some(r.value);
                }
            }
            READING_TYPE_VOLT if is_gpu => {
                if label.contains("memory")
                    || label.contains("12v")
                    || label.contains("pcie")
                    || label.contains("mvdd")
                    || label.contains("rail")
                {
                    continue;
                }
                let volts = normalize_volts(r.value, &r.unit);
                if !(0.2..=2.0).contains(&volts) {
                    continue;
                }
                let score = if label.contains("core voltage")
                    || label == "vddc"
                    || label.contains("nvdd")
                {
                    100
                } else if label.contains("gpu") && label.contains("voltage") {
                    80
                } else {
                    0
                };
                if score > 0 && gpu_voltage.is_none_or(|(s, _)| score > s) {
                    gpu_voltage = Some((score, volts));
                }
            }
            READING_TYPE_OTHER | READING_TYPE_USAGE
                if is_gpu
                    && (label.contains("limit") || label.contains("perf"))
                    && label.contains("voltage") =>
            {
                if (label.contains("reliability") || label.contains("reliable"))
                    && gpu_limit_rel_v.is_none()
                {
                    gpu_limit_rel_v = Some(normalize_limit_pct(r.value, &r.unit));
                } else if (label.contains("max operating") || label.contains("operational"))
                    && gpu_limit_op_v.is_none()
                {
                    gpu_limit_op_v = Some(normalize_limit_pct(r.value, &r.unit));
                }
            }
            _ => {}
        }
    }

    let mut out = Vec::with_capacity(11);
    let mut push = |id, label, cat, hw, stype, val, unit, vendor| {
        if is_id_needed(required_only, id) {
            if let Some(v) = val {
                out.push(make_reading(
                    id,
                    label,
                    cat,
                    hw,
                    stype,
                    Some(v),
                    unit,
                    vendor,
                    SOURCE,
                ));
            }
        }
    };

    push(
        "cpu.temperature",
        "CPU Temperature",
        SensorCategory::Cpu,
        cpu_hw,
        "Temperature",
        cpu_temp.map(|(_, v)| v),
        "degC",
        "CPU",
    );
    push(
        "cpu.max_core_temperature",
        "CPU Max Core Temperature",
        SensorCategory::Cpu,
        cpu_hw,
        "Temperature",
        cpu_max_core_temp,
        "degC",
        "CPU",
    );
    push(
        "cpu.l3_temperature",
        "CPU L3 Temperature",
        SensorCategory::Cpu,
        cpu_hw,
        "Temperature",
        cpu_l3_temp,
        "degC",
        "CPU",
    );
    push(
        "cpu.power",
        "CPU Power",
        SensorCategory::Cpu,
        cpu_hw,
        "Power",
        cpu_power.map(|(_, v)| v),
        "W",
        "CPU",
    );
    push(
        "cpu.soc_power",
        "CPU SoC Power",
        SensorCategory::Cpu,
        cpu_hw,
        "Power",
        cpu_soc_power.map(|(_, v)| v),
        "W",
        "CPU",
    );
    push(
        "cpu.voltage",
        "CPU Voltage",
        SensorCategory::Cpu,
        cpu_hw,
        "Voltage",
        cpu_voltage.map(|(_, v)| v),
        "V",
        "CPU",
    );
    push(
        "gpu.hot_spot_temperature",
        "GPU Hot Spot Temperature",
        SensorCategory::Gpu,
        gpu_hw,
        "Temperature",
        gpu_hotspot_temp,
        "degC",
        gpu_vendor_str,
    );
    push(
        "gpu.memory_temperature",
        "GPU Memory Temperature",
        SensorCategory::Gpu,
        gpu_hw,
        "Temperature",
        gpu_memory_temp,
        "degC",
        gpu_vendor_str,
    );
    push(
        "gpu.voltage",
        "GPU Voltage",
        SensorCategory::Gpu,
        gpu_hw,
        "Voltage",
        gpu_voltage.map(|(_, v)| v),
        "V",
        gpu_vendor_str,
    );
    push(
        "gpu.limit_reliable_voltage",
        "GPU Limit Reliable Voltage",
        SensorCategory::Gpu,
        gpu_hw,
        "Load",
        gpu_limit_rel_v,
        "%",
        gpu_vendor_str,
    );
    push(
        "gpu.limit_operational_voltage",
        "GPU Limit Operational Voltage",
        SensorCategory::Gpu,
        gpu_hw,
        "Load",
        gpu_limit_op_v,
        "%",
        gpu_vendor_str,
    );

    out
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::Memory::{
        MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, VirtualQuery, FILE_MAP_READ,
        MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS,
    };

    const HWINFO_SHM_NAME: &str = "Global\\HWiNFO_SENS_SM2";
    const MAX_SHM_VIEW_BYTES: usize = 16 * 1024 * 1024;
    const ABSENT_BACKOFF: Duration = Duration::from_secs(30);

    struct ShmMapping {
        handle: HANDLE,
        ptr: *const u8,
        size: usize,
    }

    // SAFETY: Access to the mapped read-only SHM view and handle is serialized under SHM_STATE.
    unsafe impl Send for ShmMapping {}

    impl ShmMapping {
        fn open() -> Option<Self> {
            let name: Vec<u16> = HWINFO_SHM_NAME
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: `name` is NUL-terminated UTF-16; read-only access requested.
            let handle =
                unsafe { OpenFileMappingW(FILE_MAP_READ.0, false, PCWSTR(name.as_ptr())) }.ok()?;
            // SAFETY: `handle` is valid and mapped read-only.
            let view = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, 0) };
            if view.Value.is_null() {
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return None;
            }
            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: Queries the committed region size starting at `view.Value`.
            let written = unsafe {
                VirtualQuery(
                    Some(view.Value as *const c_void),
                    &mut mbi,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if written == 0 || mbi.RegionSize < HEADER_SIZE {
                unsafe {
                    let _ = UnmapViewOfFile(view);
                    let _ = CloseHandle(handle);
                }
                return None;
            }
            Some(Self {
                handle,
                ptr: view.Value.cast::<u8>(),
                size: mbi.RegionSize.min(MAX_SHM_VIEW_BYTES),
            })
        }

        fn read_header(&self) -> [u8; HEADER_SIZE] {
            let mut hdr = [0u8; HEADER_SIZE];
            // SAFETY: `self.size >= HEADER_SIZE` was verified in `open()`.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr, hdr.as_mut_ptr(), HEADER_SIZE);
            }
            hdr
        }

        fn copy_prefix_into(&self, len: usize, dst: &mut Vec<u8>) -> bool {
            if len > self.size {
                return false;
            }
            dst.resize(len, 0);
            // SAFETY: `len <= self.size` and `dst` has exactly `len` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr, dst.as_mut_ptr(), len);
            }
            true
        }
    }

    impl Drop for ShmMapping {
        fn drop(&mut self) {
            // SAFETY: `ptr` and `handle` are owned by this struct and released once.
            unsafe {
                let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.ptr as *mut c_void,
                });
                let _ = CloseHandle(self.handle);
            }
        }
    }

    struct ShmState {
        mapping: ShmMapping,
        last_poll_time: Option<i64>,
        cached_identity: (String, String, String),
        cached_readings: Vec<SensorReading>,
        scratch: Vec<u8>,
    }

    enum ShmCache {
        Uninitialized,
        Absent(Instant),
        Mapped(ShmState),
    }

    static SHM_STATE: OnceLock<Mutex<ShmCache>> = OnceLock::new();

    fn filter_readings(
        readings: &[SensorReading],
        required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        match required_only {
            None => readings.to_vec(),
            Some(_) => readings
                .iter()
                .filter(|r| is_id_needed(required_only, &r.id))
                .cloned()
                .collect(),
        }
    }

    /// Returns `true` when HWiNFO shared memory is in its negative probe backoff window.
    pub fn is_in_absent_backoff() -> bool {
        let Some(lock) = SHM_STATE.get() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        matches!(&*guard, ShmCache::Absent(at) if at.elapsed() < ABSENT_BACKOFF)
    }

    /// Collects available readings from `Global\HWiNFO_SENS_SM2` if present.
    pub fn collect(
        cpu_name: &str,
        gpu_name: &str,
        gpu_vendor: &str,
        required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        if !is_needed(required_only, HWINFO_SENSOR_IDS) {
            return Vec::new();
        }

        let lock = SHM_STATE.get_or_init(|| Mutex::new(ShmCache::Uninitialized));
        let Ok(mut guard) = lock.lock() else {
            return Vec::new();
        };

        let should_open = match &*guard {
            ShmCache::Uninitialized => true,
            ShmCache::Absent(at) => at.elapsed() >= ABSENT_BACKOFF,
            ShmCache::Mapped(_) => false,
        };
        if should_open {
            match ShmMapping::open() {
                Some(mapping) => {
                    *guard = ShmCache::Mapped(ShmState {
                        mapping,
                        last_poll_time: None,
                        cached_identity: (String::new(), String::new(), String::new()),
                        cached_readings: Vec::new(),
                        scratch: Vec::new(),
                    });
                }
                None => {
                    *guard = ShmCache::Absent(Instant::now());
                    return Vec::new();
                }
            }
        }

        let ShmCache::Mapped(state) = &mut *guard else {
            return Vec::new();
        };

        let hdr = state.mapping.read_header();
        let Some((poll_time, used_bytes)) =
            parse_shm_header(&hdr).filter(|&(_, used)| used <= state.mapping.size)
        else {
            *guard = ShmCache::Absent(Instant::now());
            return Vec::new();
        };

        let identity_matches = state.cached_identity.0 == cpu_name
            && state.cached_identity.1 == gpu_name
            && state.cached_identity.2 == gpu_vendor;
        if state.last_poll_time == Some(poll_time) && identity_matches {
            return filter_readings(&state.cached_readings, required_only);
        }

        if !state
            .mapping
            .copy_prefix_into(used_bytes, &mut state.scratch)
        {
            *guard = ShmCache::Absent(Instant::now());
            return Vec::new();
        }
        state.cached_readings =
            parse_shm_bytes(&state.scratch, cpu_name, gpu_name, gpu_vendor, None);
        state.last_poll_time = Some(poll_time);
        if !identity_matches {
            state.cached_identity = (
                cpu_name.to_string(),
                gpu_name.to_string(),
                gpu_vendor.to_string(),
            );
        }
        filter_readings(&state.cached_readings, required_only)
    }

    /// Unmaps and closes any cached HWiNFO shared memory view.
    pub fn shutdown() {
        if let Some(lock) = SHM_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = ShmCache::Uninitialized;
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub fn is_in_absent_backoff() -> bool {
        true
    }

    pub fn collect(
        _cpu_name: &str,
        _gpu_name: &str,
        _gpu_vendor: &str,
        _required_only: Option<&[String]>,
    ) -> Vec<SensorReading> {
        Vec::new()
    }

    pub fn shutdown() {}
}

pub use imp::{collect, is_in_absent_backoff, shutdown};

#[cfg(test)]
mod tests {
    use super::*;

    fn write_fixed_cstr(dst: &mut [u8], s: &str) {
        let bytes = s.as_bytes();
        let len = bytes.len().min(dst.len().saturating_sub(1));
        dst[..len].copy_from_slice(&bytes[..len]);
        dst[len] = 0;
    }

    fn build_synthetic_shm(
        sensors: &[(&str, &str)],
        readings: &[(u32, u32, &str, &str, f64)],
    ) -> Vec<u8> {
        let sensor_offset = HEADER_SIZE;
        let sensor_size = MIN_SENSOR_ELEMENT_SIZE;
        let reading_offset = sensor_offset + sensors.len() * sensor_size;
        let reading_size = MIN_READING_ELEMENT_SIZE;
        let total = reading_offset + readings.len() * reading_size;

        let mut buf = vec![0u8; total];
        buf[0..4].copy_from_slice(&HWINFO_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&2u32.to_le_bytes());
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[12..20].copy_from_slice(&1_700_000_000i64.to_le_bytes());
        buf[20..24].copy_from_slice(&(sensor_offset as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&(sensor_size as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(sensors.len() as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(reading_offset as u32).to_le_bytes());
        buf[36..40].copy_from_slice(&(reading_size as u32).to_le_bytes());
        buf[40..44].copy_from_slice(&(readings.len() as u32).to_le_bytes());

        for (i, (orig, user)) in sensors.iter().enumerate() {
            let base = sensor_offset + i * sensor_size;
            buf[base..base + 4].copy_from_slice(&(i as u32).to_le_bytes());
            write_fixed_cstr(&mut buf[base + 8..base + 136], orig);
            write_fixed_cstr(&mut buf[base + 136..base + 264], user);
        }

        for (i, (rtype, sidx, label, unit, val)) in readings.iter().enumerate() {
            let base = reading_offset + i * reading_size;
            buf[base..base + 4].copy_from_slice(&rtype.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&sidx.to_le_bytes());
            buf[base + 8..base + 12].copy_from_slice(&(i as u32).to_le_bytes());
            write_fixed_cstr(&mut buf[base + 12..base + 140], label);
            write_fixed_cstr(&mut buf[base + 140..base + 268], label);
            write_fixed_cstr(&mut buf[base + 268..base + 284], unit);
            buf[base + 284..base + 292].copy_from_slice(&val.to_le_bytes());
        }

        buf
    }

    #[test]
    fn parses_valid_synthetic_hwinfo_shm_buffer() {
        let buf = build_synthetic_shm(
            &[
                ("CPU [#0]: AMD Ryzen 7 7800X3D", "CPU"),
                ("GPU [#0]: NVIDIA GeForce RTX 4080", "GPU"),
            ],
            &[
                (READING_TYPE_TEMP, 0, "CPU (Tctl/Tdie)", "C", 64.5),
                (READING_TYPE_TEMP, 0, "Core 0", "C", 61.0),
                (READING_TYPE_TEMP, 0, "Core 1", "C", 67.2),
                (READING_TYPE_TEMP, 0, "L3 Temperatures", "C", 59.5),
                (READING_TYPE_POWER, 0, "CPU Package Power", "W", 78.4),
                (READING_TYPE_POWER, 0, "CPU SoC Power", "W", 18.2),
                (
                    READING_TYPE_VOLT,
                    0,
                    "CPU Core Voltage (SVI2 TFN)",
                    "V",
                    1.185,
                ),
                (READING_TYPE_TEMP, 1, "GPU Hot Spot Temperature", "C", 74.0),
                (
                    READING_TYPE_TEMP,
                    1,
                    "GPU Memory Junction Temperature",
                    "C",
                    72.0,
                ),
                (READING_TYPE_VOLT, 1, "GPU Core Voltage", "V", 1.025),
                (
                    READING_TYPE_OTHER,
                    1,
                    "Performance Limit - Reliability Voltage",
                    "Yes/No",
                    1.0,
                ),
                (
                    READING_TYPE_OTHER,
                    1,
                    "Performance Limit - Max Operating Voltage",
                    "Yes/No",
                    0.0,
                ),
            ],
        );

        let (poll_time, used_bytes) = parse_shm_header(&buf).expect("valid header");
        assert_eq!(poll_time, 1_700_000_000);
        assert_eq!(used_bytes, buf.len());

        let parsed = parse_shm_bytes(&buf, "Ryzen 7 7800X3D", "RTX 4080", "NVIDIA", None);
        let find = |id: &str| parsed.iter().find(|r| r.id == id).and_then(|r| r.value);

        assert_eq!(find("cpu.temperature"), Some(64.5));
        assert_eq!(find("cpu.max_core_temperature"), Some(67.2));
        assert_eq!(find("cpu.l3_temperature"), Some(59.5));
        assert_eq!(find("cpu.power"), Some(78.4));
        assert_eq!(find("cpu.soc_power"), Some(18.2));
        assert_eq!(find("cpu.voltage"), Some(1.185));
        assert_eq!(find("gpu.hot_spot_temperature"), Some(74.0));
        assert_eq!(find("gpu.memory_temperature"), Some(72.0));
        assert_eq!(find("gpu.voltage"), Some(1.025));
        assert_eq!(find("gpu.limit_reliable_voltage"), Some(100.0));
        assert_eq!(find("gpu.limit_operational_voltage"), Some(0.0));
        assert!(parsed.iter().all(|r| r.source == "hwinfo"));
    }

    #[test]
    fn rejects_corrupt_or_out_of_bounds_shm_buffers() {
        assert!(parse_shm_bytes(&[0u8; 16], "CPU", "GPU", "NVIDIA", None).is_empty());

        let mut bad_magic = build_synthetic_shm(&[("CPU [#0]", "CPU")], &[]);
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert!(parse_shm_bytes(&bad_magic, "CPU", "GPU", "NVIDIA", None).is_empty());

        let mut oob = build_synthetic_shm(
            &[("CPU [#0]", "CPU")],
            &[(READING_TYPE_TEMP, 0, "CPU Package", "C", 50.0)],
        );
        oob[40..44].copy_from_slice(&50u32.to_le_bytes());
        assert!(parse_shm_bytes(&oob, "CPU", "GPU", "NVIDIA", None).is_empty());

        let mut overflow = build_synthetic_shm(&[("CPU [#0]", "CPU")], &[]);
        overflow[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
        overflow[40..44].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse_shm_bytes(&overflow, "CPU", "GPU", "NVIDIA", None).is_empty());
    }
}
