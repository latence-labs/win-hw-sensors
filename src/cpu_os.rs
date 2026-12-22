//! Pure-Rust user-mode CPU and RAM telemetry via Win32, `ntdll`, `powrprof`, and PDH.

use std::collections::HashMap;

use crate::{is_id_needed, is_needed, make_reading, SensorCategory, SensorReading};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CpuClockSample {
    pub mean_mhz: f64,
    pub max_core_mhz: f64,
    pub effective_mhz: Option<f64>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SystemProcessorPerformanceHitcount {
    pub hits: u64,
    pub percent_frequency: u8,
    pub _pad: [u8; 7],
}

const _: () = assert!(std::mem::size_of::<SystemProcessorPerformanceHitcount>() == 16);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CorePerfDistEntry {
    pub processor_number: u32,
    pub states: Vec<(u8, u64)>,
}

/// Returns `true` for PDH aggregate instance names (`_Total`, `0,_Total`, etc.).
pub fn is_pdh_aggregate_instance(name: &str) -> bool {
    let trimmed = name.trim();
    trimmed.eq_ignore_ascii_case("_total")
        || trimmed
            .rsplit_once(',')
            .is_some_and(|(_, tail)| tail.trim().eq_ignore_ascii_case("_total"))
}

fn parse_pdh_instance_order(name: &str) -> (usize, usize) {
    let trimmed = name.trim();
    if let Some((group, cpu)) = trimmed.split_once(',') {
        (
            group.trim().parse::<usize>().unwrap_or(usize::MAX),
            cpu.trim().parse::<usize>().unwrap_or(usize::MAX),
        )
    } else {
        (0, trimmed.parse::<usize>().unwrap_or(usize::MAX))
    }
}

pub(crate) fn compute_pdh_clocks(
    freq_rows: &[(String, f64)],
    perf_rows: &[(String, f64)],
    util_rows: &[(String, f64)],
    busy_ratios: Option<&[f64]>,
) -> Option<CpuClockSample> {
    let mut freq_map: HashMap<&str, f64> = HashMap::with_capacity(freq_rows.len());
    let mut total_freq: Option<f64> = None;
    for (name, val) in freq_rows {
        let key = name.trim();
        if !val.is_finite() || *val <= 100.0 || *val > 10_000.0 {
            continue;
        }
        if is_pdh_aggregate_instance(key) {
            if key.eq_ignore_ascii_case("_total") || total_freq.is_none() {
                total_freq = Some(*val);
            }
        } else {
            freq_map.insert(key, *val);
        }
    }

    let mut perf_map: HashMap<&str, f64> = HashMap::with_capacity(perf_rows.len());
    let mut total_perf: Option<f64> = None;
    for (name, val) in perf_rows {
        let key = name.trim();
        if !val.is_finite() || *val <= 0.0 || *val > 1_000.0 {
            continue;
        }
        if is_pdh_aggregate_instance(key) {
            if key.eq_ignore_ascii_case("_total") || total_perf.is_none() {
                total_perf = Some(*val);
            }
        } else {
            perf_map.insert(key, *val);
        }
    }

    let mut util_map: HashMap<&str, f64> = HashMap::with_capacity(util_rows.len());
    let mut total_util: Option<f64> = None;
    for (name, val) in util_rows {
        let key = name.trim();
        if !val.is_finite() || !(0.0..=500.0).contains(val) {
            continue;
        }
        if is_pdh_aggregate_instance(key) {
            if key.eq_ignore_ascii_case("_total") || total_util.is_none() {
                total_util = Some(*val);
            }
        } else {
            util_map.insert(key, *val);
        }
    }

    let mut keys: Vec<&str> = freq_map
        .keys()
        .copied()
        .filter(|k| perf_map.contains_key(k))
        .collect();
    keys.sort_unstable_by_key(|k| parse_pdh_instance_order(k));

    let mut clock_sum = 0.0_f64;
    let mut clock_count = 0usize;
    let mut max_clock = 0.0_f64;
    let mut eff_sum = 0.0_f64;
    let mut eff_count = 0usize;

    for (ord, key) in keys.into_iter().enumerate() {
        let freq_mhz = freq_map[key];
        let perf_pct = perf_map[key].clamp(1.0, 500.0);
        let core_clock = freq_mhz * (perf_pct / 100.0);
        if !core_clock.is_finite() || core_clock <= 0.0 {
            continue;
        }
        clock_sum += core_clock;
        clock_count += 1;
        if core_clock > max_clock {
            max_clock = core_clock;
        }

        if let Some(&util_pct) = util_map.get(key) {
            eff_sum += freq_mhz * (util_pct / 100.0);
            eff_count += 1;
        } else if let Some(ratio) = busy_ratios.and_then(|r| r.get(ord).copied()) {
            eff_sum += core_clock * ratio.clamp(0.0, 1.0);
            eff_count += 1;
        }
    }

    if clock_count > 0 && max_clock > 0.0 {
        let mean_mhz = clock_sum / clock_count as f64;
        let effective_mhz =
            (eff_count > 0).then(|| (eff_sum / eff_count as f64).clamp(0.0, max_clock));
        return Some(CpuClockSample {
            mean_mhz,
            max_core_mhz: max_clock,
            effective_mhz,
        });
    }

    let (tf, tp) = (total_freq?, total_perf?);
    let mean_mhz = tf * (tp.clamp(1.0, 500.0) / 100.0);
    if !mean_mhz.is_finite() || mean_mhz <= 0.0 {
        return None;
    }
    let effective_mhz = total_util
        .map(|u| (tf * (u / 100.0)).clamp(0.0, mean_mhz))
        .or_else(|| {
            busy_ratios.filter(|r| !r.is_empty()).map(|r| {
                let mean_busy = r.iter().sum::<f64>() / r.len() as f64;
                (mean_mhz * mean_busy.clamp(0.0, 1.0)).clamp(0.0, mean_mhz)
            })
        });
    Some(CpuClockSample {
        mean_mhz,
        max_core_mhz: mean_mhz,
        effective_mhz,
    })
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(offset..offset + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// Parses a `SYSTEM_PROCESSOR_PERFORMANCE_DISTRIBUTION` buffer from `NtQuerySystemInformation(100)`.
pub(crate) fn parse_perf_distribution_bytes(buf: &[u8]) -> Option<Vec<CorePerfDistEntry>> {
    if buf.len() < 4 {
        return None;
    }
    let processor_count = read_u32_le(buf, 0)? as usize;
    if processor_count == 0 || processor_count > 2048 {
        return None;
    }
    let header_end = 4usize.checked_add(processor_count.checked_mul(4)?)?;
    if header_end > buf.len() {
        return None;
    }

    let hit_size = std::mem::size_of::<SystemProcessorPerformanceHitcount>();
    let mut entries = Vec::with_capacity(processor_count);
    for i in 0..processor_count {
        let offset = read_u32_le(buf, 4 + i * 4)? as usize;
        if offset < header_end || offset.checked_add(8)? > buf.len() {
            return None;
        }
        let processor_number = read_u32_le(buf, offset)?;
        let state_count = read_u32_le(buf, offset + 4)? as usize;
        if state_count > 256 {
            return None;
        }
        let states_bytes = state_count.checked_mul(hit_size)?;
        let states_start = offset + 8;
        if states_start.checked_add(states_bytes)? > buf.len() {
            return None;
        }
        let mut states = Vec::with_capacity(state_count);
        for s in 0..state_count {
            let base = states_start + s * hit_size;
            let hits = read_u64_le(buf, base)?;
            let percent_frequency = *buf.get(base + 8)?;
            states.push((percent_frequency, hits));
        }
        entries.push(CorePerfDistEntry {
            processor_number,
            states,
        });
    }
    (!entries.is_empty()).then_some(entries)
}

/// Computes per-core performance ratios from two `NtQuerySystemInformation(100)` snapshots.
/// Supports APERF/MPERF (`pct == 0` nominal, `pct == 255` actual) and discrete P-state histograms (`1..=254`).
pub(crate) fn compute_perf_dist_ratios(
    prev: &[CorePerfDistEntry],
    curr: &[CorePerfDistEntry],
) -> Vec<(u32, f64)> {
    let mut ratios = Vec::with_capacity(curr.len());
    for (idx, c) in curr.iter().enumerate() {
        let Some(p) = prev
            .get(idx)
            .filter(|entry| entry.processor_number == c.processor_number)
            .or_else(|| {
                prev.iter()
                    .find(|entry| entry.processor_number == c.processor_number)
            })
        else {
            continue;
        };

        let find_state = |states: &[(u8, u64)], pct: u8| -> Option<u64> {
            states.iter().find(|&&(k, _)| k == pct).map(|&(_, v)| v)
        };

        if let (Some(c_nom), Some(c_act), Some(p_nom), Some(p_act)) = (
            find_state(&c.states, 0),
            find_state(&c.states, 255),
            find_state(&p.states, 0),
            find_state(&p.states, 255),
        ) {
            let d_nom = c_nom.wrapping_sub(p_nom);
            let d_act = c_act.wrapping_sub(p_act);
            if d_nom > 0 && d_act > 0 {
                let ratio = (d_act as f64 / d_nom as f64).clamp(0.05, 5.0);
                if ratio.is_finite() {
                    ratios.push((c.processor_number, ratio));
                }
            }
            continue;
        }

        let mut weighted_sum = 0.0_f64;
        let mut total_hits = 0.0_f64;
        for &(pct, c_hits) in &c.states {
            if !(1..=254).contains(&pct) {
                continue;
            }
            let p_hits = find_state(&p.states, pct).unwrap_or(0);
            let d_hits = c_hits.wrapping_sub(p_hits);
            if d_hits > 0 {
                weighted_sum += (d_hits as f64) * f64::from(pct);
                total_hits += d_hits as f64;
            }
        }
        if total_hits > 0.0 {
            let ratio = (weighted_sum / (total_hits * 100.0)).clamp(0.05, 5.0);
            if ratio.is_finite() {
                ratios.push((c.processor_number, ratio));
            }
        }
    }
    ratios
}

pub(crate) fn compute_perf_dist_clocks(
    ratios_by_cpu: &[(u32, f64)],
    nominal_mhz_by_cpu: &[(u32, u32)],
    busy_ratios: Option<&[f64]>,
) -> Option<CpuClockSample> {
    if ratios_by_cpu.is_empty() || nominal_mhz_by_cpu.is_empty() {
        return None;
    }

    let mut clock_sum = 0.0_f64;
    let mut clock_count = 0usize;
    let mut max_clock = 0.0_f64;
    let mut eff_sum = 0.0_f64;
    let mut eff_count = 0usize;

    for (idx, &(cpu_num, max_mhz)) in nominal_mhz_by_cpu.iter().enumerate() {
        if max_mhz == 0 {
            continue;
        }
        let perf_ratio = ratios_by_cpu
            .iter()
            .find(|&&(n, _)| n == cpu_num)
            .map(|&(_, r)| r);

        let busy_ratio = busy_ratios.and_then(|r| {
            let ci = cpu_num as usize;
            if ci < r.len() {
                Some(r[ci])
            } else {
                r.get(idx).copied()
            }
        });

        if let Some(ratio) = perf_ratio {
            let core_clock = f64::from(max_mhz) * ratio;
            if core_clock.is_finite() && core_clock > 0.0 {
                clock_sum += core_clock;
                clock_count += 1;
                if core_clock > max_clock {
                    max_clock = core_clock;
                }
                if let Some(busy) = busy_ratio {
                    eff_sum += core_clock * busy.clamp(0.0, 1.0);
                    eff_count += 1;
                }
            }
        } else if busy_ratio.is_some() {
            eff_count += 1;
        }
    }

    if clock_count == 0 || max_clock <= 0.0 {
        return None;
    }
    let mean_mhz = clock_sum / clock_count as f64;
    let effective_mhz = (eff_count > 0).then(|| (eff_sum / eff_count as f64).clamp(0.0, max_clock));
    Some(CpuClockSample {
        mean_mhz,
        max_core_mhz: max_clock,
        effective_mhz,
    })
}

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows::Win32::System::LibraryLoader::{
        GetModuleHandleW, GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };
    use windows::Win32::System::SystemInformation::{
        GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
    };
    use windows::Win32::System::Threading::{
        GetActiveProcessorCount, GetActiveProcessorGroupCount,
    };

    const ALL_PROCESSOR_GROUPS: u16 = 0xFFFF;
    const SINGLE_GROUP_MAX_LOGICAL_CPUS: usize = 64;

    // ntddk / winternl constants
    const SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION_CLASS: u32 = 8;
    const SYSTEM_PROCESSOR_PERFORMANCE_DISTRIBUTION_CLASS: u32 = 100;
    const PROCESSOR_POWER_INFORMATION_LEVEL: i32 = 11;
    const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
    const STATUS_BUFFER_TOO_SMALL: i32 = 0xC000_0023u32 as i32;

    const COLD_START_SLEEP: Duration = Duration::from_millis(15);
    const STALE_SNAPSHOT_AGE: Duration = Duration::from_secs(15);
    const PDH_UNAVAILABLE_COOLDOWN: Duration = Duration::from_secs(60);

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;
    const PDH_CSTATUS_VALID_DATA: u32 = 0;
    const PDH_CSTATUS_NEW_DATA: u32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    #[allow(dead_code)]
    struct SystemProcessorPerformanceInformation {
        idle_time: i64,
        kernel_time: i64,
        user_time: i64,
        dpc_time: i64,
        interrupt_time: i64,
        interrupt_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    #[allow(dead_code)]
    struct ProcessorPowerInformation {
        number: u32,
        max_mhz: u32,
        current_mhz: u32,
        mhz_limit: u32,
        max_idle_state: u32,
        current_idle_state: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    union PdhFmtCounterValueUnion {
        long_value: i32,
        double_value: f64,
        large_value: i64,
        ptr_value: *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PdhFmtCounterValue {
        c_status: u32,
        value: PdhFmtCounterValueUnion,
    }

    impl Default for PdhFmtCounterValue {
        fn default() -> Self {
            // SAFETY: All-zero representation is valid for this C union struct.
            unsafe { std::mem::zeroed() }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PdhFmtCounterValueItemW {
        sz_name: *mut u16,
        fmt_value: PdhFmtCounterValue,
    }

    type NtQuerySystemInformationFn = unsafe extern "system" fn(
        system_information_class: u32,
        system_information: *mut c_void,
        system_information_length: u32,
        return_length: *mut u32,
    ) -> i32;

    type CallNtPowerInformationFn = unsafe extern "system" fn(
        information_level: i32,
        input_buffer: *const c_void,
        input_buffer_length: u32,
        output_buffer: *mut c_void,
        output_buffer_length: u32,
    ) -> i32;

    type PdhOpenQueryWFn = unsafe extern "system" fn(
        sz_data_source: *const u16,
        dw_user_data: usize,
        ph_query: *mut isize,
    ) -> u32;
    type PdhAddCounterWFn = unsafe extern "system" fn(
        h_query: isize,
        sz_full_counter_path: *const u16,
        dw_user_data: usize,
        ph_counter: *mut isize,
    ) -> u32;
    type PdhCollectQueryDataFn = unsafe extern "system" fn(h_query: isize) -> u32;
    type PdhGetFormattedCounterValueFn = unsafe extern "system" fn(
        h_counter: isize,
        dw_format: u32,
        lpdw_type: *mut u32,
        p_value: *mut PdhFmtCounterValue,
    ) -> u32;
    type PdhGetFormattedCounterArrayWFn = unsafe extern "system" fn(
        h_counter: isize,
        dw_format: u32,
        lpdw_buffer_size: *mut u32,
        lpdw_item_count: *mut u32,
        item_buffer: *mut PdhFmtCounterValueItemW,
    ) -> u32;
    type PdhCloseQueryFn = unsafe extern "system" fn(h_query: isize) -> u32;

    struct CpuPerfState {
        captured_at: Instant,
        prev_samples: Vec<SystemProcessorPerformanceInformation>,
        scratch: Vec<SystemProcessorPerformanceInformation>,
    }

    struct PerfDistState {
        captured_at: Instant,
        prev_entries: Vec<CorePerfDistEntry>,
        scratch: Vec<u8>,
    }

    struct PowrprofHandle {
        module: HMODULE,
        call_nt_power_information: CallNtPowerInformationFn,
        scratch: Vec<ProcessorPowerInformation>,
    }

    // SAFETY: `module` and function pointer are read-only once loaded and freed under a Mutex.
    unsafe impl Send for PowrprofHandle {}

    impl Drop for PowrprofHandle {
        fn drop(&mut self) {
            if !self.module.is_invalid() {
                // SAFETY: `module` is owned by this handle and freed once on drop.
                unsafe {
                    let _ = FreeLibrary(self.module);
                }
            }
        }
    }

    struct PdhCpuClockQuery {
        module: HMODULE,
        query: isize,
        freq_counter: isize,
        perf_counter: isize,
        util_counter: Option<isize>,
        collect: PdhCollectQueryDataFn,
        get_array: PdhGetFormattedCounterArrayWFn,
        close_query: PdhCloseQueryFn,
        primed: bool,
        scratch_words: Vec<u64>,
    }

    // SAFETY: Access to the PDH query handle and module is serialized under a Mutex.
    unsafe impl Send for PdhCpuClockQuery {}

    impl Drop for PdhCpuClockQuery {
        fn drop(&mut self) {
            if self.query != 0 {
                // SAFETY: `query` is valid and owned by this struct.
                unsafe {
                    let _ = (self.close_query)(self.query);
                }
                self.query = 0;
            }
            if !self.module.is_invalid() {
                // SAFETY: `module` is owned by this struct and freed once on drop.
                unsafe {
                    let _ = FreeLibrary(self.module);
                }
            }
        }
    }

    enum PdhCpuClockCache {
        Uninitialized,
        Unavailable(Instant),
        Ready(PdhCpuClockQuery),
    }

    struct PdhIoQuery {
        module: HMODULE,
        query: isize,
        counter: isize,
        collect: PdhCollectQueryDataFn,
        get_formatted: PdhGetFormattedCounterValueFn,
        close_query: PdhCloseQueryFn,
        primed: bool,
    }

    // SAFETY: Access to the PDH query handle and module is serialized under a Mutex.
    unsafe impl Send for PdhIoQuery {}

    impl Drop for PdhIoQuery {
        fn drop(&mut self) {
            if self.query != 0 {
                // SAFETY: `query` is valid and owned by this struct.
                unsafe {
                    let _ = (self.close_query)(self.query);
                }
                self.query = 0;
                self.counter = 0;
            }
            if !self.module.is_invalid() {
                // SAFETY: `module` is owned by this struct and freed once on drop.
                unsafe {
                    let _ = FreeLibrary(self.module);
                }
            }
        }
    }

    type NominalMhzList = Vec<(u32, u32)>;

    static LOGICAL_CPU_COUNT: OnceLock<usize> = OnceLock::new();
    static PROCESSOR_GROUP_COUNT: OnceLock<usize> = OnceLock::new();
    static NT_QUERY_SYSTEM_INFO: OnceLock<Option<NtQuerySystemInformationFn>> = OnceLock::new();
    static CPU_PERF_STATE: OnceLock<Mutex<Option<CpuPerfState>>> = OnceLock::new();
    static PERF_DIST_STATE: OnceLock<Mutex<Option<PerfDistState>>> = OnceLock::new();
    static NOMINAL_MHZ_CACHE: OnceLock<Mutex<Option<NominalMhzList>>> = OnceLock::new();
    static POWRPROF_HANDLE: OnceLock<Mutex<Option<PowrprofHandle>>> = OnceLock::new();
    static PDH_CPU_CLOCK_STATE: OnceLock<Mutex<PdhCpuClockCache>> = OnceLock::new();
    static PDH_IO_STATE: OnceLock<Mutex<Option<PdhIoQuery>>> = OnceLock::new();

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn load_proc<T: Copy>(module: HMODULE, symbol: &[u8]) -> Option<T> {
        let proc = GetProcAddress(module, PCSTR::from_raw(symbol.as_ptr()))?;
        Some(std::mem::transmute_copy(&proc))
    }

    fn logical_cpu_count() -> usize {
        *LOGICAL_CPU_COUNT.get_or_init(|| {
            // SAFETY: Standard Win32 query.
            let active = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
            if active > 0 {
                return active as usize;
            }
            let mut info = SYSTEM_INFO::default();
            // SAFETY: `info` is valid stack storage.
            unsafe { GetSystemInfo(&mut info) };
            info.dwNumberOfProcessors.max(1) as usize
        })
    }

    fn processor_group_count() -> usize {
        // SAFETY: Standard Win32 query.
        *PROCESSOR_GROUP_COUNT
            .get_or_init(|| unsafe { GetActiveProcessorGroupCount() }.max(1) as usize)
    }

    fn nt_query_system_information_fn() -> Option<NtQuerySystemInformationFn> {
        *NT_QUERY_SYSTEM_INFO.get_or_init(|| {
            let name = to_wide("ntdll.dll");
            // SAFETY: `ntdll.dll` is always loaded in every Windows process.
            let module = unsafe { GetModuleHandleW(PCWSTR(name.as_ptr())) }.ok()?;
            // SAFETY: Signature matches `NtQuerySystemInformation`.
            unsafe {
                load_proc::<NtQuerySystemInformationFn>(module, b"NtQuerySystemInformation\0")
            }
        })
    }

    fn query_processor_performance_into(
        buf: &mut Vec<SystemProcessorPerformanceInformation>,
    ) -> bool {
        let Some(func) = nt_query_system_information_fn() else {
            return false;
        };
        let elem_size = size_of::<SystemProcessorPerformanceInformation>();
        let mut count = buf.len().max(logical_cpu_count());

        for _ in 0..4 {
            buf.resize(count, SystemProcessorPerformanceInformation::default());
            let Ok(byte_len) = u32::try_from(buf.len().saturating_mul(elem_size)) else {
                return false;
            };
            let mut ret_len = 0u32;
            // SAFETY: `buf` has `byte_len` writable bytes matching the struct alignment.
            let status = unsafe {
                func(
                    SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION_CLASS,
                    buf.as_mut_ptr().cast(),
                    byte_len,
                    &mut ret_len,
                )
            };
            if status >= 0 {
                let returned_count = (ret_len as usize / elem_size).min(buf.len());
                if returned_count == 0 {
                    return false;
                }
                buf.truncate(returned_count);
                return true;
            }
            if status == STATUS_INFO_LENGTH_MISMATCH {
                let needed = (ret_len as usize)
                    .div_ceil(elem_size)
                    .max(count.saturating_mul(2));
                if needed > count && needed <= 2048 {
                    count = needed;
                    continue;
                }
            }
            return false;
        }
        false
    }

    fn compute_busy_ratios(
        prev: &[SystemProcessorPerformanceInformation],
        curr: &[SystemProcessorPerformanceInformation],
    ) -> Vec<f64> {
        let n = prev.len().min(curr.len());
        let mut ratios = Vec::with_capacity(n);
        for i in 0..n {
            let d_idle = curr[i].idle_time.saturating_sub(prev[i].idle_time);
            let d_kernel = curr[i].kernel_time.saturating_sub(prev[i].kernel_time);
            let d_user = curr[i].user_time.saturating_sub(prev[i].user_time);
            let kernel_busy = d_kernel.saturating_sub(d_idle).max(0) as f64;
            let user_busy = d_user.max(0) as f64;
            let busy = kernel_busy + user_busy;
            let total = (d_kernel.max(0).saturating_add(d_user.max(0))) as f64;
            let ratio = if total > 0.0 {
                (busy / total).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ratios.push(ratio);
        }
        ratios
    }

    fn sample_cpu_busy_ratios() -> Option<Vec<f64>> {
        let lock = CPU_PERF_STATE.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;

        let need_cold_sample = match guard.as_ref() {
            None => true,
            Some(prev) => prev.captured_at.elapsed() > STALE_SNAPSHOT_AGE,
        };

        if need_cold_sample {
            let mut first = Vec::with_capacity(logical_cpu_count());
            if !query_processor_performance_into(&mut first) {
                return None;
            }
            std::thread::sleep(COLD_START_SLEEP);
            let mut second = Vec::with_capacity(first.len());
            if !query_processor_performance_into(&mut second) {
                return None;
            }
            let ratios = compute_busy_ratios(&first, &second);
            *guard = Some(CpuPerfState {
                captured_at: Instant::now(),
                prev_samples: second,
                scratch: first,
            });
            return (!ratios.is_empty()).then_some(ratios);
        }

        let state = guard.as_mut()?;
        if !query_processor_performance_into(&mut state.scratch) {
            return None;
        }
        if state.scratch.len() != state.prev_samples.len() {
            std::mem::swap(&mut state.prev_samples, &mut state.scratch);
            std::thread::sleep(COLD_START_SLEEP);
            if !query_processor_performance_into(&mut state.scratch) {
                return None;
            }
            let ratios = compute_busy_ratios(&state.prev_samples, &state.scratch);
            std::mem::swap(&mut state.prev_samples, &mut state.scratch);
            state.captured_at = Instant::now();
            return (!ratios.is_empty()).then_some(ratios);
        }

        let mut ratios = compute_busy_ratios(&state.prev_samples, &state.scratch);
        let all_zero_delta = state
            .scratch
            .iter()
            .zip(state.prev_samples.iter())
            .all(|(c, p)| c.kernel_time == p.kernel_time && c.user_time == p.user_time);
        if all_zero_delta {
            std::mem::swap(&mut state.prev_samples, &mut state.scratch);
            std::thread::sleep(COLD_START_SLEEP);
            if !query_processor_performance_into(&mut state.scratch) {
                return None;
            }
            ratios = compute_busy_ratios(&state.prev_samples, &state.scratch);
        }
        std::mem::swap(&mut state.prev_samples, &mut state.scratch);
        state.captured_at = Instant::now();
        (!ratios.is_empty()).then_some(ratios)
    }

    fn open_pdh_cpu_clock_query() -> Option<PdhCpuClockQuery> {
        let dll = to_wide("pdh.dll");
        // SAFETY: Loads `pdh.dll` strictly from System32.
        let module =
            unsafe { LoadLibraryExW(PCWSTR(dll.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .ok()?;

        let fail_module = |module: HMODULE| -> Option<PdhCpuClockQuery> {
            unsafe {
                let _ = FreeLibrary(module);
            }
            None
        };

        // SAFETY: Function signatures match `pdh.h`.
        let Some(open_query) =
            (unsafe { load_proc::<PdhOpenQueryWFn>(module, b"PdhOpenQueryW\0") })
        else {
            return fail_module(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let add_counter = unsafe {
            load_proc::<PdhAddCounterWFn>(module, b"PdhAddEnglishCounterW\0")
                .or_else(|| load_proc::<PdhAddCounterWFn>(module, b"PdhAddCounterW\0"))
        };
        let Some(add_counter) = add_counter else {
            return fail_module(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(collect) =
            (unsafe { load_proc::<PdhCollectQueryDataFn>(module, b"PdhCollectQueryData\0") })
        else {
            return fail_module(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(get_array) = (unsafe {
            load_proc::<PdhGetFormattedCounterArrayWFn>(module, b"PdhGetFormattedCounterArrayW\0")
        }) else {
            return fail_module(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(close_query) =
            (unsafe { load_proc::<PdhCloseQueryFn>(module, b"PdhCloseQuery\0") })
        else {
            return fail_module(module);
        };

        let mut query = 0isize;
        // SAFETY: Valid PDH open call.
        if unsafe { open_query(std::ptr::null(), 0, &mut query) } != 0 || query == 0 {
            return fail_module(module);
        }

        let fail_query = |module: HMODULE, query: isize| -> Option<PdhCpuClockQuery> {
            unsafe {
                let _ = close_query(query);
                let _ = FreeLibrary(module);
            }
            None
        };

        let freq_path = to_wide(r"\Processor Information(*)\Processor Frequency");
        let mut freq_counter = 0isize;
        // SAFETY: `query` is open and `freq_path` is NUL-terminated UTF-16.
        if unsafe { add_counter(query, freq_path.as_ptr(), 0, &mut freq_counter) } != 0
            || freq_counter == 0
        {
            return fail_query(module, query);
        }

        let perf_path = to_wide(r"\Processor Information(*)\% Processor Performance");
        let mut perf_counter = 0isize;
        // SAFETY: `query` is open and `perf_path` is NUL-terminated UTF-16.
        if unsafe { add_counter(query, perf_path.as_ptr(), 0, &mut perf_counter) } != 0
            || perf_counter == 0
        {
            return fail_query(module, query);
        }

        let util_path = to_wide(r"\Processor Information(*)\% Processor Utility");
        let mut util_handle = 0isize;
        // SAFETY: `query` is open and `util_path` is NUL-terminated UTF-16.
        let util_counter = if unsafe { add_counter(query, util_path.as_ptr(), 0, &mut util_handle) }
            == 0
            && util_handle != 0
        {
            Some(util_handle)
        } else {
            None
        };

        let mut pdh = PdhCpuClockQuery {
            module,
            query,
            freq_counter,
            perf_counter,
            util_counter,
            collect,
            get_array,
            close_query,
            primed: false,
            scratch_words: Vec::with_capacity(512),
        };
        // SAFETY: `pdh.query` is valid.
        if unsafe { (pdh.collect)(pdh.query) } == 0 {
            pdh.primed = true;
        }
        Some(pdh)
    }

    fn read_pdh_counter_rows(
        get_array: PdhGetFormattedCounterArrayWFn,
        counter: isize,
        scratch_words: &mut Vec<u64>,
    ) -> Option<Vec<(String, f64)>> {
        let mut buffer_size = 0u32;
        let mut item_count = 0u32;
        // SAFETY: Null buffer probe requests required size.
        let probe = unsafe {
            get_array(
                counter,
                PDH_FMT_DOUBLE,
                &mut buffer_size,
                &mut item_count,
                std::ptr::null_mut(),
            )
        };
        if probe != PDH_MORE_DATA || buffer_size == 0 {
            return None;
        }

        for _ in 0..3 {
            let word_len = (buffer_size as usize).div_ceil(8).max(1);
            if scratch_words.len() < word_len {
                scratch_words.resize(word_len, 0);
            }
            let byte_capacity = word_len * 8;
            let mut actual_size = u32::try_from(byte_capacity).ok()?;
            let mut count = 0u32;

            // SAFETY: `scratch_words` is 8-byte aligned with `byte_capacity` writable bytes.
            let status = unsafe {
                get_array(
                    counter,
                    PDH_FMT_DOUBLE,
                    &mut actual_size,
                    &mut count,
                    scratch_words.as_mut_ptr().cast(),
                )
            };
            if status == PDH_MORE_DATA {
                buffer_size = actual_size.max(buffer_size.saturating_mul(2));
                continue;
            }
            if status != 0 {
                return None;
            }

            let item_bytes = size_of::<PdhFmtCounterValueItemW>();
            let max_items = byte_capacity / item_bytes;
            let count = (count as usize).min(max_items);
            if count == 0 {
                return None;
            }

            let buf_start = scratch_words.as_ptr() as usize;
            let buf_end = buf_start + byte_capacity;
            // SAFETY: PDH populated `count` items bounded by `max_items`.
            let items = unsafe {
                std::slice::from_raw_parts(
                    scratch_words.as_ptr() as *const PdhFmtCounterValueItemW,
                    count,
                )
            };

            let mut rows = Vec::with_capacity(count);
            for item in items {
                if item.fmt_value.c_status != PDH_CSTATUS_VALID_DATA
                    && item.fmt_value.c_status != PDH_CSTATUS_NEW_DATA
                {
                    continue;
                }
                // SAFETY: `PDH_FMT_DOUBLE` was requested and status is valid.
                let val = unsafe { item.fmt_value.value.double_value };
                if !val.is_finite() {
                    continue;
                }
                let ptr_addr = item.sz_name as usize;
                if item.sz_name.is_null() || ptr_addr < buf_start || ptr_addr >= buf_end {
                    continue;
                }
                let max_u16 = (buf_end - ptr_addr) / 2;
                // SAFETY: `sz_name` points inside `scratch_words` and `max_u16` stays in bounds.
                let wide = unsafe { std::slice::from_raw_parts(item.sz_name, max_u16) };
                let len = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
                rows.push((String::from_utf16_lossy(&wide[..len]), val));
            }
            return (!rows.is_empty()).then_some(rows);
        }
        None
    }

    pub(super) fn sample_pdh_cpu_clocks(busy_ratios: Option<&[f64]>) -> Option<CpuClockSample> {
        let lock = PDH_CPU_CLOCK_STATE.get_or_init(|| Mutex::new(PdhCpuClockCache::Uninitialized));
        let mut guard = lock.lock().ok()?;

        let should_open = match &*guard {
            PdhCpuClockCache::Uninitialized => true,
            PdhCpuClockCache::Unavailable(at) => at.elapsed() >= PDH_UNAVAILABLE_COOLDOWN,
            PdhCpuClockCache::Ready(_) => false,
        };
        if should_open {
            match open_pdh_cpu_clock_query() {
                Some(q) => *guard = PdhCpuClockCache::Ready(q),
                None => {
                    *guard = PdhCpuClockCache::Unavailable(Instant::now());
                    return None;
                }
            }
        }

        let PdhCpuClockCache::Ready(pdh) = &mut *guard else {
            return None;
        };

        if !pdh.primed {
            // SAFETY: `pdh.query` is valid.
            if unsafe { (pdh.collect)(pdh.query) } != 0 {
                return None;
            }
            pdh.primed = true;
            std::thread::sleep(COLD_START_SLEEP);
        }

        // SAFETY: `pdh.query` is valid.
        if unsafe { (pdh.collect)(pdh.query) } != 0 {
            return None;
        }

        let mut perf_rows =
            read_pdh_counter_rows(pdh.get_array, pdh.perf_counter, &mut pdh.scratch_words);
        if perf_rows.is_none() {
            std::thread::sleep(COLD_START_SLEEP);
            // SAFETY: `pdh.query` is valid.
            if unsafe { (pdh.collect)(pdh.query) } != 0 {
                return None;
            }
            perf_rows =
                read_pdh_counter_rows(pdh.get_array, pdh.perf_counter, &mut pdh.scratch_words);
        }
        let perf_rows = perf_rows?;
        let freq_rows =
            read_pdh_counter_rows(pdh.get_array, pdh.freq_counter, &mut pdh.scratch_words)?;
        let util_rows = pdh
            .util_counter
            .and_then(|c| read_pdh_counter_rows(pdh.get_array, c, &mut pdh.scratch_words))
            .unwrap_or_default();

        compute_pdh_clocks(&freq_rows, &perf_rows, &util_rows, busy_ratios)
    }

    fn query_perf_distribution_into(buf: &mut Vec<u8>) -> Option<Vec<CorePerfDistEntry>> {
        let func = nt_query_system_information_fn()?;
        let initial = (logical_cpu_count() * 96).max(4096);
        if buf.len() < initial {
            buf.resize(initial, 0);
        }

        for _ in 0..4 {
            let byte_len = u32::try_from(buf.len()).ok()?;
            let mut ret_len = 0u32;
            // SAFETY: `buf` has `byte_len` writable bytes.
            let status = unsafe {
                func(
                    SYSTEM_PROCESSOR_PERFORMANCE_DISTRIBUTION_CLASS,
                    buf.as_mut_ptr().cast(),
                    byte_len,
                    &mut ret_len,
                )
            };
            if status >= 0 {
                let valid_len = if ret_len > 0 {
                    (ret_len as usize).min(buf.len())
                } else {
                    buf.len()
                };
                return parse_perf_distribution_bytes(&buf[..valid_len]);
            }
            if status == STATUS_INFO_LENGTH_MISMATCH || status == STATUS_BUFFER_TOO_SMALL {
                let needed = (ret_len as usize)
                    .saturating_add(4096)
                    .max(buf.len().saturating_mul(2));
                if needed > buf.len() && needed <= 8 * 1024 * 1024 {
                    buf.resize(needed, 0);
                    continue;
                }
            }
            return None;
        }
        None
    }

    pub(super) fn sample_perf_dist_cpu_clocks(
        nominal_mhz_by_cpu: &[(u32, u32)],
        busy_ratios: Option<&[f64]>,
    ) -> Option<CpuClockSample> {
        let lock = PERF_DIST_STATE.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;

        let need_cold = match guard.as_ref() {
            None => true,
            Some(prev) => prev.captured_at.elapsed() > STALE_SNAPSHOT_AGE,
        };

        if need_cold {
            let mut scratch = Vec::with_capacity((logical_cpu_count() * 96).max(4096));
            let first = query_perf_distribution_into(&mut scratch)?;
            std::thread::sleep(COLD_START_SLEEP);
            let second = query_perf_distribution_into(&mut scratch)?;
            let ratios = compute_perf_dist_ratios(&first, &second);
            *guard = Some(PerfDistState {
                captured_at: Instant::now(),
                prev_entries: second,
                scratch,
            });
            return compute_perf_dist_clocks(&ratios, nominal_mhz_by_cpu, busy_ratios);
        }

        let state = guard.as_mut()?;
        let curr = query_perf_distribution_into(&mut state.scratch)?;
        let mut ratios = compute_perf_dist_ratios(&state.prev_entries, &curr);
        if ratios.is_empty() {
            std::thread::sleep(COLD_START_SLEEP);
            let second = query_perf_distribution_into(&mut state.scratch)?;
            ratios = compute_perf_dist_ratios(&curr, &second);
            state.prev_entries = second;
        } else {
            state.prev_entries = curr;
        }
        state.captured_at = Instant::now();
        compute_perf_dist_clocks(&ratios, nominal_mhz_by_cpu, busy_ratios)
    }

    fn with_powrprof<T>(
        f: impl FnOnce(CallNtPowerInformationFn, &mut Vec<ProcessorPowerInformation>) -> Option<T>,
    ) -> Option<T> {
        let lock = POWRPROF_HANDLE.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if guard.is_none() {
            let dll = to_wide("powrprof.dll");
            // SAFETY: Loads `powrprof.dll` strictly from System32.
            let module =
                unsafe { LoadLibraryExW(PCWSTR(dll.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                    .ok()?;
            // SAFETY: Signature matches `CallNtPowerInformation`.
            let Some(call_fn) = (unsafe {
                load_proc::<CallNtPowerInformationFn>(module, b"CallNtPowerInformation\0")
            }) else {
                unsafe {
                    let _ = FreeLibrary(module);
                }
                return None;
            };
            *guard = Some(PowrprofHandle {
                module,
                call_nt_power_information: call_fn,
                scratch: Vec::with_capacity(logical_cpu_count()),
            });
        }
        let handle = guard.as_mut()?;
        f(handle.call_nt_power_information, &mut handle.scratch)
    }

    fn query_processor_power_info() -> Option<Vec<ProcessorPowerInformation>> {
        with_powrprof(|call_fn, buf| {
            let elem_size = size_of::<ProcessorPowerInformation>();
            let mut count = buf.len().max(logical_cpu_count());

            for _ in 0..4 {
                buf.clear();
                buf.resize(
                    count,
                    ProcessorPowerInformation {
                        number: u32::MAX,
                        ..Default::default()
                    },
                );
                let out_len = u32::try_from(buf.len().saturating_mul(elem_size)).ok()?;
                // SAFETY: `buf` has `out_len` writable bytes matching the struct alignment.
                let status = unsafe {
                    call_fn(
                        PROCESSOR_POWER_INFORMATION_LEVEL,
                        std::ptr::null(),
                        0,
                        buf.as_mut_ptr().cast(),
                        out_len,
                    )
                };
                if status >= 0 {
                    buf.retain(|entry| entry.number != u32::MAX && entry.max_mhz > 0);
                    return (!buf.is_empty()).then(|| buf.clone());
                }
                if status == STATUS_BUFFER_TOO_SMALL || status == STATUS_INFO_LENGTH_MISMATCH {
                    let next = count.saturating_mul(2);
                    if next <= 2048 {
                        count = next;
                        continue;
                    }
                }
                return None;
            }
            None
        })
    }

    fn cached_nominal_mhz_by_cpu() -> Option<Vec<(u32, u32)>> {
        let lock = NOMINAL_MHZ_CACHE.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = lock.lock() {
            if let Some(cached) = guard.as_ref() {
                return Some(cached.clone());
            }
        }
        let power_infos = query_processor_power_info()?;
        let nominal_by_cpu: Vec<(u32, u32)> =
            power_infos.iter().map(|p| (p.number, p.max_mhz)).collect();
        if nominal_by_cpu.is_empty() {
            return None;
        }
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(nominal_by_cpu.clone());
        }
        Some(nominal_by_cpu)
    }

    fn sample_cpu_clocks(busy_ratios: Option<&[f64]>) -> Option<CpuClockSample> {
        if logical_cpu_count() <= SINGLE_GROUP_MAX_LOGICAL_CPUS && processor_group_count() <= 1 {
            if let Some(nominal_by_cpu) = cached_nominal_mhz_by_cpu() {
                if let Some(sample) = sample_perf_dist_cpu_clocks(&nominal_by_cpu, busy_ratios) {
                    return Some(sample);
                }
            }
        }

        if let Some(sample) = sample_pdh_cpu_clocks(busy_ratios) {
            return Some(sample);
        }

        let power_infos = query_processor_power_info()?;
        let n = power_infos.len() as f64;
        let mean_mhz = power_infos
            .iter()
            .map(|p| p.current_mhz as f64)
            .sum::<f64>()
            / n;
        let max_core_mhz = power_infos
            .iter()
            .map(|p| p.current_mhz as f64)
            .fold(0.0_f64, f64::max);
        if !mean_mhz.is_finite() || mean_mhz <= 0.0 || max_core_mhz <= 0.0 {
            return None;
        }
        let effective_mhz = busy_ratios.and_then(|ratios| {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for (idx, info) in power_infos.iter().enumerate() {
                let core_idx = if (info.number as usize) < ratios.len() {
                    info.number as usize
                } else if idx < ratios.len() {
                    idx
                } else {
                    continue;
                };
                sum += info.current_mhz as f64 * ratios[core_idx];
                count += 1;
            }
            (count > 0).then(|| (sum / count as f64).clamp(0.0, max_core_mhz))
        });

        Some(CpuClockSample {
            mean_mhz,
            max_core_mhz,
            effective_mhz,
        })
    }

    fn open_pdh_io_query() -> Option<PdhIoQuery> {
        let dll = to_wide("pdh.dll");
        // SAFETY: Loads `pdh.dll` strictly from System32.
        let module =
            unsafe { LoadLibraryExW(PCWSTR(dll.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .ok()?;

        let free_and_fail = |module: HMODULE| -> Option<PdhIoQuery> {
            unsafe {
                let _ = FreeLibrary(module);
            }
            None
        };

        // SAFETY: Function signatures match `pdh.h`.
        let Some(open_query) =
            (unsafe { load_proc::<PdhOpenQueryWFn>(module, b"PdhOpenQueryW\0") })
        else {
            return free_and_fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let add_counter = unsafe {
            load_proc::<PdhAddCounterWFn>(module, b"PdhAddEnglishCounterW\0")
                .or_else(|| load_proc::<PdhAddCounterWFn>(module, b"PdhAddCounterW\0"))
        };
        let Some(add_counter) = add_counter else {
            return free_and_fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(collect) =
            (unsafe { load_proc::<PdhCollectQueryDataFn>(module, b"PdhCollectQueryData\0") })
        else {
            return free_and_fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(get_formatted) = (unsafe {
            load_proc::<PdhGetFormattedCounterValueFn>(module, b"PdhGetFormattedCounterValue\0")
        }) else {
            return free_and_fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(close_query) =
            (unsafe { load_proc::<PdhCloseQueryFn>(module, b"PdhCloseQuery\0") })
        else {
            return free_and_fail(module);
        };

        let mut query = 0isize;
        // SAFETY: Valid PDH open call.
        if unsafe { open_query(std::ptr::null(), 0, &mut query) } != 0 || query == 0 {
            return free_and_fail(module);
        }

        let path = to_wide(r"\Process(_Total)\IO Data Bytes/sec");
        let mut counter = 0isize;
        // SAFETY: `query` is open and `path` is NUL-terminated UTF-16.
        if unsafe { add_counter(query, path.as_ptr(), 0, &mut counter) } != 0 || counter == 0 {
            unsafe {
                let _ = close_query(query);
                let _ = FreeLibrary(module);
            }
            return None;
        }

        let mut pdh = PdhIoQuery {
            module,
            query,
            counter,
            collect,
            get_formatted,
            close_query,
            primed: false,
        };
        // SAFETY: `pdh.query` is valid.
        if unsafe { (pdh.collect)(pdh.query) } == 0 {
            pdh.primed = true;
        }
        Some(pdh)
    }

    fn query_cpu_io_mb_per_sec() -> Option<f64> {
        let lock = PDH_IO_STATE.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if guard.is_none() {
            *guard = open_pdh_io_query();
        }
        let pdh = guard.as_mut()?;

        if !pdh.primed {
            // SAFETY: `pdh.query` is valid.
            if unsafe { (pdh.collect)(pdh.query) } != 0 {
                return None;
            }
            pdh.primed = true;
            std::thread::sleep(COLD_START_SLEEP);
        }

        // SAFETY: `pdh.query` is valid.
        if unsafe { (pdh.collect)(pdh.query) } != 0 {
            return None;
        }

        let mut val = PdhFmtCounterValue::default();
        // SAFETY: `pdh.counter` is valid and `val` is writable stack storage.
        let status = unsafe {
            (pdh.get_formatted)(pdh.counter, PDH_FMT_DOUBLE, std::ptr::null_mut(), &mut val)
        };
        if status != 0 {
            std::thread::sleep(COLD_START_SLEEP);
            // SAFETY: `pdh.query` is valid.
            if unsafe { (pdh.collect)(pdh.query) } != 0 {
                return None;
            }
            val = PdhFmtCounterValue::default();
            // SAFETY: `pdh.counter` is valid and `val` is writable stack storage.
            if unsafe {
                (pdh.get_formatted)(pdh.counter, PDH_FMT_DOUBLE, std::ptr::null_mut(), &mut val)
            } != 0
            {
                return None;
            }
        }

        if val.c_status != PDH_CSTATUS_VALID_DATA && val.c_status != PDH_CSTATUS_NEW_DATA {
            return None;
        }

        // SAFETY: `PDH_FMT_DOUBLE` was requested and status is valid.
        let bytes_per_sec = unsafe { val.value.double_value };
        if !bytes_per_sec.is_finite() || bytes_per_sec < 0.0 {
            return None;
        }
        Some(bytes_per_sec / (1024.0 * 1024.0))
    }

    fn collect_ram(required_only: Option<&[String]>, out: &mut Vec<SensorReading>) {
        if !is_needed(
            required_only,
            &["ram.usage", "ram.available", "ram.used", "ram.total"],
        ) {
            return;
        }

        let mut mem = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: `mem.dwLength` is initialized to the struct size.
        if unsafe { GlobalMemoryStatusEx(&mut mem) }.is_err() || mem.ullTotalPhys == 0 {
            return;
        }

        let total_bytes = mem.ullTotalPhys;
        let avail_bytes = mem.ullAvailPhys.min(total_bytes);
        let used_bytes = total_bytes.saturating_sub(avail_bytes);

        let usage_pct = (used_bytes as f64 / total_bytes as f64 * 100.0).clamp(0.0, 100.0);
        let available_gb = avail_bytes as f64 / 1_073_741_824.0;
        let used_mb = used_bytes as f64 / (1024.0 * 1024.0);
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);

        if is_id_needed(required_only, "ram.usage") {
            out.push(make_reading(
                "ram.usage",
                "RAM Usage",
                SensorCategory::Ram,
                "System Memory",
                "Load",
                Some(usage_pct),
                "%",
                "Memory",
                "os",
            ));
        }
        if is_id_needed(required_only, "ram.available") {
            out.push(make_reading(
                "ram.available",
                "RAM Available",
                SensorCategory::Ram,
                "System Memory",
                "Data",
                Some(available_gb),
                "GB",
                "Memory",
                "os",
            ));
        }
        if is_id_needed(required_only, "ram.used") {
            out.push(make_reading(
                "ram.used",
                "RAM Used",
                SensorCategory::Ram,
                "System Memory",
                "Data",
                Some(used_mb),
                "MB",
                "Memory",
                "os",
            ));
        }
        if is_id_needed(required_only, "ram.total") {
            out.push(make_reading(
                "ram.total",
                "RAM Total",
                SensorCategory::Ram,
                "System Memory",
                "Data",
                Some(total_mb),
                "MB",
                "Memory",
                "os",
            ));
        }
    }

    /// Collects CPU and RAM telemetry readings.
    pub fn collect(cpu_name: &str, required_only: Option<&[String]>) -> Vec<SensorReading> {
        let mut out = Vec::with_capacity(10);
        let hardware_name = if cpu_name.trim().is_empty() {
            "CPU"
        } else {
            cpu_name
        };

        collect_ram(required_only, &mut out);

        let needs_ratios = is_needed(
            required_only,
            &["cpu.usage", "cpu.max_thread_usage", "cpu.effective_clock"],
        );
        let busy_ratios = if needs_ratios {
            sample_cpu_busy_ratios()
        } else {
            None
        };

        if let Some(ratios) = &busy_ratios {
            if is_id_needed(required_only, "cpu.usage") {
                let mean = ratios.iter().sum::<f64>() / ratios.len() as f64 * 100.0;
                out.push(make_reading(
                    "cpu.usage",
                    "CPU Usage",
                    SensorCategory::Cpu,
                    hardware_name,
                    "Load",
                    Some(mean),
                    "%",
                    "CPU",
                    "os",
                ));
            }
            if is_id_needed(required_only, "cpu.max_thread_usage") {
                let max = ratios.iter().copied().fold(0.0_f64, f64::max) * 100.0;
                out.push(make_reading(
                    "cpu.max_thread_usage",
                    "CPU Max Thread Usage",
                    SensorCategory::Cpu,
                    hardware_name,
                    "Load",
                    Some(max),
                    "%",
                    "CPU",
                    "os",
                ));
            }
        }

        let needs_clocks = is_needed(
            required_only,
            &["cpu.clock", "cpu.clock_max_core", "cpu.effective_clock"],
        );
        if needs_clocks {
            if let Some(clocks) = sample_cpu_clocks(busy_ratios.as_deref()) {
                if is_id_needed(required_only, "cpu.clock") && clocks.mean_mhz > 0.0 {
                    out.push(make_reading(
                        "cpu.clock",
                        "CPU Clock",
                        SensorCategory::Cpu,
                        hardware_name,
                        "Clock",
                        Some(clocks.mean_mhz),
                        "MHz",
                        "CPU",
                        "os",
                    ));
                }
                if is_id_needed(required_only, "cpu.clock_max_core") && clocks.max_core_mhz > 0.0 {
                    out.push(make_reading(
                        "cpu.clock_max_core",
                        "CPU Clock Max Core",
                        SensorCategory::Cpu,
                        hardware_name,
                        "Clock",
                        Some(clocks.max_core_mhz),
                        "MHz",
                        "CPU",
                        "os",
                    ));
                }
                if is_id_needed(required_only, "cpu.effective_clock") {
                    if let Some(effective) = clocks.effective_mhz {
                        out.push(make_reading(
                            "cpu.effective_clock",
                            "CPU Effective Clock",
                            SensorCategory::Cpu,
                            hardware_name,
                            "Clock",
                            Some(effective),
                            "MHz",
                            "CPU",
                            "os",
                        ));
                    }
                }
            }
        }

        let wants_cpu_io = required_only.is_some_and(|ids| ids.iter().any(|id| id == "cpu.io"));
        if wants_cpu_io {
            if let Some(io_mb_s) = query_cpu_io_mb_per_sec() {
                out.push(make_reading(
                    "cpu.io",
                    "CPU IO",
                    SensorCategory::Cpu,
                    hardware_name,
                    "Throughput",
                    Some(io_mb_s),
                    "MB/s",
                    "CPU",
                    "os",
                ));
            }
        }

        out
    }

    /// Releases cached PDH, `powrprof`, and sampling state handles.
    pub fn shutdown() {
        if let Some(lock) = PDH_CPU_CLOCK_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = PdhCpuClockCache::Uninitialized;
            }
        }
        if let Some(lock) = PDH_IO_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = None;
            }
        }
        if let Some(lock) = NOMINAL_MHZ_CACHE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = None;
            }
        }
        if let Some(lock) = POWRPROF_HANDLE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = None;
            }
        }
        if let Some(lock) = PERF_DIST_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = None;
            }
        }
        if let Some(lock) = CPU_PERF_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = None;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_pdh_clock_loaded() -> bool {
        PDH_CPU_CLOCK_STATE
            .get()
            .and_then(|lock| lock.lock().ok())
            .is_some_and(|guard| matches!(*guard, PdhCpuClockCache::Ready(_)))
    }

    #[cfg(test)]
    pub(crate) fn host_logical_cpu_count() -> usize {
        logical_cpu_count()
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub fn collect(_cpu_name: &str, _required_only: Option<&[String]>) -> Vec<SensorReading> {
        Vec::new()
    }

    pub fn shutdown() {}
}

pub use imp::{collect, shutdown};
#[cfg(all(test, target_os = "windows"))]
pub(crate) use imp::{host_logical_cpu_count, is_pdh_clock_loaded};

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_perf_dist(cores: &[(u32, &[(u8, u64)])]) -> Vec<u8> {
        let proc_count = cores.len();
        let header_size = 4 + proc_count * 4;
        let mut buf = vec![0u8; header_size];
        buf[0..4].copy_from_slice(&(proc_count as u32).to_le_bytes());

        for (i, &(cpu_num, states)) in cores.iter().enumerate() {
            let offset = buf.len();
            buf[4 + i * 4..8 + i * 4].copy_from_slice(&(offset as u32).to_le_bytes());
            buf.extend_from_slice(&cpu_num.to_le_bytes());
            buf.extend_from_slice(&(states.len() as u32).to_le_bytes());
            for &(pct, hits) in states {
                buf.extend_from_slice(&hits.to_le_bytes());
                buf.push(pct);
                buf.extend_from_slice(&[0u8; 7]);
            }
        }
        buf
    }

    #[test]
    fn pdh_clocks_filter_aggregates_and_support_hybrid_p_e_cores_and_multi_group() {
        assert!(is_pdh_aggregate_instance("_Total"));
        assert!(is_pdh_aggregate_instance("0,_Total"));
        assert!(is_pdh_aggregate_instance("1,_Total"));
        assert!(!is_pdh_aggregate_instance("0,0"));
        assert!(!is_pdh_aggregate_instance("1,15"));

        let freq = vec![
            ("_Total".to_string(), 3000.0),
            ("0,_Total".to_string(), 3000.0),
            ("0,0".to_string(), 3400.0),
            ("0,1".to_string(), 2500.0),
            ("1,0".to_string(), 3400.0),
        ];
        let perf = vec![
            ("_Total".to_string(), 100.0),
            ("0,_Total".to_string(), 100.0),
            ("0,0".to_string(), 150.0),
            ("0,1".to_string(), 140.0),
            ("1,0".to_string(), 160.0),
        ];
        let util = vec![
            ("_Total".to_string(), 50.0),
            ("0,0".to_string(), 120.0),
            ("0,1".to_string(), 40.0),
            ("1,0".to_string(), 100.0),
        ];

        let sample = compute_pdh_clocks(&freq, &perf, &util, None).expect("pdh sample");
        let expected_mean = (5100.0 + 3500.0 + 5440.0) / 3.0;
        let expected_eff = (4080.0 + 1000.0 + 3400.0) / 3.0;
        assert!((sample.mean_mhz - expected_mean).abs() < 1e-6);
        assert!((sample.max_core_mhz - 5440.0).abs() < 1e-6);
        assert!((sample.effective_mhz.unwrap() - expected_eff).abs() < 1e-6);
    }

    #[test]
    fn perf_distribution_decodes_aperf_mperf_and_legacy_pstates() {
        let prev_buf = build_synthetic_perf_dist(&[
            (0, &[(0, 1_000_000), (255, 1_000_000)]),
            (1, &[(0, 2_000_000), (255, 2_000_000)]),
        ]);
        let curr_buf = build_synthetic_perf_dist(&[
            (0, &[(0, 2_000_000), (255, 2_350_000)]),
            (1, &[(0, 3_000_000), (255, 3_200_000)]),
        ]);
        let prev = parse_perf_distribution_bytes(&prev_buf).expect("parse prev");
        let curr = parse_perf_distribution_bytes(&curr_buf).expect("parse curr");
        let ratios = compute_perf_dist_ratios(&prev, &curr);
        assert_eq!(ratios.len(), 2);
        assert!((ratios[0].1 - 1.35).abs() < 1e-6);
        assert!((ratios[1].1 - 1.20).abs() < 1e-6);

        let clocks = compute_perf_dist_clocks(&ratios, &[(0, 3600), (1, 3600)], Some(&[0.5, 0.25]))
            .expect("perf dist clocks");
        assert!((clocks.mean_mhz - 4590.0).abs() < 1e-6);
        assert!((clocks.max_core_mhz - 4860.0).abs() < 1e-6);
        assert!(
            (clocks.effective_mhz.unwrap() - ((4860.0 * 0.5 + 4320.0 * 0.25) / 2.0)).abs() < 1e-6
        );

        let leg_prev = parse_perf_distribution_bytes(&build_synthetic_perf_dist(&[(
            0,
            &[(50, 100), (100, 100)],
        )]))
        .unwrap();
        let leg_curr = parse_perf_distribution_bytes(&build_synthetic_perf_dist(&[(
            0,
            &[(50, 125), (100, 175)],
        )]))
        .unwrap();
        let leg_ratios = compute_perf_dist_ratios(&leg_prev, &leg_curr);
        assert_eq!(leg_ratios.len(), 1);
        assert!((leg_ratios[0].1 - 0.875).abs() < 1e-6);

        assert!(parse_perf_distribution_bytes(&[0u8; 2]).is_none());
        assert!(parse_perf_distribution_bytes(&[1, 0, 0, 0, 255, 0, 0, 0]).is_none());
    }

    #[cfg(target_os = "windows")]
    #[test]
    #[ignore = "requires physical Windows host with Turbo Boost (> 3.6 GHz)"]
    fn live_host_cpu_clocks_report_real_turbo_above_base() {
        let _lock = crate::sensor_test_lock();
        shutdown();

        let worker = std::thread::spawn(|| {
            let mut acc = 1.0_f64;
            let until = std::time::Instant::now() + std::time::Duration::from_millis(250);
            while std::time::Instant::now() < until {
                for _ in 0..10_000 {
                    acc = (acc * 1.000_001).sin().abs() + 1.0;
                }
            }
            acc
        });

        let filter = vec![
            "cpu.clock".to_string(),
            "cpu.clock_max_core".to_string(),
            "cpu.effective_clock".to_string(),
            "cpu.usage".to_string(),
        ];
        let cold_readings = collect("Host CPU", Some(&filter));
        let find_in = |rows: &[SensorReading], id: &str| {
            rows.iter().find(|r| r.id == id).and_then(|r| r.value)
        };
        let cold_clk = find_in(&cold_readings, "cpu.clock").expect("cold cpu.clock");
        let cold_eff =
            find_in(&cold_readings, "cpu.effective_clock").expect("cold cpu.effective_clock");
        assert!(cold_clk > 100.0 && cold_eff >= 0.0);

        std::thread::sleep(std::time::Duration::from_millis(60));
        let readings = collect("Host CPU", Some(&filter));
        let _ = worker.join();

        let clk = find_in(&readings, "cpu.clock").expect("cpu.clock");
        let max_clk = find_in(&readings, "cpu.clock_max_core").expect("cpu.clock_max_core");
        let eff_clk = find_in(&readings, "cpu.effective_clock").expect("cpu.effective_clock");
        if imp::host_logical_cpu_count() <= 64 {
            assert!(!imp::is_pdh_clock_loaded());
        }
        assert!(clk > 3600.0 || max_clk > 3600.0);
        assert!(max_clk >= clk - 1.0);
        assert!(eff_clk >= 0.0 && eff_clk <= max_clk + 1.0);
    }
}
