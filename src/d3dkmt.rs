//! Vendor-neutral DXGI, D3DKMT, and PDH GPU fallbacks.

use crate::{make_reading, SensorCategory, SensorReading};

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    use windows::core::{Interface, PCSTR, PCWSTR};
    use windows::Wdk::Graphics::Direct3D::{
        D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo, D3DKMT_ADAPTERTYPE,
        D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID, D3DKMT_QUERYADAPTERINFO,
        KMTQAITYPE_ADAPTERTYPE,
    };
    use windows::Win32::Foundation::{FreeLibrary, HMODULE, LUID};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter1, IDXGIAdapter3, IDXGIFactory1, DXGI_ADAPTER_DESC1,
        DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    };
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };

    const VENDOR_ID_NVIDIA: u32 = 0x10de;
    const VENDOR_ID_AMD: u32 = 0x1002;
    const VENDOR_ID_INTEL: u32 = 0x8086;

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;
    const PDH_CSTATUS_VALID_DATA: u32 = 0;
    const PDH_CSTATUS_NEW_DATA: u32 = 1;
    const COLD_START_SLEEP: Duration = Duration::from_millis(15);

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

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PdhFmtCounterValueItemW {
        sz_name: *mut u16,
        fmt_value: PdhFmtCounterValue,
    }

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
    type PdhGetFormattedCounterArrayWFn = unsafe extern "system" fn(
        h_counter: isize,
        dw_format: u32,
        lpdw_buffer_size: *mut u32,
        lpdw_item_count: *mut u32,
        item_buffer: *mut PdhFmtCounterValueItemW,
    ) -> u32;
    type PdhCloseQueryFn = unsafe extern "system" fn(h_query: isize) -> u32;

    struct PdhGpuQuery {
        module: HMODULE,
        query: isize,
        counter: isize,
        collect: PdhCollectQueryDataFn,
        get_array: PdhGetFormattedCounterArrayWFn,
        close_query: PdhCloseQueryFn,
        primed: bool,
    }

    // SAFETY: Access to the PDH handle and module is serialized under PDH_GPU_STATE.
    unsafe impl Send for PdhGpuQuery {}

    impl Drop for PdhGpuQuery {
        fn drop(&mut self) {
            if self.query != 0 {
                // SAFETY: `query` is valid and owned by this struct until closed.
                unsafe {
                    let _ = (self.close_query)(self.query);
                }
                self.query = 0;
                self.counter = 0;
            }
            if !self.module.is_invalid() {
                // SAFETY: `module` was loaded with LoadLibraryExW and is freed once on drop.
                unsafe {
                    let _ = FreeLibrary(self.module);
                }
            }
        }
    }

    static PDH_GPU_STATE: OnceLock<Mutex<Option<PdhGpuQuery>>> = OnceLock::new();

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn load_proc<T: Copy>(module: HMODULE, symbol: &[u8]) -> Option<T> {
        let proc = GetProcAddress(module, PCSTR::from_raw(symbol.as_ptr()))?;
        Some(std::mem::transmute_copy(&proc))
    }

    fn adapter_description(desc: &DXGI_ADAPTER_DESC1) -> String {
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        String::from_utf16_lossy(&desc.Description[..len])
    }

    fn vendor_name(vendor_id: u32) -> &'static str {
        match vendor_id {
            VENDOR_ID_NVIDIA => "NVIDIA",
            VENDOR_ID_AMD => "AMD",
            VENDOR_ID_INTEL => "Intel",
            _ => "GPU",
        }
    }

    fn expected_vendor_id(gpu_name: &str, gpu_vendor: &str) -> Option<u32> {
        let v = gpu_vendor.to_ascii_lowercase();
        let n = gpu_name.to_ascii_lowercase();
        if v.contains("nvidia") || n.contains("nvidia") || n.contains("geforce") {
            Some(VENDOR_ID_NVIDIA)
        } else if v.contains("amd") || n.contains("amd") || n.contains("radeon") {
            Some(VENDOR_ID_AMD)
        } else if v.contains("intel") || n.contains("intel") {
            Some(VENDOR_ID_INTEL)
        } else {
            None
        }
    }

    pub(super) fn adapter_type_is_hardware_render(bits: u32) -> bool {
        // D3DKMT_ADAPTERTYPE flags (d3dkmthk.h)
        const RENDER_SUPPORTED: u32 = 1 << 0;
        const SOFTWARE_DEVICE: u32 = 1 << 2;
        const INDIRECT_DISPLAY_DEVICE: u32 = 1 << 6;
        (bits & RENDER_SUPPORTED) != 0
            && (bits & SOFTWARE_DEVICE) == 0
            && (bits & INDIRECT_DISPLAY_DEVICE) == 0
    }

    fn is_hardware_render_luid(luid: LUID) -> bool {
        let mut open = D3DKMT_OPENADAPTERFROMLUID {
            AdapterLuid: luid,
            hAdapter: 0,
        };
        // SAFETY: `open` is initialized and valid for the duration of the call.
        if unsafe { D3DKMTOpenAdapterFromLuid(&mut open) }.0 < 0 {
            return true;
        }
        let mut adapter_type = D3DKMT_ADAPTERTYPE::default();
        let mut query = D3DKMT_QUERYADAPTERINFO {
            hAdapter: open.hAdapter,
            Type: KMTQAITYPE_ADAPTERTYPE,
            pPrivateDriverData: (&mut adapter_type as *mut D3DKMT_ADAPTERTYPE).cast(),
            PrivateDriverDataSize: std::mem::size_of::<D3DKMT_ADAPTERTYPE>() as u32,
        };
        // SAFETY: `query` points to a stack `D3DKMT_ADAPTERTYPE` of matching size.
        let status = unsafe { D3DKMTQueryAdapterInfo(&mut query) };
        // SAFETY: `open.hAdapter` was returned by `D3DKMTOpenAdapterFromLuid`.
        unsafe {
            let _ = D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER {
                hAdapter: open.hAdapter,
            });
        }
        if status.0 < 0 {
            return true;
        }
        // SAFETY: `Value` is the bitfield view of `D3DKMT_ADAPTERTYPE`.
        adapter_type_is_hardware_render(unsafe { adapter_type.Anonymous.Value })
    }

    fn enumerate_hardware_adapters() -> Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> {
        // SAFETY: Standard DXGI factory creation.
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
            return Vec::new();
        };
        let mut adapters = Vec::new();
        let mut index = 0u32;
        loop {
            // SAFETY: Valid COM call on live `factory`.
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            index += 1;
            // SAFETY: Valid COM call on live `adapter`.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            if !is_hardware_render_luid(desc.AdapterLuid) {
                continue;
            }
            adapters.push((adapter, desc));
        }
        adapters
    }

    /// Returns `(adapter_name, vendor_name)` for the primary hardware render GPU.
    pub fn primary_gpu_hint() -> Option<(String, String)> {
        enumerate_hardware_adapters()
            .into_iter()
            .max_by_key(|(_, desc)| desc.DedicatedVideoMemory)
            .map(|(_, desc)| {
                let name = adapter_description(&desc).trim().to_string();
                let vendor = vendor_name(desc.VendorId).to_string();
                (name, vendor)
            })
    }

    /// Returns local VRAM usage percentage for the matching hardware adapter.
    pub fn vram_usage_pct(gpu_name: &str, gpu_vendor: &str) -> Option<f64> {
        let mut adapters = enumerate_hardware_adapters();
        if adapters.is_empty() {
            return None;
        }

        let wanted_vendor = expected_vendor_id(gpu_name, gpu_vendor);
        let wanted_name = gpu_name.trim().to_ascii_lowercase();

        adapters.sort_by_key(|(_, desc)| {
            let desc_name = adapter_description(desc).to_ascii_lowercase();
            let name_match = !wanted_name.is_empty()
                && (desc_name.contains(&wanted_name) || wanted_name.contains(&desc_name));
            let vendor_match = wanted_vendor.is_some_and(|v| v == desc.VendorId);
            (name_match, vendor_match, desc.DedicatedVideoMemory)
        });

        for (adapter, desc) in adapters.into_iter().rev() {
            let Ok(adapter3) = adapter.cast::<IDXGIAdapter3>() else {
                continue;
            };
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: Valid COM call with stack `DXGI_QUERY_VIDEO_MEMORY_INFO`.
            if unsafe {
                adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            }
            .is_err()
            {
                continue;
            }
            let total = if info.Budget > 0 {
                info.Budget
            } else {
                desc.DedicatedVideoMemory as u64
            };
            if total > 0 {
                let pct = (info.CurrentUsage as f64 / total as f64 * 100.0).clamp(0.0, 100.0);
                if pct.is_finite() {
                    return Some(pct);
                }
            }
        }
        None
    }

    /// Returns `gpu.vram_usage` backed by DXGI local memory budget.
    pub fn vram_usage_reading(gpu_name: &str, gpu_vendor: &str) -> Option<SensorReading> {
        let pct = vram_usage_pct(gpu_name, gpu_vendor)?;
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
        Some(make_reading(
            "gpu.vram_usage",
            "GPU VRAM Usage",
            SensorCategory::Gpu,
            hardware_name,
            "Load",
            Some(pct),
            "%",
            vendor,
            "dxgi",
        ))
    }

    fn open_pdh_gpu_query() -> Option<PdhGpuQuery> {
        let dll = to_wide("pdh.dll");
        // SAFETY: Loads `pdh.dll` strictly from System32.
        let module =
            unsafe { LoadLibraryExW(PCWSTR(dll.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .ok()?;

        let fail = |module: HMODULE| -> Option<PdhGpuQuery> {
            // SAFETY: `module` is owned locally and released on failure.
            unsafe {
                let _ = FreeLibrary(module);
            }
            None
        };

        // SAFETY: Function signatures match `pdh.h`.
        let Some(open_query) =
            (unsafe { load_proc::<PdhOpenQueryWFn>(module, b"PdhOpenQueryW\0") })
        else {
            return fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let add_counter = unsafe {
            load_proc::<PdhAddCounterWFn>(module, b"PdhAddEnglishCounterW\0")
                .or_else(|| load_proc::<PdhAddCounterWFn>(module, b"PdhAddCounterW\0"))
        };
        let Some(add_counter) = add_counter else {
            return fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(collect) =
            (unsafe { load_proc::<PdhCollectQueryDataFn>(module, b"PdhCollectQueryData\0") })
        else {
            return fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(get_array) = (unsafe {
            load_proc::<PdhGetFormattedCounterArrayWFn>(module, b"PdhGetFormattedCounterArrayW\0")
        }) else {
            return fail(module);
        };
        // SAFETY: Function signatures match `pdh.h`.
        let Some(close_query) =
            (unsafe { load_proc::<PdhCloseQueryFn>(module, b"PdhCloseQuery\0") })
        else {
            return fail(module);
        };

        let mut query = 0isize;
        // SAFETY: Valid PDH open call.
        if unsafe { open_query(std::ptr::null(), 0, &mut query) } != 0 || query == 0 {
            return fail(module);
        }

        let path = to_wide(r"\GPU Engine(*)\Utilization Percentage");
        let mut counter = 0isize;
        // SAFETY: `query` is open and `path` is NUL-terminated UTF-16.
        if unsafe { add_counter(query, path.as_ptr(), 0, &mut counter) } != 0 || counter == 0 {
            unsafe {
                let _ = close_query(query);
                let _ = FreeLibrary(module);
            }
            return None;
        }

        let mut state = PdhGpuQuery {
            module,
            query,
            counter,
            collect,
            get_array,
            close_query,
            primed: false,
        };
        // SAFETY: `state.query` is valid.
        if unsafe { (state.collect)(state.query) } == 0 {
            state.primed = true;
        }
        Some(state)
    }

    fn read_gpu_engine_rows(pdh: &PdhGpuQuery) -> Option<Vec<(String, f64)>> {
        let mut buffer_size = 0u32;
        let mut item_count = 0u32;
        // SAFETY: Null buffer probe asks PDH for the required byte size.
        let probe = unsafe {
            (pdh.get_array)(
                pdh.counter,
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
            let mut buffer = vec![0u64; word_len];
            let byte_capacity = buffer.len() * 8;
            let mut actual_size = u32::try_from(byte_capacity).ok()?;
            let mut count = 0u32;

            // SAFETY: `buffer` is 8-byte aligned with `byte_capacity` writable bytes.
            let status = unsafe {
                (pdh.get_array)(
                    pdh.counter,
                    PDH_FMT_DOUBLE,
                    &mut actual_size,
                    &mut count,
                    buffer.as_mut_ptr().cast(),
                )
            };
            if status == PDH_MORE_DATA {
                buffer_size = actual_size.max(buffer_size.saturating_mul(2));
                continue;
            }
            if status != 0 {
                return None;
            }

            let item_bytes = std::mem::size_of::<PdhFmtCounterValueItemW>();
            let max_items = byte_capacity / item_bytes;
            let count = (count as usize).min(max_items);
            if count == 0 {
                return None;
            }

            let buf_start = buffer.as_ptr() as usize;
            let buf_end = buf_start + byte_capacity;
            // SAFETY: PDH populated `count` items within `buffer`, bounded by `max_items`.
            let items = unsafe {
                std::slice::from_raw_parts(buffer.as_ptr() as *const PdhFmtCounterValueItemW, count)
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
                // SAFETY: `sz_name` points inside `buffer` and `max_u16` stays before `buf_end`.
                let wide = unsafe { std::slice::from_raw_parts(item.sz_name, max_u16) };
                let len = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
                rows.push((String::from_utf16_lossy(&wide[..len]), val));
            }
            return (!rows.is_empty()).then_some(rows);
        }
        None
    }

    /// Queries overall GPU utilization via PDH `\GPU Engine(*)\Utilization Percentage`.
    pub fn fast_gpu_usage() -> Option<f64> {
        let lock = PDH_GPU_STATE.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if guard.is_none() {
            *guard = open_pdh_gpu_query();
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

        let rows = match read_gpu_engine_rows(pdh) {
            Some(rows) => rows,
            None => {
                std::thread::sleep(COLD_START_SLEEP);
                // SAFETY: `pdh.query` is valid.
                if unsafe { (pdh.collect)(pdh.query) } != 0 {
                    return None;
                }
                read_gpu_engine_rows(pdh)?
            }
        };

        crate::gpu_load::aggregate_engine_load(rows.iter().map(|(name, val)| (name.as_str(), *val)))
    }

    /// Closes cached PDH handles and unloads `pdh.dll`.
    pub fn shutdown() {
        if let Some(lock) = PDH_GPU_STATE.get() {
            if let Ok(mut guard) = lock.lock() {
                *guard = None;
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub fn primary_gpu_hint() -> Option<(String, String)> {
        None
    }

    pub fn vram_usage_pct(_gpu_name: &str, _gpu_vendor: &str) -> Option<f64> {
        None
    }

    pub fn vram_usage_reading(_gpu_name: &str, _gpu_vendor: &str) -> Option<SensorReading> {
        None
    }

    pub fn fast_gpu_usage() -> Option<f64> {
        None
    }

    pub fn shutdown() {}
}

pub use imp::{fast_gpu_usage, primary_gpu_hint, shutdown, vram_usage_pct, vram_usage_reading};

#[cfg(all(test, target_os = "windows"))]
mod tests {
    use super::imp::adapter_type_is_hardware_render;

    #[test]
    fn hardware_render_filter_skips_indirect_display_and_software_adapters() {
        assert!(adapter_type_is_hardware_render(0x231B)); // discrete GPU (Render=1, Display=1, IDD=0)
        assert!(!adapter_type_is_hardware_render(0x0342)); // indirect display (Render=0, IDD=1)
        assert!(!adapter_type_is_hardware_render(0x0041)); // Render=1 + IDD=1
        assert!(!adapter_type_is_hardware_render(0x0005)); // Render=1 + Software=1
    }
}
