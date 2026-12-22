//! GPU engine utilization aggregation matching Windows Task Manager semantics.
//!
//! Windows reports `\GPU Engine(*)\Utilization Percentage` per `(pid, engine)`
//! instance (`pid_1234_luid_0x..._0x..._phys_0_eng_3_engtype_3D`). An engine's load
//! is the sum across processes; overall GPU load is the busiest engine.

use std::collections::HashMap;

fn engine_key(instance: &str) -> Option<&str> {
    let start = instance.find("luid_")?;
    let key = &instance[start..];
    key.contains("_eng_").then_some(key)
}

/// Returns the utilization of the busiest GPU engine clamped to `0.0..=100.0`.
pub fn aggregate_engine_load<'a>(rows: impl IntoIterator<Item = (&'a str, f64)>) -> Option<f64> {
    let mut engines: HashMap<&str, f64> = HashMap::new();
    for (instance, value) in rows {
        if !value.is_finite() {
            continue;
        }
        if let Some(key) = engine_key(instance) {
            *engines.entry(key).or_insert(0.0) += value.max(0.0);
        }
    }
    engines
        .into_values()
        .reduce(f64::max)
        .map(|load| load.min(100.0))
}

#[cfg(test)]
mod tests {
    use super::aggregate_engine_load;

    #[test]
    fn sums_processes_per_engine_and_keeps_busiest_engine() {
        let rows = [
            ("pid_1_luid_0x0_0xA_phys_0_eng_0_engtype_3D", 30.0),
            ("pid_2_luid_0x0_0xA_phys_0_eng_0_engtype_3D", 25.0),
            ("pid_1_luid_0x0_0xA_phys_0_eng_3_engtype_VideoDecode", 40.0),
            ("pid_3_luid_0x0_0xA_phys_0_eng_10_engtype_Copy", 0.0),
        ];
        assert_eq!(aggregate_engine_load(rows), Some(55.0));
    }

    #[test]
    fn many_idle_instances_do_not_dilute_the_load() {
        let mut rows = vec![("pid_9_luid_0x0_0xA_phys_0_eng_0_engtype_3D", 80.0)];
        rows.extend(std::iter::repeat_n(
            ("pid_8_luid_0x0_0xA_phys_0_eng_5_engtype_Copy", 0.0),
            400,
        ));
        assert_eq!(aggregate_engine_load(rows), Some(80.0));
    }

    #[test]
    fn clamps_and_ignores_malformed_rows() {
        let rows = [
            ("pid_1_luid_0x0_0xA_phys_0_eng_0_engtype_3D", 70.0),
            ("pid_2_luid_0x0_0xA_phys_0_eng_0_engtype_3D", 60.0),
            ("_Total", 99.0),
            ("pid_3_luid_0x0_0xB_phys_0_eng_0_engtype_3D", f64::NAN),
        ];
        assert_eq!(aggregate_engine_load(rows), Some(100.0));
        assert_eq!(aggregate_engine_load([("garbage", 5.0)]), None);
    }
}
