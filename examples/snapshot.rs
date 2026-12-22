use win_hw_sensors::{d3dkmt, shutdown, Snapshot};

fn main() {
    let (gpu_name, gpu_vendor) = d3dkmt::primary_gpu_hint().unwrap_or_default();
    let snap = Snapshot::collect("CPU", &gpu_name, &gpu_vendor, None);

    println!(
        "Collected {} readings ({} fan sensors)",
        snap.readings.len(),
        snap.fans.len()
    );
    for r in &snap.readings {
        match r.value {
            Some(v) => println!("  {:<30} {:>9.2} {:<5} [{}]", r.id, v, r.unit, r.source),
            None => println!("  {:<30} {:>9} {:<5} [{}]", r.id, "n/a", r.unit, r.source),
        }
    }
    for f in &snap.fans {
        println!(
            "  {:<30} {:>9.1} {:<5} ({})",
            f.id, f.value, f.unit, f.sensor_name
        );
    }

    shutdown();
}
