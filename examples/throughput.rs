//! Measure hashing and F16 validation in memory, without filesystem I/O.
use std::io::{self, Read};
use std::time::Instant;

const MIB: u64 = 1 << 20;

fn main() -> io::Result<()> {
    println!("Synthetic F16 stream, median of three scans, no disk I/O");
    for size in [4, 64, 256] {
        let payload = size * MIB;
        let header = format!(
            r#"{{"weights":{{"dtype":"F16","shape":[{}],"data_offsets":[0,{payload}]}}}}"#,
            payload / 2
        );
        let prefix = (header.len() as u64).to_le_bytes();
        let len = 8 + header.len() as u64 + payload;
        let mut timings = [0.0; 3];
        for elapsed in &mut timings {
            let input = prefix
                .as_slice()
                .chain(header.as_bytes())
                .chain(io::repeat(0).take(payload));
            let start = Instant::now();
            let result = weightgate::scan(input, len, payload)?;
            std::hint::black_box(&result);
            *elapsed = start.elapsed().as_secs_f64();
            assert_eq!(result.payload_bytes, payload);
        }
        timings.sort_by(f64::total_cmp);
        println!(
            "{size:>3} MiB  {:>8.2} ms  {:>7.1} MiB/s",
            timings[1] * 1000.0,
            size as f64 / timings[1]
        );
    }
    Ok(())
}
