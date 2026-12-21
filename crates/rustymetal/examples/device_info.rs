//! Print what rustymetal knows about this machine (GPU, limits, memory, buffer-pool cap).
#[allow(dead_code)]
fn main() -> rustymetal::Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> rustymetal::Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("usage: rustymetal device-info\nPrint Metal GPU name, buffer limits, working set, RAM, and buffer-pool cap.");
        return Ok(());
    }
    let info = rustymetal::device_info()?;
    println!("{info:#?}");
    Ok(())
}
