//! Native Win64 harness for the production process backend.

use super::{Handle, PlatformChild, own_handle, wait};
use crate::sys_process::ProcessGroupChild;
use std::io::{self, ErrorKind, Write};
use std::os::windows::io::AsRawHandle;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn IsProcessInJob(process: Handle, job: Handle, result: *mut i32) -> i32;
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
    fn GetProcessId(process: Handle) -> u32;
}

fn executable() -> io::Result<String> {
    std::env::current_exe()?
        .into_os_string()
        .into_string()
        .map_err(|_| ErrorKind::InvalidInput.into())
}

const PARENT: &str = "sys_process::windows::tests::fixture_parent";
const DESCENDANT: &str = "sys_process::windows::tests::fixture_descendant";

#[test]
fn windows_reward_job_native() -> io::Result<()> {
    let program = executable()?;
    let args = [
        "--exact".to_string(),
        PARENT.into(),
        "--ignored".into(),
        "--nocapture".into(),
    ];
    let mut process = None;
    let failed = PlatformChild::spawn_with_assignment(&program, &args, |_, suspended| {
        // SAFETY: suspended is an owned process handle and GetProcessId does not take ownership.
        let pid = unsafe { GetProcessId(suspended.as_raw_handle()) };
        // SAFETY: requesting a fresh synchronization handle for this suspended fixture.
        process = Some(own_handle(unsafe { OpenProcess(0x0010_0000, 0, pid) })?);
        Err(ErrorKind::PermissionDenied.into())
    });
    assert!(matches!(failed, Err(error) if error.kind() == ErrorKind::PermissionDenied));
    let process = process.ok_or_else(|| io::Error::other("fixture did not reach assignment"))?;
    assert!(wait(process.as_raw_handle(), Duration::ZERO)?);

    let mut argv = vec![program];
    argv.extend(args);
    let mut child = ProcessGroupChild::spawn(&argv)?;
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut stdout = String::new();
    let pid = loop {
        let mut bytes = [0; 256];
        let count = child.read(&mut bytes, deadline)?;
        if count == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        stdout.push_str(&String::from_utf8_lossy(&bytes[..count]));
        if let Some(pid) = stdout.rsplit_once('\n').and_then(|(complete, _)| {
            complete.lines().find_map(|line| {
                line.strip_prefix("job-descendant:")?
                    .trim()
                    .parse::<u32>()
                    .ok()
            })
        }) {
            break pid;
        }
    };
    // SAFETY: requesting a fresh synchronization handle for the child PID reported by our fixture.
    let descendant = own_handle(unsafe { OpenProcess(0x0010_0000, 0, pid) })?;
    assert!(!wait(descendant.as_raw_handle(), Duration::ZERO)?);
    assert!(!child.has_output()?);
    let error = child
        .read(&mut [0; 1], Instant::now() + Duration::from_millis(50))
        .err()
        .ok_or_else(|| io::Error::other("expected pending read deadline"))?;
    assert_eq!(error.kind(), ErrorKind::TimedOut);
    let error = child
        .write_all(
            &vec![0; 1024 * 1024],
            Instant::now() + Duration::from_millis(50),
        )
        .err()
        .ok_or_else(|| io::Error::other("expected pending write deadline"))?;
    assert_eq!(error.kind(), ErrorKind::TimedOut);
    child.shutdown()?;
    assert!(wait(descendant.as_raw_handle(), Duration::ZERO)?);
    Ok(())
}

#[test]
#[ignore = "subprocess fixture invoked by windows_reward_job_native"]
fn fixture_parent() -> io::Result<()> {
    let mut member = 0;
    // SAFETY: current-process pseudo-handle and writable BOOL result. A null job asks about any job.
    let inside =
        unsafe { IsProcessInJob(GetCurrentProcess(), core::ptr::null_mut(), &raw mut member) };
    assert_ne!(inside, 0);
    assert_ne!(member, 0);
    let mut descendant = Command::new(std::env::current_exe()?)
        .args(["--exact", DESCENDANT, "--ignored"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    println!("\njob-descendant:{}", descendant.id());
    io::stdout().flush()?;
    descendant.wait()?;
    Ok(())
}

#[test]
#[ignore = "subprocess fixture invoked by fixture_parent"]
fn fixture_descendant() {
    std::thread::sleep(Duration::from_secs(10));
}
