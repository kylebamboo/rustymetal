use super::{NEVER_CANCEL, ProcessGroupChild, StderrDrain, unix};
use std::io::{self, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

#[test]
fn process_group_child_teardown() -> io::Result<()> {
    let script = r#"
        trap '' TERM
        /bin/sh -c 'trap "" TERM; kill -STOP $$; exec sleep 60' &
        dd if=/dev/zero bs=4096 count=256 >&2 2>/dev/null
        printf 'ready\n'
        wait
    "#;
    let mut child = ProcessGroupChild::spawn(&["/bin/sh".into(), "-c".into(), script.into()])?;
    let mut marker = [0; 6];
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut filled = 0;
    while filled < marker.len() {
        let n = child.read(&mut marker[filled..], deadline)?;
        if n == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        filled += n;
    }
    assert_eq!(&marker, b"ready\n");
    let start = Instant::now();
    let tail = child.shutdown()?;
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!(tail, vec![0; super::STDERR_CAPACITY]);

    let (mut reader, mut retained) = UnixStream::pair()?;
    reader.set_nonblocking(true)?;
    let mut drain = StderrDrain::start(move |buf, deadline, cancel| {
        unix::pipe_read(&mut reader, buf, deadline, cancel)
    })?;
    let start = Instant::now();
    drain.finish()?;
    assert!(start.elapsed() < Duration::from_millis(300));
    assert_eq!(
        retained.write(b"still open").err().map(|e| e.kind()),
        Some(ErrorKind::BrokenPipe)
    );

    let (mut reader, _writer) = UnixStream::pair()?;
    reader.set_nonblocking(true)?;
    let result = unix::pipe_read(
        &mut reader,
        &mut [0; 1],
        Instant::now() + Duration::from_millis(10),
        &NEVER_CANCEL,
    );
    assert_eq!(result.err().map(|e| e.kind()), Some(ErrorKind::TimedOut));
    Ok(())
}
