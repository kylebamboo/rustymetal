use super::*;

#[allow(clippy::expect_used)]
mod poller_tests {
    use super::Poller;
    use std::net::{TcpListener, TcpStream};
    use std::os::fd::AsRawFd;

    #[test]
    fn kqueue_poller_detects_peer_disconnect_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");

        let poller = Poller::new().expect("kqueue");
        poller.register_read(server.as_raw_fd(), 42).expect("register");

        let mut events = Vec::new();
        assert_eq!(poller.poll(&mut events, Some(5)).expect("poll idle"), 0);

        drop(client);
        let n = poller.poll(&mut events, Some(200)).expect("poll eof");
        assert_eq!(n, 1);
        assert_eq!(events[0].token, 42);
        assert!(events[0].eof, "expected EV_EOF on peer disconnect");
        poller.deregister_read(server.as_raw_fd());
    }

    #[test]
    fn register_tcp_read_detects_peer_disconnect_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");

        let poller = Poller::new().expect("poller");
        let handle = poller.register_tcp_read(&server, 99).expect("register_tcp_read");

        let mut events = Vec::new();
        assert_eq!(poller.poll(&mut events, Some(5)).expect("poll idle"), 0);

        drop(client);
        let n = poller.poll(&mut events, Some(200)).expect("poll eof");
        assert_eq!(n, 1);
        assert_eq!(events[0].token, 99);
        assert!(events[0].eof, "expected eof on peer disconnect");
        poller.deregister_read(handle);
    }
}

mod interrupt_tests {
    use super::*;

    #[test]
    fn interrupt_handler_records_the_signal_and_keeps_inherited_ignores() {
        // an ignored SIGTERM (as under nohup) stays ignored; SIGINT gets the handler
        // SAFETY: plain disposition changes of this test process.
        unsafe {
            signal(SIGTERM, SIG_IGN);
            signal(SIGINT, SIG_DFL);
        }
        install_interrupt_handler();
        assert_eq!(disposition(SIGTERM), Some(SIG_IGN));
        assert_eq!(disposition(SIGINT), Some(on_interrupt as extern "C" fn(c_int) as usize));
        // the handler (called directly: no signal is sent) records which signal arrived and
        // restores the default actions
        clear_interrupt();
        on_interrupt(SIGINT);
        assert!(interrupt_requested());
        assert_eq!(interrupt_signal(), Some(SIGINT));
        assert_eq!(disposition(SIGINT), Some(SIG_DFL));
        assert_eq!(disposition(SIGTERM), Some(SIG_IGN), "an inherited ignore was reset by the other signal");
        clear_interrupt();
        assert!(!interrupt_requested() && interrupt_signal().is_none());
        request_interrupt();
        assert!(interrupt_requested() && interrupt_signal().is_none());
        // a programmatic clear removes a programmatic request only, never a recorded signal; and a
        // programmatic request never replaces one
        assert!(clear_programmatic_interrupt() && !interrupt_requested());
        assert!(!clear_programmatic_interrupt(), "nothing left to clear");
        on_interrupt(SIGTERM);
        request_interrupt();
        assert!(!clear_programmatic_interrupt());
        assert_eq!(interrupt_signal(), Some(SIGTERM));
        clear_interrupt();
        // SAFETY: restore the default action.
        unsafe { signal(SIGTERM, SIG_DFL) };
    }
}

#[allow(clippy::unwrap_used, clippy::expect_used)]
mod transport_probe_tests {
    use super::*;

    #[test]
    fn ram_backed_magic_and_macos_probes_are_well_formed() {
        assert_eq!(TMPFS_MAGIC, 0x0102_1994);
        assert_eq!(RAMFS_MAGIC, 0x8584_58f6);
        assert!(is_ram_backed_magic(TMPFS_MAGIC));
        assert!(is_ram_backed_magic(RAMFS_MAGIC));
        assert!(!is_ram_backed_magic(0));
        assert!(!is_ram_backed_magic(0xEF53));

        let p = crate::tmp_path::TmpPath::new("rustymetal-sys-tmpfs", "probe.bin");
        std::fs::write(&p, b"probe").unwrap();
        let f = std::fs::File::open(&p).unwrap();
        assert!(!is_tmpfs_or_ramfs(&f).unwrap());
        // `rlimit_memlock_bytes` either returns `None` (RLIM_INFINITY) or a finite soft limit.
        let _ = rlimit_memlock_bytes();
    }
}
