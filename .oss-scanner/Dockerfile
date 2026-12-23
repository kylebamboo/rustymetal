# Anthropic OSS Scanner container for RustyMetal (glibc Linux x86_64 & aarch64).
# Offline-ready after build: zero external crates, zero network access required at scan time.
FROM rust:1.88-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev python3 \
    && rm -rf /var/lib/apt/lists/*

COPY . /src
WORKDIR /src

# Run as a non-root user so permission-based policy tests (chmod 0o444) are not bypassed by
# CAP_DAC_OVERRIDE, and point CARGO_HOME to a scanner-owned directory to avoid EACCES on
# /usr/local/cargo/.package-cache.
RUN useradd -m scanner \
    && mkdir -p /home/scanner/.cargo \
    && chown -R scanner:scanner /src /home/scanner/.cargo
ENV CARGO_HOME=/home/scanner/.cargo
USER scanner

# Verify zero-dependency glibc Linux struct layouts, offsets, and POSIX constants against
# the target system's C headers before building Rust crates.
RUN cat <<'EOF' > /tmp/abi_check.c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "ABI check failed: %s\n", #expr); return 1; } } while (0)

int main(void) {
    CHECK(sizeof(struct sigaction) == 152);
    CHECK(_Alignof(struct sigaction) == 8);
    CHECK(offsetof(struct sigaction, sa_handler) == 0);
    CHECK(offsetof(struct sigaction, sa_mask) == 8);
    CHECK(offsetof(struct sigaction, sa_flags) == 136);
    CHECK(offsetof(struct sigaction, sa_restorer) == 144);

#if defined(__x86_64__)
    CHECK(sizeof(struct epoll_event) == 12);
    CHECK(_Alignof(struct epoll_event) == 1);
    CHECK(offsetof(struct epoll_event, events) == 0);
    CHECK(offsetof(struct epoll_event, data) == 4);
    CHECK(O_NOFOLLOW == 0x20000);
#elif defined(__aarch64__)
    CHECK(sizeof(struct epoll_event) == 16);
    CHECK(_Alignof(struct epoll_event) == 8);
    CHECK(offsetof(struct epoll_event, events) == 0);
    CHECK(offsetof(struct epoll_event, data) == 8);
    CHECK(O_NOFOLLOW == 0x8000);
#else
#error "unsupported Linux architecture"
#endif

    CHECK(ELOOP == 40);
    CHECK(ENOTSUP == 95);
    CHECK(ENOSYS == 38);
    CHECK(MAP_ANONYMOUS == 0x0020);
    CHECK(_SC_PAGESIZE == 30);
    CHECK(_SC_PHYS_PAGES == 85);
    CHECK(MADV_WILLNEED == 3);
    CHECK(EPOLL_CLOEXEC == 0x80000);
    CHECK(EPOLLIN == 0x001);
    CHECK(EPOLLERR == 0x008);
    CHECK(EPOLLHUP == 0x010);
    CHECK(EPOLLRDHUP == 0x2000);
    CHECK(EPOLLET == 0x80000000u);
    puts("glibc Linux ABI & POSIX constant check OK");
    return 0;
}
EOF
RUN gcc -Wall -Wextra -Werror /tmp/abi_check.c -o /tmp/abi_check \
    && /tmp/abi_check \
    && rm -f /tmp/abi_check.c /tmp/abi_check

RUN cargo build --workspace --all-targets \
    && cargo test --locked -p policy -p rustymetal-reference -p rustymetal-metal --lib --tests \
    && cargo test --locked -p rustymetal-capi --lib \
    && cargo test --locked -p rustymetal --lib --no-run
