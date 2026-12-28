//! Core cycles (user mode) and CPU time of this thread. Cycles come from Linux perf events, without any crate; where they are
//! missing, cycles are reported as NaN.

pub struct Counter {
    fd: i64,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn syscall(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64) -> i64 {
    let r;
    // SAFETY: the callers pass valid arguments for the system call they make; the clobbers follow the x86-64 Linux ABI.
    unsafe {
        std::arch::asm!("syscall", inlateout("rax") n => r, in("rdi") a, in("rsi") b, in("rdx") c, in("r10") d, in("r8") e,
            out("rcx") _, out("r11") _, options(nostack));
    }
    r
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Counter {
    pub fn new() -> Self {
        let mut attr = [0u64; 16];
        attr[0] = 128 << 32; // type 0 (hardware), size 128
        attr[1] = 0; // cpu cycles
        attr[5] = 1 << 5 | 1 << 6; // leave out kernel and hypervisor
        // SAFETY: attr is a valid perf_event_attr of the stated size; this thread, any CPU, no group, no flags.
        let fd = unsafe { syscall(298, attr.as_ptr() as i64, 0, -1, -1, 0) };
        if fd < 0 {
            eprintln!("no cycle counter (error {fd}), only times are valid");
        }
        Self { fd }
    }

    pub fn read(&self) -> (f64, f64) {
        let mut cycles = 0u64;
        let mut ts = [0i64; 2];
        // SAFETY: read gets an 8-byte buffer, clock_gettime a timespec; clock 3 is this thread's CPU time.
        unsafe {
            let n = if self.fd >= 0 {
                syscall(0, self.fd, &raw mut cycles as i64, 8, 0, 0)
            } else {
                0
            };
            syscall(228, 3, ts.as_mut_ptr() as i64, 0, 0, 0);
            (
                if n == 8 { cycles as f64 } else { f64::NAN },
                ts[0] as f64 + ts[1] as f64 * 1e-9,
            )
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
impl Counter {
    pub fn new() -> Self {
        Self { fd: -1 }
    }

    /// Wall time here.
    pub fn read(&self) -> (f64, f64) {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let _ = self.fd;
        (
            f64::NAN,
            START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64(),
        )
    }
}

impl Counter {
    pub fn since(&self, start: (f64, f64)) -> (f64, f64) {
        let now = self.read();
        (now.0 - start.0, now.1 - start.1)
    }
}
