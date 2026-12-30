//! Bytes that several matrices can share, either in memory or in a memory-mapped file.
//! A mapped file is read in place: every process that uses it shares one copy.
//! [`Disk`] reads parts of the same file past the system's cache, for a process that must not hold all of it.
use std::fs::File;
use std::ops::Range;
use std::sync::Arc;

#[cfg(target_endian = "big")]
compile_error!("weights are little-endian");

#[derive(Clone)]
pub struct Bytes {
    owner: Owner,
    range: Range<usize>,
}

#[derive(Clone)]
enum Owner {
    Memory(Arc<Vec<Page>>),
    File(Arc<memmap2::Mmap>),
}

/// The unit of memory of our own: as well aligned as a mapped file, and so that a disk can write into it without a copy.
#[derive(Clone, Copy)]
#[repr(C, align(4096))]
pub struct Page([u8; PAGE]);

const PAGE: usize = 4096;

/// For a program, not a library: from now on every block of 64 KB or more goes straight back to the system when it is freed.
/// The allocator of Linux (glibc) would raise that limit to the largest block it has seen, and keep the holes: 5 MB for a long
/// recording, and nearly everything that live calls give back between two turns.
pub fn return_large_blocks() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn mallopt(parameter: i32, value: i32) -> i32;
        }
        const M_MMAP_THRESHOLD: i32 = -3;
        // SAFETY: this is the function's signature in malloc.h. It takes the allocator's own lock, and blocks that exist already
        // are freed the way they were made.
        let _ = unsafe { mallopt(M_MMAP_THRESHOLD, 64 << 10) };
    }
}

fn pages_as_bytes(pages: &[Page]) -> &[u8] {
    // SAFETY: a page is 4096 plain bytes without padding, and the length covers exactly the slice.
    unsafe { std::slice::from_raw_parts(pages.as_ptr().cast::<u8>(), size_of_val(pages)) }
}

fn pages_as_bytes_mut(pages: &mut [Page]) -> &mut [u8] {
    // SAFETY: as above, and every bit pattern is a page.
    unsafe { std::slice::from_raw_parts_mut(pages.as_mut_ptr().cast::<u8>(), size_of_val(pages)) }
}

/// A file that is mapped too, opened a second time to be read piece by piece. On Linux the pieces come straight from the disk and
/// never enter the system's cache, where they would count as memory of this process and push out what is still needed.
pub struct Disk {
    file: File,
    /// Take what is in memory already from there, see [`may_ask`]. A test can want something else.
    pub in_place: bool,
}

/// Whether the system tells this process which parts of the file are in memory. To protect others it says "all of them" about a file
/// that the process neither owns nor may write, such as one that was installed by root. Believing that would bring the whole file
/// into this process's memory. A file of our own that is write-protected counts as unknown too, which only costs reading it.
fn may_ask(file: &File) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn faccessat(folder: i32, path: *const std::ffi::c_char, mode: i32, flags: i32) -> i32;
        }
        const AT_FDCWD: i32 = -100;
        const W_OK: i32 = 2;
        const AT_EACCESS: i32 = 0x200;
        let path = std::ffi::CString::new(format!("/proc/self/fd/{}", file.as_raw_fd()));
        // SAFETY: the function's signature in unistd.h, and a path that ends with a zero and lives during the call.
        path.is_ok_and(|path| unsafe { faccessat(AT_FDCWD, path.as_ptr(), W_OK, AT_EACCESS) } == 0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        false
    }
}

impl Disk {
    /// `file` once more, so it is the same one even if another has taken its name.
    pub fn new(file: &File) -> std::io::Result<Disk> {
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
            const O_DIRECT: i32 = if cfg!(target_arch = "x86_64") { 0x4000 } else { 0x10000 };
            let path = format!("/proc/self/fd/{}", file.as_raw_fd());
            let direct = File::options().read(true).custom_flags(O_DIRECT).open(path);
            // Not every file system can do it.
            if let Ok(direct) = direct {
                return Ok(Disk {
                    file: direct,
                    in_place: may_ask(file),
                });
            }
        }
        Ok(Disk {
            file: file.try_clone()?,
            in_place: may_ask(file),
        })
    }

    /// Puts the bytes `place` of the file into `buffer`, which is used again and again. Returns where in it they start.
    #[cfg(unix)]
    pub fn fill(&self, place: Range<usize>, buffer: &mut Vec<Page>) -> std::io::Result<usize> {
        use std::io::{Error, ErrorKind};
        use std::os::unix::fs::FileExt;
        // The disk only knows whole pages.
        let from = place.start / PAGE * PAGE;
        let need = place.end - from;
        let count = need.div_ceil(PAGE);
        if buffer.len() < count {
            // Not `resize`, which would hold the old and the new one for a moment.
            *buffer = Vec::new();
            buffer.reserve_exact(count);
            buffer.resize(count, Page([0; PAGE]));
        }
        let bytes = &mut pages_as_bytes_mut(buffer)[..count * PAGE];
        let mut got = 0;
        while got < need {
            match self.file.read_at(&mut bytes[got..], (from + got) as u64) {
                Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
                Ok(n) => got += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(Error::new(e.kind(), format!("the weights cannot be read: {e}"))),
            }
        }
        Ok(place.start - from)
    }

    #[cfg(not(unix))]
    pub fn fill(&self, _: Range<usize>, _: &mut Vec<Page>) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    /// `part` of the mapped file for use right now, and the buffer if it was not needed. What is in memory already, because another
    /// process holds it, is used in place, and so is everything if reading fails.
    pub fn bring(&self, part: &Bytes, mut buffer: Vec<Page>) -> (Bytes, Option<Vec<Page>>) {
        if self.in_place && part.cached() {
            return (part.clone(), Some(buffer));
        }
        match self.fill(part.place(), &mut buffer) {
            Ok(start) => (Bytes::from_pages(buffer, start..start + part.len()), None),
            Err(e) => {
                // Said once: the map may still have the answer, but if the disk is broken the system ends the program without a word.
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| eprintln!("{e}. Using the mapped file, which can take more memory"));
                (part.clone(), Some(buffer))
            }
        }
    }
}

impl Bytes {
    pub fn map(file: &File) -> std::io::Result<Bytes> {
        // SAFETY: the map is read-only. Changing or cutting the file while it is mapped would be undefined behaviour, so
        // files are only ever replaced by renaming a finished one over them, which leaves the mapped one alone.
        let map = unsafe { memmap2::Mmap::map(file)? };
        Ok(Bytes {
            range: 0..map.len(),
            owner: Owner::File(Arc::new(map)),
        })
    }

    pub fn from_slice(bytes: &[u8]) -> Bytes {
        let pages = bytes
            .chunks(PAGE)
            .map(|part| {
                let mut page = Page([0; PAGE]);
                page.0[..part.len()].copy_from_slice(part);
                page
            })
            .collect();
        Bytes::from_pages(pages, 0..bytes.len())
    }

    fn from_pages(pages: Vec<Page>, range: Range<usize>) -> Bytes {
        Bytes {
            owner: Owner::Memory(Arc::new(pages)),
            range,
        }
    }

    /// The memory itself, to be used again, if it is not a file and nobody else holds a part of it.
    pub fn into_pages(self) -> Option<Vec<Page>> {
        match self.owner {
            Owner::Memory(pages) => Arc::try_unwrap(pages).ok(),
            Owner::File(_) => None,
        }
    }

    /// The same bytes in `copy`, which holds what `from` holds. These are a part of `from`.
    pub fn over(&self, from: &Bytes, copy: &Bytes) -> Bytes {
        let start = self.range.start - from.range.start;
        copy.part(start..start + self.len()).expect("a part of the original")
    }

    /// Where they are in their file, or in their memory.
    pub fn place(&self) -> Range<usize> {
        self.range.clone()
    }

    /// Whether all of them are in memory right now, so that using them in place reads nothing from the disk. False if the
    /// system does not say, but see [`may_ask`].
    pub fn cached(&self) -> bool {
        match &self.owner {
            Owner::Memory(_) => true,
            #[cfg(target_os = "linux")]
            Owner::File(map) => {
                unsafe extern "C" {
                    fn mincore(start: *mut std::ffi::c_void, length: usize, pages: *mut u8) -> i32;
                }
                // Pages of the system can be larger than ours. Then too much is asked for, and the last answers stay 1.
                let first = self.range.start / (64 << 10) * (64 << 10);
                let length = self.range.end - first;
                let mut pages = vec![1u8; length.div_ceil(PAGE)];
                // SAFETY: the range lies inside the map, whose start is on a page and so is `first` with pages of up to 64 KB, and
                // there is one byte for each page. Nothing but `pages` is written.
                let failed = unsafe { mincore(map.as_ptr().add(first).cast_mut().cast(), length, pages.as_mut_ptr()) };
                failed == 0 && pages.iter().all(|p| p & 1 == 1)
            }
            #[cfg(not(target_os = "linux"))]
            Owner::File(_) => false,
        }
    }

    pub fn from_f32(values: Vec<f32>) -> Bytes {
        // SAFETY: any four bytes of an f32 are four valid bytes, and the length covers exactly the vector.
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) };
        Bytes::from_slice(bytes)
    }

    /// A part of these bytes. It keeps the memory or the file alive, and copies nothing.
    pub fn part(&self, range: Range<usize>) -> Option<Bytes> {
        (range.start <= range.end && range.end <= self.len()).then(|| Bytes {
            owner: self.owner.clone(),
            range: self.range.start + range.start..self.range.start + range.end,
        })
    }

    /// Everything from the first of these bytes to the last of `other`, or the other way round, if both are in one file.
    pub fn reach(&self, other: &Bytes) -> Option<Bytes> {
        match (&self.owner, &other.owner) {
            (Owner::File(a), Owner::File(b)) if Arc::ptr_eq(a, b) => Some(Bytes {
                owner: self.owner.clone(),
                range: self.range.start.min(other.range.start)..self.range.end.max(other.range.end),
            }),
            _ => None,
        }
    }

    /// Gives the pages of a mapped file back to the system. Whoever reads them next gets them again, from the system's cache or
    /// from the file. This is only advice: a system that does not follow it keeps the pages. Memory of our own stays.
    pub fn release(&self) {
        #[cfg(unix)]
        if let Owner::File(map) = &self.owner {
            // SAFETY: the map is shared and read-only, and the file never changes (see `map`). So a page that comes back holds the
            // same bytes, and nobody who holds a slice of it can tell.
            let _ = unsafe {
                map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, self.range.start, self.range.len())
            };
        }
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    pub fn as_slice(&self) -> &[u8] {
        let all = match &self.owner {
            Owner::Memory(pages) => pages_as_bytes(pages),
            Owner::File(map) => map,
        };
        &all[self.range.clone()]
    }

    pub fn as_f32(&self) -> &[f32] {
        // SAFETY: every bit pattern is a valid f32. The check below makes sure nothing was left out at either end.
        let (before, values, after) = unsafe { self.as_slice().align_to::<f32>() };
        assert!(before.is_empty() && after.is_empty(), "not aligned to 4 bytes");
        values
    }

    pub fn as_u16(&self) -> &[u16] {
        // SAFETY: every bit pattern is a valid u16. The check below makes sure nothing was left out at either end.
        let (before, values, after) = unsafe { self.as_slice().align_to::<u16>() };
        assert!(before.is_empty() && after.is_empty(), "not aligned to 2 bytes");
        values
    }
}
