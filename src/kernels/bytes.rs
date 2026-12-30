//! Bytes that several matrices can share, either in memory or in a memory-mapped file.
//! A mapped file is read in place: every process that uses it shares one copy.
//! [`Disk`] reads parts of the same file past the system's cache, for a process that must not hold all of it.
use std::fs::File;
use std::io::Write;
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
///
/// It never asks whether a part is in memory already. The answer cannot tell what others hold from what this process brought in
/// itself, and it can be wrong a moment later.
pub struct Disk(File);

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
                return Ok(Disk(direct));
            }
        }
        Ok(Disk(file.try_clone()?))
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
            match self.0.read_at(&mut bytes[got..], (from + got) as u64) {
                Ok(0) => {
                    let what = "the file with the weights is shorter than it was";
                    return Err(Error::new(ErrorKind::UnexpectedEof, what));
                }
                Ok(n) => got += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(Error::new(e.kind(), format!("the weights cannot be read: {e}"))),
            }
        }
        // Whole pages: the system leaves one alone of which only a part is named.
        self.forget(from, count * PAGE);
        Ok(place.start - from)
    }

    /// Some file systems cannot read past the cache, or do it only for some files. What was read is in our buffer now, so its pages
    /// have to go: they are read again for every token, look important for that, and would push out the weights that stay. The
    /// system keeps pages that another process has mapped.
    #[cfg(unix)]
    fn forget(&self, from: usize, length: usize) {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn posix_fadvise(file: i32, from: i64, length: i64, advice: i32) -> i32;
            }
            const DONTNEED: i32 = 4;
            // SAFETY: the function's signature in fcntl.h with 64-bit offsets, and an open file. It is only advice.
            let _ = unsafe { posix_fadvise(self.0.as_raw_fd(), from as i64, length as i64, DONTNEED) };
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let _ = (from, length);
    }

    #[cfg(not(unix))]
    pub fn fill(&self, _: Range<usize>, _: &mut Vec<Page>) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    /// A copy of `part` of the mapped file. If reading fails, the part itself, and the buffer back.
    pub fn bring(&self, part: &Bytes, mut buffer: Vec<Page>) -> (Bytes, Option<Vec<Page>>) {
        match self.fill(part.place(), &mut buffer) {
            Ok(start) => (Bytes::from_pages(buffer, start..start + part.len()), None),
            Err(e) => {
                // Said once: the map may still have the answer, but if the disk is broken the system ends the program without a word.
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    // Not `eprintln`, which ends the thread if nobody listens any more.
                    let _ = writeln!(
                        std::io::stderr(),
                        "{e}. Using the mapped file, which can take more memory"
                    );
                });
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
