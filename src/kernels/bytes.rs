//! Bytes that several matrices can share, either in memory or in a memory-mapped file.
//! A mapped file is read in place: every process that uses it shares one copy.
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
    Memory(Arc<Vec<Line>>),
    File(Arc<memmap2::Mmap>),
}

/// One cache line, so that memory of our own is as well aligned as a mapped file.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// For a program, not a library: from now on every block of 64 KB or more goes straight back to the system when it is freed.
/// The allocator of Linux (glibc) would raise that limit to the largest block it has seen, and keep the holes: 7 MB for a long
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

impl Bytes {
    pub fn map(file: &File) -> std::io::Result<Bytes> {
        // SAFETY: the map is read-only. Changing or cutting the file while it is mapped would be undefined behaviour, so
        // files are only ever replaced by renaming a finished one over them, which leaves the mapped one alone.
        let map = unsafe { memmap2::Mmap::map(file)? };
        // A trial, off by default. A system that cannot do it says so, and nothing changes.
        #[cfg(target_os = "linux")]
        if std::env::var_os("QUILL_HUGE").is_some() {
            let _ = map.advise(memmap2::Advice::HugePage);
        }
        Ok(Bytes {
            range: 0..map.len(),
            owner: Owner::File(Arc::new(map)),
        })
    }

    pub fn from_slice(bytes: &[u8]) -> Bytes {
        let lines = bytes
            .chunks(64)
            .map(|part| {
                let mut line = Line([0; 64]);
                line.0[..part.len()].copy_from_slice(part);
                line
            })
            .collect();
        Bytes {
            owner: Owner::Memory(Arc::new(lines)),
            range: 0..bytes.len(),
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
            // SAFETY: a line is 64 plain bytes without padding, and the length covers exactly the vector.
            Owner::Memory(lines) => unsafe {
                std::slice::from_raw_parts(lines.as_ptr().cast::<u8>(), lines.len() * 64)
            },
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
