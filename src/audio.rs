//! Reads a WAV file piece by piece, so that an hour of audio never sits in memory.
use crate::Result;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const RATE: usize = 16_000;

pub struct Wav {
    file: File,
    start: u64,
    channels: usize,
    kind: Kind,
    /// Samples per channel.
    pub len: usize,
}

#[derive(Clone, Copy)]
enum Kind {
    I16,
    F32,
}

impl Kind {
    fn bytes(self) -> usize {
        match self {
            Kind::I16 => 2,
            Kind::F32 => 4,
        }
    }
}

impl Wav {
    pub fn open(path: &Path) -> Result<Wav> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut head = [0; 12];
        file.read_exact(&mut head)?;
        if &head[..4] != b"RIFF" || &head[8..] != b"WAVE" {
            return Err("not a WAV file".into());
        }
        let mut format = None;
        loop {
            let mut head = [0; 8];
            file.read_exact(&mut head)
                .map_err(|_| "a WAV file without sound data")?;
            let length = u64::from(u32::from_le_bytes([head[4], head[5], head[6], head[7]]));
            if &head[..4] == b"fmt " {
                let mut f = vec![0; length as usize];
                file.read_exact(&mut f)?;
                if f.len() < 16 {
                    return Err("a damaged WAV header".into());
                }
                let word = |i: usize| u16::from_le_bytes([f[i], f[i + 1]]);
                // 0xFFFE means "see the extension", whose first two bytes are the real code.
                let code = if word(0) == 0xFFFE && f.len() >= 26 {
                    word(24)
                } else {
                    word(0)
                };
                let rate = u32::from_le_bytes([f[4], f[5], f[6], f[7]]) as usize;
                let kind = match (code, word(14)) {
                    (1, 16) => Kind::I16,
                    (3, 32) => Kind::F32,
                    (code, bits) => return Err(format!("WAV code {code} with {bits} bits is not supported").into()),
                };
                if rate != RATE {
                    return Err(format!("{rate} samples per second. Only {RATE} is supported").into());
                }
                format = Some((kind, usize::from(word(2)).max(1)));
                if length % 2 == 1 {
                    file.seek_relative(1)?;
                }
            } else if &head[..4] == b"data" {
                let (kind, channels) = format.ok_or("a WAV file with sound before its header")?;
                let start = file.stream_position()?;
                // Programs that write to a pipe do not know the length and leave a huge number or zero.
                let rest = size.saturating_sub(start);
                let bytes = if length == 0 { rest } else { length.min(rest) };
                return Ok(Wav {
                    file,
                    start,
                    channels,
                    kind,
                    len: bytes as usize / (channels * kind.bytes()),
                });
            } else {
                file.seek_relative((length + length % 2) as i64)?;
            }
        }
    }

    /// Samples `from..from + out.len()` as mono in [-1, 1].
    pub fn read(&mut self, from: usize, out: &mut [f32]) -> Result<()> {
        let step = self.channels * self.kind.bytes();
        self.file.seek(SeekFrom::Start(self.start + (from * step) as u64))?;
        let mut bytes = vec![0; step * out.len().min(4096)];
        let share = 1. / self.channels as f32;
        for out in out.chunks_mut(4096) {
            let bytes = &mut bytes[..out.len() * step];
            self.file.read_exact(bytes)?;
            for (y, frame) in out.iter_mut().zip(bytes.chunks_exact(step)) {
                let sum: f32 = match self.kind {
                    Kind::I16 => {
                        let samples = frame.as_chunks::<2>().0;
                        samples.iter().map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.).sum()
                    }
                    Kind::F32 => frame.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).sum(),
                };
                *y = sum * share;
            }
        }
        Ok(())
    }
}
