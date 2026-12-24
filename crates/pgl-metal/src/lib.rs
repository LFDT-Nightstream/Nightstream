#![forbid(unsafe_code)]
#![cfg(all(target_arch = "aarch64", target_os = "macos"))]
mod product;
pub use product::{ProductSumcheck, ProductTable};

use std::sync::{Arc, OnceLock, mpsc};
use wgpu as g;

struct DeviceFailure(Arc<OnceLock<String>>);

impl DeviceFailure {
    fn check(&self) -> Result<(), String> {
        match self.0.get() {
            Some(detail) => Err(format!("Metal device or dispatch failed: {detail}")),
            None => Ok(()),
        }
    }
}

fn open_device() -> Result<(g::Device, g::Queue, DeviceFailure), String> {
    let mut options = g::InstanceDescriptor::new_without_display_handle();
    options.backends = g::Backends::METAL;
    let instance = g::Instance::new(options);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let info = adapter.get_info();
    if info.backend != g::Backend::Metal || info.device_type == g::DeviceType::Cpu {
        return Err("hardware Metal adapter required".into());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&g::DeviceDescriptor {
        required_features: g::Features::SHADER_INT64 | g::Features::MAPPABLE_PRIMARY_BUFFERS,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    let failure = Arc::new(OnceLock::new());
    let lost = Arc::clone(&failure);
    device.set_device_lost_callback(move |_, detail| {
        let _ = lost.set(detail);
    });
    let errors = Arc::clone(&failure);
    device.on_uncaptured_error(Arc::new(move |e: g::Error| {
        let _ = errors.set(e.to_string());
    }));
    Ok((device, queue, DeviceFailure(failure)))
}

fn upload(
    device: &g::Device,
    label: &str,
    usage: g::BufferUsages,
    data: &[u8],
) -> Result<g::Buffer, String> {
    let buffer = device.create_buffer(&g::BufferDescriptor {
        label: Some(label),
        size: data.len() as u64,
        usage,
        mapped_at_creation: true,
    });
    buffer
        .get_mapped_range_mut(..)
        .map_err(|error| error.to_string())?
        .copy_from_slice(data);
    buffer.unmap();
    Ok(buffer)
}

/// Ring elements that each input channel of a [`Batch`] holds per dispatch.
pub const TILE_RINGS: usize = 4096;

/// Write-only input tile. Concurrent writes must cover disjoint ranges of words.
pub struct MappedTile<'a>(&'a g::Buffer);

impl MappedTile<'_> {
    /// Copies canonical words into an in-bounds range starting at the given word offset.
    pub fn write(&self, offset: usize, data: &[u64]) {
        self.0
            .slice((offset * 8) as u64..((offset + data.len()) * 8) as u64)
            .get_mapped_range_mut()
            .expect("disjoint mapped upload ranges")
            .copy_from_slice(bytemuck::cast_slice(data));
    }
}

/// A Metal kernel specialized to the public witness count.
pub struct Batch {
    device: g::Device,
    queue: g::Queue,
    failure: DeviceFailure,
    operands: usize,
    pipelines: [g::ComputePipeline; 4],
    weights: g::Buffer,
    #[cfg(test)]
    lost_submission: Option<usize>,
}

impl Batch {
    /// Opens a device for one to five witnesses. Returns an error if Metal lacks the required features.
    pub fn new(witnesses: usize) -> Result<Self, String> {
        if !(1..=5).contains(&witnesses) {
            return Err("expected one to five witnesses".into());
        }
        let (device, queue, failure) = open_device()?;
        let operands = 2 * witnesses;
        let shader = device.create_shader_module(g::ShaderModuleDescriptor {
            label: Some("PGL masked commitment"),
            source: g::ShaderSource::Wgsl(
                concat!(include_str!("field.wgsl"), include_str!("commit.wgsl")).into(),
            ),
        });
        let pipelines = ["evaluate", "dots", "collapse", "count_tile"].map(|entry| {
            device.create_compute_pipeline(&g::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: g::PipelineCompilationOptions {
                    constants: &[
                        ("TILE_RINGS", TILE_RINGS as f64),
                        ("OPERANDS", operands as f64),
                    ],
                    ..Default::default()
                },
                cache: None,
            })
        });
        failure.check()?;
        let weights = upload(
            &device,
            "ring evaluation weights",
            g::BufferUsages::STORAGE,
            bytemuck::cast_slice(pgl_arith::rq::evaluations::POWERS.as_flattened()),
        )?;
        failure.check()?;
        Ok(Self {
            failure,
            device,
            queue,
            operands,
            pipelines,
            weights,
            #[cfg(test)]
            lost_submission: None,
        })
    }

    /// Closes the device. Every later [`Self::compute`] is an error, as after a device loss.
    pub fn close(&self) {
        self.device.destroy();
    }

    fn map(&self, buffer: &g::Buffer, mode: g::MapMode) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        buffer.slice(..).map_async(mode, move |result| {
            let _ = tx.send(result);
        });
        loop {
            if let Err(error) = self.failure.check() {
                buffer.unmap();
                return Err(error);
            }
            match rx.try_recv() {
                Ok(result) => return result.map_err(|e| e.to_string()),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err("Metal buffer mapping disconnected".into());
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
            self.device
                .poll(g::PollType::Poll)
                .map_err(|e| e.to_string())?;
            std::thread::yield_now();
        }
    }

    fn group(&self, index: usize, entries: &[(u32, &g::Buffer)]) -> g::BindGroup {
        self.device.create_bind_group(&g::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines[index].get_bind_group_layout(0),
            entries: &entries
                .iter()
                .map(|(binding, b)| g::BindGroupEntry {
                    binding: *binding,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        })
    }

    fn submit(&self, _index: usize, encoder: g::CommandEncoder) {
        #[cfg(test)]
        if self.lost_submission == Some(_index) {
            return;
        }
        self.queue.submit([encoder.finish()]);
    }

    fn read(
        &self,
        out: &g::Buffer,
        expected_tiles: usize,
        consume: impl FnOnce(&[u64]),
    ) -> Result<(), String> {
        self.map(out, g::MapMode::Read)?;
        let result = (|| {
            let data = out
                .slice(..)
                .get_mapped_range()
                .map_err(|e| e.to_string())?;
            self.failure.check()?;
            match bytemuck::cast_slice(&data) {
                [values @ .., tiles] if *tiles == expected_tiles as u64 => {
                    consume(values);
                    Ok(())
                }
                _ => Err("Metal did not finish every tile of the batch".into()),
            }
        })();
        out.unmap();
        result
    }

    /// Accumulates the masked channels across tiles. The caller fills every input word for each tile.
    /// Delivers 126 field elements per row and operand. Returns an error if the device fails or if it
    /// does not finish every tile and then clear its buffers.
    pub fn compute(
        &mut self,
        tiles: usize,
        mut fill: impl FnMut(usize, &MappedTile),
        consume: impl FnOnce(&[u64]),
    ) -> Result<(), String> {
        self.failure.check()?;
        let rows = 17 * self.operands;
        let channels = 17 + self.operands;
        let buffer = |words: usize, usage| {
            self.device.create_buffer(&g::BufferDescriptor {
                label: None,
                size: (words * 8) as u64,
                usage: g::BufferUsages::STORAGE | g::BufferUsages::COPY_DST | usage,
                mapped_at_creation: false,
            })
        };
        let raw = [0, 1].map(|_| buffer(TILE_RINGS * channels * 64, g::BufferUsages::MAP_WRITE));
        let spec = buffer(channels * TILE_RINGS * 126, g::BufferUsages::empty());
        let partial = buffer(rows * (TILE_RINGS / 64) * 126, g::BufferUsages::empty());
        let out = buffer(rows * 126 + 1, g::BufferUsages::MAP_READ);
        self.failure.check()?;
        let eval = raw
            .each_ref()
            .map(|b| self.group(0, &[(0, b), (1, &spec), (2, &self.weights)]));
        let dots = self.group(1, &[(1, &spec), (3, &partial)]);
        let collapse = self.group(2, &[(3, &partial), (4, &out)]);
        let count = self.group(3, &[(4, &out)]);
        let result = (|| {
            for i in 0..tiles {
                let slot = i % raw.len();
                self.map(&raw[slot], g::MapMode::Write)?;
                fill(i, &MappedTile(&raw[slot]));
                raw[slot].unmap();
                let mut enc = self.device.create_command_encoder(&Default::default());
                if i == 0 {
                    enc.clear_buffer(&out, 0, None);
                }
                {
                    // wgpu-hal 30.0.2 (`metal::Fence::get_latest`) reports a failed command buffer
                    // as finished and gives each pass its own command buffer. One pass holds the
                    // tile's kernels, so a failure in any of them also stops the count.
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for (pipeline, group, [x, y, z]) in [
                        (0, &eval[slot], [(channels * TILE_RINGS / 4) as u32, 1, 1]),
                        (1, &dots, [1, rows as u32, (TILE_RINGS / 64) as u32]),
                        (2, &collapse, [1, rows as u32, 1]),
                        (3, &count, [1, 1, 1]),
                    ] {
                        pass.set_pipeline(&self.pipelines[pipeline]);
                        pass.set_bind_group(0, group, &[]);
                        pass.dispatch_workgroups(x, y, z);
                    }
                }
                self.submit(i, enc);
                self.failure.check()?;
            }
            self.read(&out, tiles, consume)
        })();
        let mut erase = self.device.create_command_encoder(&Default::default());
        for buffer in raw.iter().chain([&spec, &partial, &out]) {
            erase.clear_buffer(buffer, 0, None);
        }
        self.submit(tiles, erase);
        self.device
            .poll(g::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        result?;
        self.read(&out, 0, |_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pgl_arith::{D, Fq, Rq, rq::evaluations::EvaluationProducts};

    #[test]
    #[ignore = "requires an Apple GPU with 64-bit integer support"]
    fn lost_device_returns_a_batch_error() {
        let mut batch = Batch::new(4).unwrap();
        let zeros = vec![0; TILE_RINGS * D * (17 + batch.operands)];
        let fill = |_: usize, tile: &MappedTile<'_>| tile.write(0, &zeros);
        batch
            .compute(1, fill, |out| assert!(out.iter().all(|&x| x == 0)))
            .unwrap();

        batch.close();
        let result = batch.compute(1, fill, |_| panic!("lost device produced output"));
        assert!(result.is_err());
    }

    #[test]
    #[ignore = "requires an Apple GPU with 64-bit integer support"]
    fn device_loss_while_filling_a_mapped_tile_returns_an_error() {
        let mut batch = Batch::new(1).unwrap();
        let device = batch.device.clone();
        let zeros = vec![0; TILE_RINGS * D * (17 + batch.operands)];
        let result = batch.compute(
            1,
            |_, tile| {
                device.destroy();
                tile.write(0, &zeros);
            },
            |_| panic!("lost device produced output"),
        );
        assert!(result.is_err());
    }

    #[test]
    #[ignore = "requires an Apple GPU with 64-bit integer support"]
    fn a_tile_or_an_erasure_that_never_ran_is_an_error() {
        const TILES: usize = 3;
        let mut batch = Batch::new(1).unwrap();
        let zeros = vec![0; TILE_RINGS * D * (17 + batch.operands)];
        let fill = |_: usize, tile: &MappedTile<'_>| tile.write(0, &zeros);
        for tile in 0..TILES {
            batch.lost_submission = Some(tile);
            let result = batch.compute(TILES, fill, |_| panic!("tile {tile} is missing"));
            assert!(result.is_err(), "tile {tile}");
        }
        batch.lost_submission = Some(TILES);
        assert!(batch.compute(TILES, fill, |_| ()).is_err(), "erasure");
        batch.lost_submission = None;
        batch.compute(TILES, fill, |_| ()).unwrap();
    }

    #[test]
    #[ignore = "requires an Apple GPU with 64-bit integer support"]
    fn metal_tiles_match_ring_products() {
        let mut batch = Batch::new(1).unwrap();
        let mut sequence = u64::MAX;
        let mut next_ring = || {
            Rq::from_coeffs(core::array::from_fn(|_| {
                sequence = sequence.wrapping_mul(6364136223846793005).wrapping_add(1);
                Fq::reduce(sequence)
            }))
        };
        let inputs = [
            [next_ring(), next_ring(), next_ring()],
            [next_ring(), next_ring(), next_ring()],
        ];
        let zeros = vec![0; TILE_RINGS * D];
        batch
            .compute(
                2,
                |i, upload| {
                    for ch in 0..19 {
                        upload.write(ch * TILE_RINGS * D, &zeros);
                        let value = inputs[i][ch.saturating_sub(16)];
                        let position = if i == 0 { TILE_RINGS - 1 } else { 0 };
                        let words: [u64; D] =
                            core::array::from_fn(|index| value.coeff(index).get());
                        upload.write((ch * TILE_RINGS + position) * D, &words);
                    }
                },
                |out| {
                    for (channel, slots) in out.as_chunks::<126>().0.iter().enumerate() {
                        let operand = 1 + channel % 2;
                        let expected =
                            inputs[0][0] * inputs[0][operand] + inputs[1][0] * inputs[1][operand];
                        assert_eq!(
                            EvaluationProducts::from_reduced_slots(slots).value(),
                            expected
                        );
                    }
                },
            )
            .unwrap();
    }
}
