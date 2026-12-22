use std::sync::{Arc, Mutex, mpsc};

use pgl_arith::{E, Fq};
use wgpu::{self as g, util::DeviceExt};
use zeroize::{Zeroize, Zeroizing};

const TILE: usize = 1 << 18;
const BYTES: u64 = 32;

fn words(x: E, y: E) -> [u64; 4] {
    [x.re.get(), x.im.get(), y.re.get(), y.im.get()]
}

fn extension(re: u64, im: u64) -> Result<E, String> {
    let word = |n| {
        Fq::from_canonical(n)
            .ok_or_else(|| "Metal returned a noncanonical field element".to_owned())
    };
    Ok(E {
        re: word(re)?,
        im: word(im)?,
    })
}

/// Metal pipelines for the quadratic sumcheck over two multilinear tables.
pub struct ProductSumcheck {
    device: g::Device,
    queue: g::Queue,
    pipelines: [g::ComputePipeline; 2],
    failure: Arc<Mutex<Option<String>>>,
}

impl ProductSumcheck {
    /// Opens a hardware Metal adapter with native 64-bit shader arithmetic.
    pub fn new() -> Result<Self, String> {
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
        let failure = Arc::new(Mutex::new(None));
        let lost = Arc::clone(&failure);
        device.set_device_lost_callback(move |_, detail| {
            *lost.lock().unwrap_or_else(|e| e.into_inner()) = Some(detail)
        });
        let errors = Arc::clone(&failure);
        device.on_uncaptured_error(Arc::new(move |e: g::Error| {
            *errors.lock().unwrap_or_else(|e| e.into_inner()) = Some(e.to_string())
        }));
        let shader = device.create_shader_module(g::ShaderModuleDescriptor {
            label: Some("quadratic sumcheck"),
            source: g::ShaderSource::Wgsl(
                concat!(include_str!("field.wgsl"), include_str!("product.wgsl")).into(),
            ),
        });
        let pipelines = ["coefficients", "bind_point"].map(|entry| {
            device.create_compute_pipeline(&g::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let gpu = Self {
            device,
            queue,
            pipelines,
            failure,
        };
        gpu.check()?;
        Ok(gpu)
    }

    fn check(&self) -> Result<(), String> {
        match self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            None => Ok(()),
            Some(detail) => Err(format!("Metal device or dispatch failed: {detail}")),
        }
    }

    fn buffer(&self, size: u64, usage: g::BufferUsages) -> g::Buffer {
        self.device.create_buffer(&g::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    fn tile(&self, data: &[[u64; 4]]) -> Tile {
        let usage =
            g::BufferUsages::STORAGE | g::BufferUsages::COPY_DST | g::BufferUsages::MAP_READ;
        let src = self
            .device
            .create_buffer_init(&g::util::BufferInitDescriptor {
                label: Some("sumcheck input"),
                contents: bytemuck::cast_slice(data),
                usage,
            });
        let dst = self.buffer(data.len().div_ceil(2) as u64 * BYTES, usage);
        let partial = self.buffer(data.len().div_ceil(128) as u64 * BYTES, usage);
        let parameters = self.buffer(24, g::BufferUsages::STORAGE | g::BufferUsages::COPY_DST);
        Tile {
            len: data.len(),
            src,
            dst,
            partial,
            parameters,
        }
    }

    /// Uploads a consecutive prefix. Missing trailing cells in subsequent rounds are zero.
    pub fn table(
        &self,
        data: impl IntoIterator<Item = [E; 2]>,
    ) -> Result<ProductTable<'_>, String> {
        self.check()?;
        let mut table = ProductTable {
            gpu: self,
            tiles: Vec::new(),
        };
        let mut cells = Zeroizing::new(Vec::with_capacity(TILE));
        for [value, weight] in data {
            cells.push(words(value, weight));
            if cells.len() == TILE {
                table.tiles.push(self.tile(&cells));
                cells.zeroize();
            }
        }
        if cells.is_empty() && table.tiles.is_empty() {
            cells.push([0; 4]);
        }
        if !cells.is_empty() {
            table.tiles.push(self.tile(&cells));
        }
        self.check()?;
        Ok(table)
    }

    fn dispatch(&self, tile: &Tile, pipeline: usize, dst: &g::Buffer, challenge: E) {
        self.queue.write_buffer(
            &tile.parameters,
            0,
            bytemuck::cast_slice(&[tile.len as u64, challenge.re.get(), challenge.im.get()]),
        );
        let pipeline = &self.pipelines[pipeline];
        let group = self.device.create_bind_group(&g::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[(0, &tile.src), (1, dst), (2, &tile.parameters)].map(|(binding, b)| {
                g::BindGroupEntry {
                    binding,
                    resource: b.as_entire_binding(),
                }
            }),
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(tile.len.div_ceil(128) as u32, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
    }

    fn read(
        &self,
        buffer: &g::Buffer,
        len: usize,
        mut accept: impl FnMut(E, E),
    ) -> Result<(), String> {
        let slice = buffer.slice(..len as u64 * BYTES);
        let (tx, rx) = mpsc::channel();
        slice.map_async(g::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let result = (|| {
            self.device
                .poll(g::PollType::wait_indefinitely())
                .map_err(|e| e.to_string())?;
            rx.recv()
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
            for &[a, b, c, d] in bytemuck::cast_slice::<u8, [u64; 4]>(&data) {
                accept(extension(a, b)?, extension(c, d)?);
            }
            self.check()
        })();
        buffer.unmap();
        result
    }
}

struct Tile {
    len: usize,
    src: g::Buffer,
    dst: g::Buffer,
    partial: g::Buffer,
    parameters: g::Buffer,
}

/// GPU-resident multilinear tables. Each round binds the low variable first.
pub struct ProductTable<'a> {
    gpu: &'a ProductSumcheck,
    tiles: Vec<Tile>,
}

impl ProductTable<'_> {
    fn erase(&self) {
        if self.tiles.is_empty() {
            return;
        }
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        for t in &self.tiles {
            for b in [&t.src, &t.dst, &t.partial] {
                encoder.clear_buffer(b, 0, None);
            }
        }
        self.gpu.queue.submit([encoder.finish()]);
    }

    /// Returns the constant and quadratic coefficients of the next round polynomial.
    pub fn coefficients(&mut self) -> Result<[E; 2], String> {
        for tile in &self.tiles {
            self.gpu.dispatch(tile, 0, &tile.partial, E::ZERO);
        }
        let mut sum = [E::ZERO; 2];
        for tile in &self.tiles {
            self.gpu
                .read(&tile.partial, tile.len.div_ceil(128), |a, b| {
                    sum[0] += a;
                    sum[1] += b;
                })?;
        }
        Ok(sum)
    }

    /// Binds both factors to the transcript challenge, propagating device failures.
    pub fn bind(&mut self, challenge: E) -> Result<(), String> {
        for tile in &mut self.tiles {
            self.gpu.dispatch(tile, 1, &tile.dst, challenge);
            std::mem::swap(&mut tile.src, &mut tile.dst);
            tile.len = tile.len.div_ceil(2);
        }
        if self.tiles.len() > 1 && self.tiles[0].len == 1 {
            let mut cells = Zeroizing::new(Vec::with_capacity(self.tiles.len()));
            for tile in &self.tiles {
                self.gpu
                    .read(&tile.src, 1, |a, b| cells.push(words(a, b)))?;
            }
            self.erase();
            self.tiles = cells
                .chunks(TILE)
                .map(|chunk| self.gpu.tile(chunk))
                .collect();
        }
        self.gpu.check()
    }

    /// Reads the first factor after all variables are bound and waits for the device buffers to clear.
    pub fn finish(mut self) -> Result<E, String> {
        if self.tiles.len() != 1 || self.tiles[0].len != 1 {
            return Err("sumcheck table has unbound variables".into());
        }
        let mut value = E::ZERO;
        self.gpu.read(&self.tiles[0].src, 1, |v, _| value = v)?;
        self.erase();
        self.gpu
            .device
            .poll(g::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        self.gpu.check()?;
        self.tiles.clear();
        Ok(value)
    }
}

impl Drop for ProductTable<'_> {
    fn drop(&mut self) {
        self.erase();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a hardware Metal device"]
    fn product_rounds_match_field_arithmetic_for_partial_tiles() {
        let gpu = ProductSumcheck::new().unwrap();
        let q = pgl_arith::fq::Q;
        for n in [1, 129, TILE + 5] {
            let mut cpu: Vec<[E; 2]> = (0..n)
                .map(|i| {
                    let i = i as u64;
                    [
                        E {
                            re: Fq::reduce(q - 1 - i),
                            im: Fq::reduce(q - 2 - 37 * i),
                        },
                        E {
                            re: Fq::reduce(59 * i),
                            im: Fq::reduce(q - 1 - i * i),
                        },
                    ]
                })
                .collect();
            let mut table = gpu.table(cpu.iter().copied()).unwrap();
            let r = E {
                re: Fq::reduce(617),
                im: Fq::reduce(q - 19),
            };
            for _ in 0..n.next_power_of_two().trailing_zeros() + 2 {
                let mut expected = [E::ZERO; 2];
                let mut next = Vec::new();
                for pair in cpu.chunks(2) {
                    let [a, b] = pair[0];
                    let [c, d] = pair.get(1).copied().unwrap_or([E::ZERO; 2]);
                    expected[0] += a * b;
                    expected[1] += (c - a) * (d - b);
                    next.push([a.fused_lerp(c, r), b.fused_lerp(d, r)]);
                }
                assert_eq!(table.coefficients().unwrap(), expected);
                table.bind(r).unwrap();
                cpu = next;
            }
            assert_eq!(table.finish().unwrap(), cpu[0][0]);
        }
    }

    #[test]
    #[ignore = "requires a hardware Metal device"]
    fn device_loss_during_table_upload_returns_an_error() {
        let gpu = ProductSumcheck::new().unwrap();
        let data = std::iter::once_with(|| {
            gpu.device.destroy();
            [E::ONE, E::ONE]
        });
        assert!(gpu.table(data).is_err());
    }

    #[test]
    #[ignore = "requires a hardware Metal device"]
    fn destroyed_device_returns_an_error() {
        let gpu = ProductSumcheck::new().unwrap();
        let mut table = gpu.table([[E::ONE, E::ONE]]).unwrap();
        gpu.device.destroy();
        assert!(table.coefficients().is_err());
    }
}
