use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use image::RgbImage;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl Vertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    light_dir: [f32; 4],
    light_color: [f32; 4],
    ambient_color: [f32; 4],
    hdri_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct MaterialUniform {
    base_color: [f32; 4],
    roughness_sss: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct MaterialParams {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub sss_wrap: f32,
    pub has_albedo_tex: bool,
}

impl Default for MaterialParams {
    fn default() -> Self {
        Self {
            base_color: [0.76, 0.56, 0.44],
            roughness: 0.48,
            sss_wrap: 0.30,
            has_albedo_tex: false,
        }
    }
}

pub struct DrawCall {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: MaterialParams,
}

pub struct CameraParams {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_rad: f32,
    pub near: f32,
    pub far: f32,
    pub light_dir: Vec3,
    pub light_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub hdri_yaw: f32,
    pub hdri_exposure: f32,
}

impl CameraParams {
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.target, self.up)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad, aspect, self.near, self.far)
    }
}

pub struct RenderedFrame {
    pub rgb: RgbImage,
    pub depth: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub view_proj: Mat4,
    pub view: Mat4,
}

impl RenderedFrame {
    /// Project a world-space point into `[0, 1]` image coordinates, camera depth `z`, and
    /// hardware depth-buffer visibility (`1.0` = visible, `0.0` = occluded or out of frame).
    pub fn project_landmark(&self, world_pos: Vec3, depth_bias: f32) -> ([f32; 2], f32, f32) {
        let clip = self.view_proj * Vec4::from((world_pos, 1.0));
        if clip.w.abs() < 1e-6 {
            return ([0.5, 0.5], 0.0, 0.0);
        }
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w; // wgpu RH perspective: [0, 1]

        let u = ndc_x * 0.5 + 0.5;
        let v = 0.5 - ndc_y * 0.5;
        let view_p = self.view * Vec4::from((world_pos, 1.0));
        let cam_z = -view_p.z;

        let in_frame = (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) && (0.0..=1.0).contains(&ndc_z);
        let vis = if in_frame {
            let px = ((u * self.width as f32).floor() as i32).clamp(0, self.width as i32 - 1) as usize;
            let py = ((v * self.height as f32).floor() as i32).clamp(0, self.height as i32 - 1) as usize;
            let buf_z = self.depth[py * self.width as usize + px];
            if ndc_z <= buf_z + depth_bias {
                1.0
            } else {
                0.0
            }
        } else {
            0.0
        };

        ([u, v], cam_z, vis)
    }
}

pub struct HeadlessRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    width: u32,
    height: u32,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    color_readback: wgpu::Buffer,
    depth_readback: wgpu::Buffer,
    color_bytes_per_row: u32,
    depth_bytes_per_row: u32,
    cam_buf: wgpu::Buffer,
    cam_bgl: wgpu::BindGroupLayout,
    mat_bgl: wgpu::BindGroupLayout,
    cam_bg: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    default_white_view: wgpu::TextureView,
    sky_pipeline: wgpu::RenderPipeline,
    mesh_pipeline: wgpu::RenderPipeline,
    has_hdri: bool,
}

fn align_copy_bytes(bytes: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    bytes.div_ceil(align) * align
}

impl HeadlessRenderer {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        pollster::block_on(Self::new_async(width, height))
    }

    async fn new_async(width: u32, height: u32) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .or(instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                })
                .await)
            .ok_or_else(|| "No compatible wgpu adapter found".to_string())?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("vivaface-synth"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("color_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let color_bytes_per_row = align_copy_bytes(width * 4);
        let depth_bytes_per_row = align_copy_bytes(width * 4);

        let color_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("color_readback"),
            size: (color_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let depth_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth_readback"),
            size: (depth_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let default_white_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("white_1x1"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[255, 255, 255, 255],
        );
        let default_white_view = default_white_tex.create_view(&Default::default());

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_bg"),
            layout: &cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&default_white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky_layout"),
            bind_group_layouts: &[&cam_bgl],
            push_constant_ranges: &[],
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_layout"),
            bind_group_layouts: &[&cam_bgl, &mat_bgl],
            push_constant_ranges: &[],
        });

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh_pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Vertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            width,
            height,
            color_tex,
            color_view,
            depth_tex,
            depth_view,
            color_readback,
            depth_readback,
            color_bytes_per_row,
            depth_bytes_per_row,
            cam_buf,
            cam_bgl,
            mat_bgl,
            cam_bg,
            sampler,
            default_white_view,
            sky_pipeline,
            mesh_pipeline,
            has_hdri: false,
        })
    }

    /// Upload a Radiance `.hdr` (or `.png`/`.jpg`) equirectangular environment map.
    pub fn set_hdri_from_file(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let img = image::open(path.as_ref()).map_err(|e| format!("open HDRI failed: {e}"))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let tex = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("hdri_tex"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            rgba.as_raw(),
        );
        let view = tex.create_view(&Default::default());
        self.cam_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_bg_hdri"),
            layout: &self.cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.has_hdri = true;
        Ok(())
    }

    pub fn render(&self, camera: &CameraParams, calls: &[DrawCall]) -> RenderedFrame {
        let aspect = self.width as f32 / self.height as f32;
        let view = camera.view_matrix();
        let proj = camera.proj_matrix(aspect);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        let cam_u = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            cam_pos: [camera.position.x, camera.position.y, camera.position.z, 1.0],
            light_dir: [
                camera.light_dir.x,
                camera.light_dir.y,
                camera.light_dir.z,
                0.0,
            ],
            light_color: [
                camera.light_color[0],
                camera.light_color[1],
                camera.light_color[2],
                1.0,
            ],
            ambient_color: [
                camera.ambient_color[0],
                camera.ambient_color[1],
                camera.ambient_color[2],
                1.0,
            ],
            hdri_params: [
                camera.hdri_yaw,
                camera.hdri_exposure,
                if self.has_hdri { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));

        let mut gpu_draws = Vec::with_capacity(calls.len());
        for c in calls {
            if c.vertices.is_empty() || c.indices.is_empty() {
                continue;
            }
            let vb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("vb"),
                    contents: bytemuck::cast_slice(&c.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ib"),
                    contents: bytemuck::cast_slice(&c.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
            let mat_u = MaterialUniform {
                base_color: [
                    c.material.base_color[0],
                    c.material.base_color[1],
                    c.material.base_color[2],
                    1.0,
                ],
                roughness_sss: [
                    c.material.roughness,
                    c.material.sss_wrap,
                    0.0,
                    if c.material.has_albedo_tex { 1.0 } else { 0.0 },
                ],
            };
            let mb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mat_buf"),
                    contents: bytemuck::bytes_of(&mat_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let mbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mat_bg"),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: mb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.default_white_view),
                    },
                ],
            });
            gpu_draws.push((vb, ib, c.indices.len() as u32, mbg));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.1,
                            g: 0.1,
                            b: 0.12,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1) Skybox / HDRI background
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.cam_bg, &[]);
            rpass.draw(0..3, 0..1);

            // 2) Deformed face + occluder meshes
            rpass.set_pipeline(&self.mesh_pipeline);
            rpass.set_bind_group(0, &self.cam_bg, &[]);
            for (vb, ib, idx_count, mbg) in &gpu_draws {
                rpass.set_bind_group(1, mbg, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..*idx_count, 0, 0..1);
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.color_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.color_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.depth_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.depth_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        // Read back color & depth
        let c_slice = self.color_readback.slice(..);
        let d_slice = self.depth_readback.slice(..);
        c_slice.map_async(wgpu::MapMode::Read, |_| {});
        d_slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);

        let mut rgb = RgbImage::new(self.width, self.height);
        {
            let mapped = c_slice.get_mapped_range();
            let stride = self.color_bytes_per_row as usize;
            for y in 0..self.height as usize {
                let row = &mapped[y * stride..y * stride + (self.width as usize * 4)];
                for x in 0..self.width as usize {
                    rgb.put_pixel(
                        x as u32,
                        y as u32,
                        image::Rgb([row[x * 4], row[x * 4 + 1], row[x * 4 + 2]]),
                    );
                }
            }
        }
        self.color_readback.unmap();

        let mut depth = vec![1.0f32; (self.width * self.height) as usize];
        {
            let mapped = d_slice.get_mapped_range();
            let stride = self.depth_bytes_per_row as usize;
            for y in 0..self.height as usize {
                let row_bytes = &mapped[y * stride..y * stride + (self.width as usize * 4)];
                let row_f32: &[f32] = bytemuck::cast_slice(row_bytes);
                let dst_off = y * self.width as usize;
                depth[dst_off..dst_off + self.width as usize].copy_from_slice(row_f32);
            }
        }
        self.depth_readback.unmap();

        RenderedFrame {
            rgb,
            depth,
            width: self.width,
            height: self.height,
            view_proj,
            view,
        }
    }
}
