use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use eframe::egui::{
    self, Align2, CentralPanel, Color32, FontId, Key, Mesh, Panel, PointerButton, Pos2, Rect, RichText,
    Sense, Shape, Slider, Ui, Vec2, pos2,
};
use lib_cv::calibration::load_calibration_from_yaml;
use nalgebra::Point3;
use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

use crate::camera::OrbitCamera;
use crate::ply::{Frame, list_frames, load_frame, load_sample_times};
use crate::video::VideoView;

enum Loaded {
    Times(HashMap<u64, f64>),
    Frame(usize, Result<Frame, String>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorMode {
    File,
    Depth,
}

/// Параметры запуска из командной строки.
pub struct Options {
    pub dir: Option<PathBuf>,
    pub fps: f32,
    pub start: usize,
    pub video: Option<PathBuf>,
    pub calib: Option<PathBuf>,
    /// Время первого облака в видео, если рядом нет `tracks.csv`.
    pub video_start: f64,
    /// Кадров видео на одно облако, если рядом нет `tracks.csv`.
    pub video_step: f64,
    pub video_on: bool,
}

pub struct ViewerApp {
    dir: Option<PathBuf>,
    samples: Vec<u64>,
    frames: Vec<Option<Result<Frame, String>>>,
    loaded: usize,
    rx: Option<Receiver<Loaded>>,
    times: HashMap<u64, f64>,
    current: usize,
    playing: bool,
    fps: f32,
    looping: bool,
    last_advance: f64,
    camera: Option<OrbitCamera>,
    point_size: f32,
    color_mode: ColorMode,
    /// Диапазон глубины для раскраски — по первому кадру, чтобы цвет не мигал.
    depth_range: (f32, f32),
    video: Option<VideoView>,
    calib: Option<RigExtrinsicsExport>,
    video_start: f64,
    video_step: f64,
    /// Вид из камеры 0 с её кадром на фоне.
    camera_view: bool,
    /// Маленький кадр видео в углу орбитального вида.
    inset: bool,
    error: Option<String>,
}

impl ViewerApp {
    pub fn new(ctx: &egui::Context, opts: Options) -> Self {
        let mut app = Self {
            dir: None,
            samples: Vec::new(),
            frames: Vec::new(),
            loaded: 0,
            rx: None,
            times: HashMap::new(),
            current: opts.start,
            playing: false,
            fps: opts.fps,
            looping: true,
            last_advance: 0.0,
            camera: None,
            point_size: 3.0,
            color_mode: ColorMode::File,
            depth_range: (0.0, 1.0),
            video: None,
            calib: None,
            video_start: opts.video_start,
            video_step: opts.video_step,
            camera_view: false,
            inset: true,
            error: None,
        };
        if let Some(path) = opts.calib {
            app.load_calib(&path);
        }
        if let Some(path) = opts.video {
            app.open_video(ctx, &path);
            app.camera_view = opts.video_on && app.video.is_some();
        }
        if let Some(dir) = opts.dir {
            app.open(ctx, dir);
        }
        app
    }

    fn open(&mut self, ctx: &egui::Context, dir: PathBuf) {
        let list = match list_frames(&dir) {
            Ok(list) => list,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let start = self.current.min(list.len() - 1);
        self.dir = Some(dir.clone());
        self.samples = list.iter().map(|(n, _)| *n).collect();
        self.frames = vec![None; list.len()];
        self.loaded = 0;
        self.times.clear();
        self.current = start;
        self.playing = false;
        self.camera = None;
        self.error = None;

        let (tx, rx) = channel();
        self.rx = Some(rx);
        let ctx = ctx.clone();
        let paths: Vec<PathBuf> = list.into_iter().map(|(_, p)| p).collect();
        std::thread::spawn(move || {
            // Время сэмплов нужно сразу — по нему ищется кадр видео.
            if tx.send(Loaded::Times(load_sample_times(&dir))).is_err() {
                return;
            }
            // Сначала кадр, с которого начинается просмотр, потом остальные по порядку.
            let order = std::iter::once(start).chain((0..paths.len()).filter(|&i| i != start));
            for (n, i) in order.enumerate() {
                if tx.send(Loaded::Frame(i, load_frame(&paths[i]))).is_err() {
                    return;
                }
                if n % 16 == 0 {
                    ctx.request_repaint();
                }
            }
            ctx.request_repaint();
        });
    }

    fn open_video(&mut self, ctx: &egui::Context, path: &Path) {
        match VideoView::open(path, ctx) {
            Ok(v) => self.video = Some(v),
            Err(e) => self.error = Some(format!("видео: {e}")),
        }
    }

    fn load_calib(&mut self, path: &Path) {
        match load_calibration_from_yaml(path) {
            Ok(c) => self.calib = Some(c),
            Err(e) => self.error = Some(format!("калибровка: {e}")),
        }
    }

    fn drain_loader(&mut self) {
        let Some(rx) = self.rx.take() else { return };
        let mut open = true;
        while open {
            match rx.try_recv() {
                Ok(Loaded::Frame(i, frame)) => {
                    if self.camera.is_none()
                        && let Ok(f) = &frame
                        && !f.points.is_empty()
                    {
                        self.fit_view(f);
                    }
                    if let Err(e) = &frame {
                        log::warn!("кадр {}: {e}", self.samples[i]);
                    }
                    self.frames[i] = Some(frame);
                    self.loaded += 1;
                }
                Ok(Loaded::Times(t)) => self.times = t,
                Err(TryRecvError::Empty) => {
                    self.rx = Some(rx);
                    return;
                }
                Err(TryRecvError::Disconnected) => open = false,
            }
        }
    }

    /// Вид из камеры 0 на медиану облака; диапазон глубины — по нему же.
    fn fit_view(&mut self, f: &Frame) {
        let median = |axis: usize| {
            let mut v: Vec<f32> = f.points.iter().map(|p| p[axis]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let target = Point3::new(median(0), median(1), median(2));
        let fov = self.camera.map_or(30.0, |c| c.fov_deg);
        self.camera = Some(OrbitCamera::looking_from(Point3::origin(), target, fov));
        let mut z: Vec<f32> = f.points.iter().map(|p| p[2]).collect();
        z.sort_by(f32::total_cmp);
        let lo = z[z.len() * 2 / 100];
        let hi = z[(z.len() * 98 / 100).min(z.len() - 1)];
        self.depth_range = (lo, hi.max(lo + 1e-3));
    }

    fn current_frame(&self) -> Option<&Result<Frame, String>> {
        self.frames.get(self.current)?.as_ref()
    }

    /// Момент текущего облака в шкале видео камеры 0.
    fn frame_seconds(&self) -> Option<f64> {
        let sample = *self.samples.get(self.current)?;
        if let Some(t) = self.times.get(&sample) {
            return Some(*t);
        }
        let fps = self.video.as_ref()?.fps;
        (fps > 0.0).then(|| self.video_start + sample as f64 * self.video_step / fps)
    }

    fn step(&mut self, delta: isize) {
        if self.frames.is_empty() {
            return;
        }
        let n = self.frames.len() as isize;
        let next = self.current as isize + delta;
        self.current = if self.looping {
            next.rem_euclid(n) as usize
        } else {
            next.clamp(0, n - 1) as usize
        };
    }

    fn handle_keys(&mut self, ui: &Ui) {
        let (space, left, right, home, end) = ui.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::Home),
                i.key_pressed(Key::End),
            )
        });
        if space {
            self.playing = !self.playing;
        }
        if left {
            self.playing = false;
            self.step(-1);
        }
        if right {
            self.playing = false;
            self.step(1);
        }
        if home {
            self.current = 0;
        }
        if end {
            self.current = self.frames.len().saturating_sub(1);
        }
    }

    fn advance_playback(&mut self, ui: &Ui) {
        let now = ui.input(|i| i.time);
        if !self.playing || self.frames.is_empty() {
            self.last_advance = now;
            return;
        }
        if now - self.last_advance >= 1.0 / self.fps as f64 {
            let at_end = self.current + 1 == self.frames.len();
            if at_end && !self.looping {
                self.playing = false;
            } else if self.frames[(self.current + 1) % self.frames.len()].is_some() {
                // Следующий кадр ещё не загружен — ждём, а не показываем пустоту.
                self.step(1);
            }
            self.last_advance = now;
        }
        ui.ctx().request_repaint();
    }

    fn sync_video(&mut self, ctx: &egui::Context) {
        let t = self.frame_seconds();
        let Some(video) = &mut self.video else { return };
        video.poll(ctx);
        if (self.camera_view || self.inset)
            && let Some(t) = t
        {
            video.request(t);
        }
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui.heading("Облака точек");
        if ui.button("Открыть каталог…").clicked()
            && let Some(dir) = rfd::FileDialog::new().pick_folder()
        {
            self.open(ui.ctx(), dir);
        }
        if let Some(dir) = &self.dir {
            ui.label(RichText::new(short_path(dir)).small());
        }
        if let Some(e) = &self.error {
            ui.colored_label(Color32::LIGHT_RED, e);
        }

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Видео камеры 0…").clicked()
                && let Some(path) = rfd::FileDialog::new().pick_file()
            {
                self.open_video(ui.ctx(), &path);
            }
            if ui.button("Калибровка…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("YAML", &["yaml", "yml"])
                    .pick_file()
            {
                self.load_calib(&path);
            }
        });
        if self.video.is_some() {
            ui.checkbox(&mut self.camera_view, "вид камеры 0 с видео");
            ui.checkbox(&mut self.inset, "видео в углу");
            if self.calib.is_none() {
                ui.label(RichText::new("без калибровки наложение приблизительное").small());
            }
            if self.times.is_empty() && !self.frames.is_empty() {
                ui.label(RichText::new("нет tracks.csv: время по --video-start/--video-step").small());
            }
        }
        if let Some(v) = &self.video
            && let Some(e) = &v.error
        {
            ui.colored_label(Color32::LIGHT_RED, format!("видео: {e}"));
        }

        if self.frames.is_empty() {
            return;
        }
        if self.loaded < self.frames.len() {
            ui.label(format!("загружено {} из {}", self.loaded, self.frames.len()));
        }

        ui.separator();
        let sample = self.samples[self.current];
        ui.label(format!("кадр {} из {} (sample {sample})", self.current + 1, self.frames.len()));
        if let Some(t) = self.frame_seconds() {
            ui.label(format!("время камеры 0: {t:.3} с"));
        }
        match self.current_frame() {
            Some(Ok(f)) => {
                ui.label(format!("точек: {}", f.points.len()));
            }
            Some(Err(e)) => {
                ui.colored_label(Color32::LIGHT_RED, format!("кадр не прочитан: {e}"));
            }
            None => {
                ui.label("загружается…");
            }
        }

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("⏮").clicked() {
                self.playing = false;
                self.step(-1);
            }
            if ui.button(if self.playing { "⏸ пауза" } else { "▶ пуск" }).clicked() {
                self.playing = !self.playing;
            }
            if ui.button("⏭").clicked() {
                self.playing = false;
                self.step(1);
            }
        });
        ui.add(Slider::new(&mut self.fps, 1.0..=120.0).text("кадров/с"));
        ui.checkbox(&mut self.looping, "по кругу");

        ui.separator();
        ui.add(Slider::new(&mut self.point_size, 1.0..=12.0).text("размер точки"));
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.color_mode, ColorMode::File, "цвет файла");
            ui.radio_value(&mut self.color_mode, ColorMode::Depth, "глубина");
        });
        if let Some(cam) = &mut self.camera {
            ui.add(Slider::new(&mut cam.fov_deg, 3.0..=90.0).text("поле зрения, °"));
        }
        if ui.button("Вид из камеры 0").clicked()
            && let Some(Ok(f)) = self.current_frame().cloned()
            && !f.points.is_empty()
        {
            self.fit_view(&f);
        }

        ui.separator();
        ui.label(
            RichText::new(
                "ЛКМ — вращать, ПКМ/СКМ — сдвигать, колесо — приближать.\n\
                 Пробел — пуск/пауза, ←/→ — кадр, Home/End — края.",
            )
            .small(),
        );
    }

    fn timeline(&mut self, ui: &mut Ui) {
        if self.frames.is_empty() {
            return;
        }
        ui.spacing_mut().slider_width = (ui.available_width() - 80.0).max(100.0);
        let last = self.frames.len() - 1;
        let mut idx = self.current;
        if ui.add(Slider::new(&mut idx, 0..=last).show_value(true)).changed() {
            self.playing = false;
            self.current = idx;
        }
    }

    fn point_color(&self, p: &[f32; 3], c: &[u8; 3]) -> Color32 {
        match self.color_mode {
            ColorMode::File => Color32::from_rgb(c[0], c[1], c[2]),
            ColorMode::Depth => depth_color(p[2], self.depth_range),
        }
    }

    fn draw_points(&self, painter: &egui::Painter, mut visible: Vec<(f32, Pos2, Color32)>) {
        // Дальние рисуются первыми, ближние ложатся сверху.
        visible.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut mesh = Mesh::default();
        let size = Vec2::splat(self.point_size);
        for (_, pos, color) in &visible {
            mesh.add_colored_rect(Rect::from_center_size(*pos, size), *color);
        }
        painter.add(Shape::mesh(mesh));
    }

    fn viewport(&mut self, ui: &mut Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, 0.0, Color32::from_gray(18));
        if self.camera_view && self.video.is_some() {
            self.camera_viewport(&painter, rect);
        } else {
            self.orbit_viewport(ui, &response, &painter, rect);
        }
    }

    /// Вид из камеры 0: кадр видео на весь вид и точки, спроецированные через её
    /// интринсики и дисторсию — так видно, на месте ли точка на картинке.
    fn camera_viewport(&self, painter: &egui::Painter, rect: Rect) {
        let video = self.video.as_ref().expect("проверено");
        let [w, h] = video.size;
        let scale = (rect.width() / w as f32).min(rect.height() / h as f32);
        let img = Rect::from_center_size(rect.center(), Vec2::new(w as f32, h as f32) * scale);
        if let Some(tex) = &video.texture {
            painter.image(tex.id(), img, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        }
        let Some(Ok(frame)) = self.current_frame() else { return };
        let fov = self.camera.map_or(30.0, |c| c.fov_deg);
        let focal = 0.5 * h as f64 / (0.5 * (fov as f64).to_radians()).tan();
        let cam0_model = self
            .calib
            .as_ref()
            .and_then(|calib| calib.cameras[0].build().ok().map(|m| (calib.cam_se3_rig[0], m)));
        let visible: Vec<(f32, Pos2, Color32)> = frame
            .points
            .iter()
            .zip(&frame.colors)
            .filter_map(|(p, c)| {
                let world = nalgebra::Point3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                let (px, depth) = match &cam0_model {
                    Some((cam0_se3_rig, model)) => {
                        let pc = *cam0_se3_rig * world;
                        (model.project_point(&pc)?, pc.z)
                    }
                    None => {
                        if world.z <= 0.0 {
                            return None;
                        }
                        let u = focal * world.x / world.z + 0.5 * w as f64;
                        let v = focal * world.y / world.z + 0.5 * h as f64;
                        (nalgebra::Point2::new(u, v), world.z)
                    }
                };
                let pos = img.min + Vec2::new(px.x as f32, px.y as f32) * scale;
                img.contains(pos).then(|| (depth as f32, pos, self.point_color(p, c)))
            })
            .collect();
        let count = visible.len();
        self.draw_points(painter, visible);
        let stamp = match video.shown {
            Some(t) => format!("видео {t:.3} с"),
            None => "видео загружается…".to_string(),
        };
        painter.text(
            rect.left_top() + Vec2::new(8.0, 6.0),
            Align2::LEFT_TOP,
            format!("{count} точек в кадре · {stamp}"),
            FontId::monospace(12.0),
            Color32::LIGHT_GRAY,
        );
    }

    fn orbit_viewport(&mut self, ui: &Ui, response: &egui::Response, painter: &egui::Painter, rect: Rect) {
        let Some(cam) = &mut self.camera else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                if self.frames.is_empty() { "откройте каталог с frame_*.ply" } else { "нет точек" },
                FontId::proportional(16.0),
                Color32::GRAY,
            );
            return;
        };

        if response.dragged_by(PointerButton::Primary) {
            let d = response.drag_delta();
            cam.rotate(d.x, d.y);
        }
        if response.dragged_by(PointerButton::Secondary) || response.dragged_by(PointerButton::Middle) {
            let d = response.drag_delta();
            cam.pan(d.x, d.y, rect.height());
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                cam.zoom((-scroll * 0.002).exp());
            }
        }
        let cam = *cam;

        if let Some(Ok(frame)) = self.current_frame() {
            let view = cam.view();
            let center = rect.center();
            let visible: Vec<(f32, Pos2, Color32)> = frame
                .points
                .iter()
                .zip(&frame.colors)
                .filter_map(|(p, c)| {
                    let (pos, depth) =
                        cam.project(&view, &Point3::new(p[0], p[1], p[2]), center, rect.height())?;
                    rect.contains(pos).then(|| (depth, pos, self.point_color(p, c)))
                })
                .collect();
            let count = visible.len();
            self.draw_points(painter, visible);
            painter.text(
                rect.left_top() + Vec2::new(8.0, 6.0),
                Align2::LEFT_TOP,
                format!("{count} точек в кадре"),
                FontId::monospace(12.0),
                Color32::GRAY,
            );
        }

        if self.inset
            && let Some(video) = &self.video
            && let Some(tex) = &video.texture
        {
            let [w, h] = video.size;
            let width = (rect.width() * 0.28).min(480.0);
            let size = Vec2::new(width, width * h as f32 / w as f32);
            let inset = Rect::from_min_size(rect.right_top() + Vec2::new(-size.x - 8.0, 8.0), size);
            painter.image(tex.id(), inset, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            painter.rect_stroke(inset, 0.0, (1.0, Color32::GRAY), egui::StrokeKind::Outside);
        }
    }
}

impl eframe::App for ViewerApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.drain_loader();
        self.handle_keys(ui);
        self.advance_playback(ui);
        self.sync_video(ui.ctx());
        Panel::left("controls").min_size(240.0).show(ui, |ui| self.controls(ui));
        Panel::bottom("timeline").show(ui, |ui| self.timeline(ui));
        CentralPanel::default().show(ui, |ui| self.viewport(ui));
    }
}

/// Последние две части пути — полный путь в панели не помещается.
fn short_path(path: &Path) -> String {
    let parts: Vec<_> = path.components().rev().take(2).collect();
    let tail: PathBuf = parts.into_iter().rev().collect();
    format!("…/{}", tail.display())
}

/// Viridis по пяти опорным цветам.
fn depth_color(z: f32, (lo, hi): (f32, f32)) -> Color32 {
    const STOPS: [[f32; 3]; 5] = [
        [68.0, 1.0, 84.0],
        [59.0, 82.0, 139.0],
        [33.0, 145.0, 140.0],
        [94.0, 201.0, 98.0],
        [253.0, 231.0, 37.0],
    ];
    let t = ((z - lo) / (hi - lo)).clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i = (t.floor() as usize).min(STOPS.len() - 2);
    let f = t - i as f32;
    let mix = |k: usize| (STOPS[i][k] * (1.0 - f) + STOPS[i + 1][k] * f) as u8;
    Color32::from_rgb(mix(0), mix(1), mix(2))
}
