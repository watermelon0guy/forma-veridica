//! Вкладка «Просмотр 3D»: воспроизведение последовательности `frame_*.ply`,
//! аналитические раскраски (`Цвет`, `Глубина Z`, `σ_3D`, `Уверенность`, `|ΔX|`),
//! 3D-траектории по `track_id`, выбор точки кликом, наложение на кадр любой камеры `0..N-1`
//! и кликабельная полоса метрик из `summary.yaml`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use eframe::egui::{
    self, Align, Align2, Color32, ComboBox, CornerRadius, Frame, Key, Layout, Margin, Mesh,
    PointerButton, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, pos2,
    vec2,
};
use lib_cv::calibration::{CalibrationBundle, load_calibration_bundle};
use lib_pipeline::config::CameraConfig;
use lib_pipeline::summary::ReconstructionSummary;
use lib_ui::icons::{Icon, ghost_icon_button, icon_button};
use lib_ui::scene3d::{
    OrbitCamera, ViewPreset, draw_colorbar_hud, draw_orientation_gizmo, draw_segment_3d,
    draw_world_axes, draw_xz_grid, handle_orbit_input, inferno_like, nice_grid_step_mm, viridis,
};
use lib_ui::summary_view::draw_sparkline_opt;
use lib_ui::theme::{
    Palette, caption, card_compact, card_title, dashed_separator, draw_corner_ticks, font_mono,
    font_semibold, full_canvas_placeholder, heading, inspector_section_label, kv_row, muted,
    precision_slider_row_f32,
    precision_slider_row_usize, precision_slider_usize, primary_button, secondary_button,
    segment_button, segmented_track, toggle_chip,
};
use lib_ui::toast::ToastManager;
use lib_ui::video_async::AsyncVideoPlayer;
use nalgebra::Point3;

use crate::ply::{Frame as PlyFrame, list_frames, load_frame, load_sample_times};

enum Loaded {
    Times(HashMap<u64, f64>),
    Summary(Box<Option<ReconstructionSummary>>),
    Frame(usize, Result<PlyFrame, String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    File,
    Depth,
    Sigma3d,
    Confidence,
    Displacement,
}

impl ColorMode {
    fn label(self) -> &'static str {
        match self {
            Self::File => "Цвет кадра",
            Self::Depth => "Глубина Z",
            Self::Sigma3d => "Погрешность σ_3D",
            Self::Confidence => "Уверенность",
            Self::Displacement => "Смещение |ΔX|",
        }
    }

    /// Пояснение величины и палитры для инспектора.
    fn meaning(self) -> Option<&'static str> {
        match self {
            Self::File => None,
            Self::Depth => Some("Координата Z в СК камеры 0 · фиолет. → жёлтый"),
            Self::Sigma3d => Some("Оценка σ_3D триангуляции · синий → красный"),
            Self::Confidence => Some("Уверенность трека [0..1] · фиолет. → жёлтый"),
            Self::Displacement => Some("|X(t) - X(t0)| от старта трека · синий → красный"),
        }
    }
}

/// Режим шкалы цвета для числовых раскрасок (`|ΔX|`, `σ_3D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorScaleMode {
    /// Единая шкала по всей загруженной последовательности.
    #[default]
    AllFrames,
    /// Динамическая автошкала по текущему кадру (обновляется при смене кадра).
    CurrentFrame,
    /// Ручной диапазон (Мин / Макс).
    Manual,
}

impl ColorScaleMode {
    /// Подпись сегмента переключателя шкалы.
    fn label(self) -> &'static str {
        match self {
            Self::AllFrames => "Все кадры",
            Self::CurrentFrame => "Кадр",
            Self::Manual => "Вручную",
        }
    }

    /// Подсказка сегмента переключателя шкалы.
    fn hint(self) -> &'static str {
        match self {
            Self::AllFrames => {
                "Единая шкала по всей записи (0..p98 для |ΔX|, p2..p98 для σ_3D) — цвета сопоставимы между кадрами"
            }
            Self::CurrentFrame => {
                "Автошкала по текущему кадру (p2..p98), обновляется при смене кадра"
            }
            Self::Manual => "Зафиксировать пользовательские границы Мин и Макс",
        }
    }

    /// Суффикс заголовка колорбара с источником шкалы.
    fn title_suffix(self) -> &'static str {
        match self {
            Self::AllFrames => "все кадры",
            Self::CurrentFrame => "кадр",
            Self::Manual => "вручную",
        }
    }
}

/// Минимальный размах шкалы (мм): защита от деления на ноль.
const SCALE_MIN_SPAN: f32 = 1e-4;
/// Порог «нулевого» смещения (мм).
const DISP_ZERO_EPS: f32 = 1e-4;
/// Минимальный прирост числа загруженных кадров для пересчёта глобальной шкалы.
const SCALE_RELOAD_STRIDE_FRAMES: usize = 64;
/// Число равномерно выбранных кадров для единой шкалы.
const SCALE_SAMPLE_FRAMES: usize = 256;
/// Число точек, берущихся из одного выбранного кадра.
const SCALE_SAMPLE_FRAME_POINTS: usize = 256;

/// Число знаков после запятой для шкалы с характерным масштабом `scale` (мм).
fn scale_decimals(scale: f32) -> usize {
    if scale < 0.01 {
        4
    } else if scale < 0.1 {
        3
    } else if scale < 10.0 {
        2
    } else {
        1
    }
}

/// Значение границы шкалы без `-0.0`, почти нуля и не-finite значений.
fn clean_scale_value(v: f32) -> f32 {
    if !v.is_finite() || v.abs() < 1e-9 {
        0.0
    } else {
        v
    }
}

/// Подпись значения шкалы в мм с адаптивной точностью.
fn format_scale_mm(v: f32) -> String {
    let v = clean_scale_value(v);
    if v == 0.0 {
        return "0".to_owned();
    }
    let decimals = scale_decimals(v.abs());
    format!("{v:.decimals$}")
}

/// Число знаков после запятой, чтобы различить границы с размахом `span`:
/// например, `span = 0.05` даёт 2 знака (`10.00` / `10.05`).
fn scale_pair_decimals(span: f32) -> usize {
    if !span.is_finite() || span <= 0.0 {
        return 1;
    }
    let decimals = (-span.log10()).ceil();
    (decimals as i32).clamp(1, 6) as usize
}

/// Подписи нижней и верхней границ шкалы (мм) с согласованным числом знаков.
fn format_scale_pair(lo: f32, hi: f32) -> (String, String) {
    let lo = clean_scale_value(lo);
    let hi = clean_scale_value(hi);
    let span = (hi - lo).abs();
    let decimals = if span < 1e-6 {
        scale_decimals(lo.abs().max(hi.abs()))
    } else {
        scale_pair_decimals(span)
    };
    let fmt = |v: f32| {
        if v == 0.0 {
            "0".to_owned()
        } else {
            format!("{v:.decimals$}")
        }
    };
    (fmt(lo), fmt(hi))
}

/// Приводит ручные границы шкалы к допустимому виду: `lo >= 0`, `hi >= lo + 1e-4`.
fn normalize_manual_scale(range: &mut (f32, f32)) {
    if !range.0.is_finite() || range.0 < 0.0 {
        range.0 = 0.0;
    }
    if !range.1.is_finite() || range.1 < range.0 + SCALE_MIN_SPAN {
        range.1 = range.0 + SCALE_MIN_SPAN;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimelineMetric {
    PlyPoints,
    EpipolarP95,
}

/// Опции запуска просмотрщика (из CLI `forma-veridica view` или автоподхвата).
#[derive(Debug, Clone, Default)]
pub struct ViewerLaunchOptions {
    pub dir: Option<PathBuf>,
    pub fps: f32,
    pub start: usize,
    pub video: Option<PathBuf>,
    pub calib: Option<PathBuf>,
    pub video_start: f64,
    pub video_step: f64,
    pub video_on: bool,
}

/// Выбранная точка в 3D (по `track_id` если есть, иначе по индексу вершины).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectedPoint {
    Track(u64),
    Vertex(usize),
}

struct ProjectedPoint {
    depth: f32,
    pos: Pos2,
    color: Color32,
    vertex_idx: usize,
    track_id: Option<u64>,
}

pub struct ViewerTab {
    pub dir: Option<PathBuf>,
    pub samples: Vec<u64>,
    pub frames: Vec<Option<Result<PlyFrame, String>>>,
    pub loaded: usize,
    rx: Option<Receiver<Loaded>>,
    pub times: HashMap<u64, f64>,
    pub summary: Option<ReconstructionSummary>,

    /// Самая ранняя известная 3D-позиция трека: `track_id -> (frame_idx, [x, y, z])`.
    anchor_by_track: HashMap<u64, (usize, [f32; 3])>,
    /// Поколение якорей: растёт, когда трек получает более ранний якорный кадр.
    anchor_generation: u64,
    /// Полная история треков для отрисовки 3D-траекторий: `track_id -> Vec<(frame_idx, [x, y, z])>`.
    track_history: HashMap<u64, Vec<(usize, [f32; 3])>>,
    /// Треки, получившие новые точки и требующие инкрементальной сортировки.
    dirty_tracks: HashSet<u64>,

    pub current: usize,
    pub playing: bool,
    pub fps: f32,
    pub looping: bool,
    last_advance: f64,

    pub camera: Option<OrbitCamera>,
    pub scene_center: Point3<f32>,
    pub scene_radius: f32,
    pub point_size: f32,
    pub color_mode: ColorMode,
    pub depth_range: (f32, f32),
    pub sigma_range: (f32, f32),
    pub disp_range: (f32, f32),
    pub disp_scale_mode: ColorScaleMode,
    pub sigma_scale_mode: ColorScaleMode,
    /// Ключ кэша единой шкалы |ΔX|: (загружено кадров, загрузка завершена, поколение якорей).
    disp_all_cache: Option<(usize, bool, u64)>,
    /// Есть ли ненулевой сигнал в единой шкале |ΔX| (иначе пересчитываем заново).
    disp_all_has_signal: bool,
    /// Ключ кэша единой шкалы σ_3D: (загружено кадров, загрузка завершена).
    sigma_all_cache: Option<(usize, bool)>,
    /// Есть ли сигнал σ_3D в единой шкале (иначе пересчитываем заново).
    sigma_all_has_signal: bool,
    /// Ключ кэша автошкалы |ΔX| кадра: (кадр, кадр загружен, поколение якорей).
    disp_frame_cache: Option<(usize, bool, u64)>,
    /// Ключ кэша автошкалы σ_3D кадра: (кадр, кадр загружен).
    sigma_frame_cache: Option<(usize, bool)>,
    pub show_axes: bool,
    pub show_grid: bool,
    pub show_all_trails: bool,
    pub trail_len: usize,
    selected: Option<SelectedPoint>,
    show_metric_strip: bool,
    timeline_metric: TimelineMetric,

    pub video: Option<AsyncVideoPlayer>,
    /// Видеофайлы и стартовые офсеты синхронизации всех камер эксперимента `0..N-1`.
    pub camera_videos: Vec<CameraConfig>,
    loaded_video_cam: Option<usize>,
    loaded_video_path: Option<PathBuf>,
    pub local_calib: Option<Arc<CalibrationBundle>>,
    /// Индекс камеры калибровки для проекции и вида «Из камеры i».
    pub projection_cam_idx: usize,
    pub video_start: f64,
    pub video_step: f64,
    pub camera_view: bool,
    pub inset: bool,
    pub error: Option<String>,
}

impl Default for ViewerTab {
    fn default() -> Self {
        Self {
            dir: None,
            samples: Vec::new(),
            frames: Vec::new(),
            loaded: 0,
            rx: None,
            times: HashMap::new(),
            summary: None,
            anchor_by_track: HashMap::new(),
            anchor_generation: 0,
            track_history: HashMap::new(),
            dirty_tracks: HashSet::new(),
            current: 0,
            playing: false,
            fps: 30.0,
            looping: true,
            last_advance: 0.0,
            camera: None,
            scene_center: Point3::new(0.0, 0.0, 200.0),
            scene_radius: 150.0,
            point_size: 3.0,
            color_mode: ColorMode::File,
            depth_range: (0.0, 1.0),
            sigma_range: (0.0, 0.1),
            disp_range: (0.0, 1.0),
            disp_scale_mode: ColorScaleMode::AllFrames,
            sigma_scale_mode: ColorScaleMode::AllFrames,
            disp_all_cache: None,
            disp_all_has_signal: false,
            sigma_all_cache: None,
            sigma_all_has_signal: false,
            disp_frame_cache: None,
            sigma_frame_cache: None,
            show_axes: true,
            show_grid: true,
            show_all_trails: false,
            trail_len: 20,
            selected: None,
            show_metric_strip: true,
            timeline_metric: TimelineMetric::PlyPoints,
            video: None,
            camera_videos: Vec::new(),
            loaded_video_cam: None,
            loaded_video_path: None,
            local_calib: None,
            projection_cam_idx: 0,
            video_start: 0.0,
            video_step: 1.0,
            camera_view: false,
            inset: true,
            error: None,
        }
    }
}

impl ViewerTab {
    pub fn apply_launch_options(
        &mut self,
        ctx: &egui::Context,
        opts: ViewerLaunchOptions,
        toasts: &mut ToastManager,
    ) {
        if opts.fps > 0.0 {
            self.fps = opts.fps;
        }
        self.current = opts.start;
        self.video_start = opts.video_start;
        self.video_step = opts.video_step.max(1e-6);

        if let Some(calib_path) = opts.calib {
            self.load_calib(&calib_path, toasts);
        }
        if let Some(video_path) = opts.video {
            self.set_camera_video(ctx, 0, &video_path, toasts);
            self.camera_view = opts.video_on && self.video.is_some();
        }
        if let Some(dir) = opts.dir {
            self.open_dir_at(ctx, dir, opts.start, false, toasts);
        }
    }

    /// Открывает каталог облаков и подключает видео всех камер эксперимента (с их офсетами).
    pub fn open_dataset(
        &mut self,
        ctx: &egui::Context,
        dir: PathBuf,
        cameras: Vec<CameraConfig>,
        summary: Option<ReconstructionSummary>,
        toasts: &mut ToastManager,
    ) {
        self.camera_videos = cameras;
        self.loaded_video_cam = None;
        self.loaded_video_path = None;
        self.video = None;
        self.projection_cam_idx = 0;
        self.current = 0;
        self.open_dir(ctx, dir, toasts);
        self.ensure_video_for_selected_camera(ctx, toasts);
        if summary.is_some() {
            self.summary = summary;
        }
    }

    /// Обновляет пути и офсеты камер из Реконструкции (если датасет связан с проектом).
    pub fn sync_camera_configs(&mut self, cameras: &[CameraConfig]) {
        if cameras.is_empty() || self.camera_videos.is_empty() {
            return;
        }
        let paths_match = self.camera_videos.len() == cameras.len()
            && self
                .camera_videos
                .iter()
                .zip(cameras.iter())
                .all(|(a, b)| a.video_path == b.video_path);
        if paths_match {
            for (dst, src) in self.camera_videos.iter_mut().zip(cameras.iter()) {
                dst.start_time_in_seconds = src.start_time_in_seconds;
            }
        }
    }

    pub fn open_dir(&mut self, ctx: &egui::Context, dir: PathBuf, toasts: &mut ToastManager) {
        self.open_dir_at(ctx, dir, 0, false, toasts);
    }

    /// Открывает новый каталог облаков вручную (с очисткой видео прошлого датасета).
    pub fn open_dir_fresh(&mut self, ctx: &egui::Context, dir: PathBuf, toasts: &mut ToastManager) {
        self.open_dir_at(ctx, dir, 0, true, toasts);
    }

    fn open_dir_at(
        &mut self,
        ctx: &egui::Context,
        dir: PathBuf,
        start_idx: usize,
        clear_videos: bool,
        toasts: &mut ToastManager,
    ) {
        let list = match list_frames(&dir) {
            Ok(list) => list,
            Err(e) => {
                self.error = Some(e.clone());
                toasts.error("Не удалось открыть каталог облаков", e);
                return;
            }
        };
        if clear_videos {
            self.camera_videos.clear();
            self.video = None;
            self.loaded_video_cam = None;
            self.loaded_video_path = None;
            self.camera_view = false;
        }
        let start = start_idx.min(list.len() - 1);
        self.dir = Some(dir.clone());
        self.samples = list.iter().map(|(n, _)| *n).collect();
        self.frames = vec![None; list.len()];
        self.loaded = 0;
        self.times.clear();
        self.summary = None;
        self.anchor_by_track.clear();
        self.anchor_generation = 0;
        self.track_history.clear();
        self.dirty_tracks.clear();
        self.selected = None;
        self.current = start;
        self.playing = false;
        self.camera = None;
        self.sigma_range = (0.0, 0.1);
        self.disp_range = (0.0, 1.0);
        self.disp_scale_mode = ColorScaleMode::AllFrames;
        self.sigma_scale_mode = ColorScaleMode::AllFrames;
        self.disp_all_cache = None;
        self.disp_all_has_signal = false;
        self.sigma_all_cache = None;
        self.sigma_all_has_signal = false;
        self.disp_frame_cache = None;
        self.sigma_frame_cache = None;
        self.error = None;

        let (tx, rx) = channel();
        self.rx = Some(rx);
        let ctx_bg = ctx.clone();
        let paths: Vec<PathBuf> = list.into_iter().map(|(_, p)| p).collect();
        std::thread::spawn(move || {
            if tx.send(Loaded::Times(load_sample_times(&dir))).is_err() {
                return;
            }
            let summary = ReconstructionSummary::load_yaml(&dir.join("summary.yaml")).ok();
            if tx.send(Loaded::Summary(Box::new(summary))).is_err() {
                return;
            }
            let order = std::iter::once(start).chain((0..paths.len()).filter(|&i| i != start));
            for (n, i) in order.enumerate() {
                if tx.send(Loaded::Frame(i, load_frame(&paths[i]))).is_err() {
                    return;
                }
                if n % 16 == 0 {
                    ctx_bg.request_repaint();
                }
            }
            ctx_bg.request_repaint();
        });
    }

    /// Назначает видеофайл конкретной камере `cam_idx` и при необходимости открывает его.
    pub fn set_camera_video(
        &mut self,
        ctx: &egui::Context,
        cam_idx: usize,
        path: &Path,
        toasts: &mut ToastManager,
    ) {
        while self.camera_videos.len() <= cam_idx {
            self.camera_videos.push(CameraConfig {
                video_path: PathBuf::new(),
                start_time_in_seconds: 0.0,
            });
        }
        self.camera_videos[cam_idx].video_path = path.to_path_buf();
        if self.projection_cam_idx == cam_idx {
            self.loaded_video_cam = None;
            self.loaded_video_path = None;
            self.ensure_video_for_selected_camera(ctx, toasts);
        }
    }

    /// Открывает видеофайл для текущей выбранной камеры (удобно для Drag & Drop).
    pub fn open_video_for_current_camera(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        toasts: &mut ToastManager,
    ) {
        let idx = self.projection_cam_idx;
        self.set_camera_video(ctx, idx, path, toasts);
    }

    /// Гарантирует, что в `self.video` открыто видео именно текущей выбранной камеры
    /// (и никогда не подставляется чужое видео другой камеры).
    fn ensure_video_for_selected_camera(&mut self, ctx: &egui::Context, toasts: &mut ToastManager) {
        let cam_idx = self.projection_cam_idx;
        let target_path = self
            .camera_videos
            .get(cam_idx)
            .map(|c| c.video_path.clone())
            .filter(|p| !p.as_os_str().is_empty());

        if self.loaded_video_cam == Some(cam_idx) && self.loaded_video_path == target_path {
            return;
        }

        self.video = None;
        self.loaded_video_cam = Some(cam_idx);
        self.loaded_video_path = target_path.clone();

        let Some(path) = target_path else {
            return;
        };
        let init_t = self.video_seconds_for_camera(cam_idx).unwrap_or(0.0);
        match AsyncVideoPlayer::open(&path, init_t, format!("viewer_video_cam_{cam_idx}"), ctx) {
            Ok(v) => {
                self.video = Some(v);
                self.error = None;
            }
            Err(e) => {
                let msg = format!("видео камеры {cam_idx}: {e}");
                self.error = Some(msg.clone());
                toasts.error("Ошибка открытия видео", msg);
            }
        }
    }

    /// Есть ли хоть одно назначенное видео среди камер.
    fn has_any_video(&self) -> bool {
        self.camera_videos
            .iter()
            .any(|c| !c.video_path.as_os_str().is_empty())
    }

    /// Время текущего сэмпла в шкале PTS выбранной камеры `cam_idx`
    /// с учётом относительного сдвига синхронизации `offset_k - offset_0`.
    fn video_seconds_for_camera(&self, cam_idx: usize) -> Option<f64> {
        let t0 = self.frame_seconds()?;
        let off0 = self
            .camera_videos
            .first()
            .map(|c| c.start_time_in_seconds)
            .unwrap_or(0.0);
        let off_k = self
            .camera_videos
            .get(cam_idx)
            .map(|c| c.start_time_in_seconds)
            .unwrap_or(off0);
        Some((t0 + (off_k - off0)).max(0.0))
    }

    pub fn load_calib(&mut self, path: &Path, toasts: &mut ToastManager) {
        match load_calibration_bundle(path) {
            Ok(b) => {
                self.local_calib = Some(Arc::new(b));
                self.projection_cam_idx = 0;
                self.error = None;
                toasts.success(format!(
                    "Калибровка для 3D-просмотра загружена: {}",
                    path.display()
                ));
            }
            Err(e) => {
                let msg = format!("калибровка: {e}");
                self.error = Some(msg.clone());
                toasts.error("Ошибка загрузки калибровки", msg);
            }
        }
    }

    fn index_loaded_frame(&mut self, frame_idx: usize, f: &PlyFrame) {
        let mut anchor_moved = false;
        for (pt, tid_opt) in f.points.iter().zip(f.track_ids.iter()) {
            let Some(tid) = *tid_opt else { continue };
            self.anchor_by_track
                .entry(tid)
                .and_modify(|(prev_idx, prev_pt)| {
                    if frame_idx < *prev_idx {
                        *prev_idx = frame_idx;
                        *prev_pt = *pt;
                        anchor_moved = true;
                    }
                })
                .or_insert((frame_idx, *pt));
            self.track_history.entry(tid).or_default().push((frame_idx, *pt));
            self.dirty_tracks.insert(tid);
        }
        if anchor_moved {
            self.anchor_generation += 1;
        }
    }

    fn ensure_track_sorted(&mut self, tid: u64) {
        if self.dirty_tracks.remove(&tid)
            && let Some(hist) = self.track_history.get_mut(&tid)
        {
            hist.sort_unstable_by_key(|(idx, _)| *idx);
        }
    }

    fn ensure_all_dirty_sorted(&mut self) {
        for tid in self.dirty_tracks.drain() {
            if let Some(hist) = self.track_history.get_mut(&tid) {
                hist.sort_unstable_by_key(|(idx, _)| *idx);
            }
        }
    }

    fn drain_loader(&mut self) {
        let Some(rx) = self.rx.take() else { return };
        let mut open = true;
        while open {
            match rx.try_recv() {
                Ok(Loaded::Frame(i, frame)) => {
                    if let Ok(f) = &frame {
                        if self.camera.is_none() && !f.points.is_empty() {
                            self.fit_view(f);
                        }
                        self.index_loaded_frame(i, f);
                    } else if let Err(e) = &frame {
                        log::warn!("кадр {}: {e}", self.samples[i]);
                    }
                    self.frames[i] = Some(frame);
                    self.loaded += 1;
                }
                Ok(Loaded::Times(t)) => self.times = t,
                Ok(Loaded::Summary(boxed)) => {
                    let s = *boxed;
                    if s.is_some() {
                        self.summary = s;
                    }
                }
                Err(TryRecvError::Empty) => {
                    self.rx = Some(rx);
                    return;
                }
                Err(TryRecvError::Disconnected) => {
                    open = false;
                    self.ensure_all_dirty_sorted();
                }
            }
        }
    }

    fn fit_view(&mut self, f: &PlyFrame) {
        let median = |axis: usize| {
            let mut v: Vec<f32> = f.points.iter().map(|p| p[axis]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let target = Point3::new(median(0), median(1), median(2));
        let fov = self.camera.map_or(30.0, |c| c.fov_deg);
        self.camera = Some(OrbitCamera::looking_from(Point3::origin(), target, fov));
        self.scene_center = target;

        let mut z: Vec<f32> = f.points.iter().map(|p| p[2]).collect();
        z.sort_by(f32::total_cmp);
        let lo = z[z.len() * 2 / 100];
        let hi = z[(z.len() * 98 / 100).min(z.len() - 1)];
        self.depth_range = (lo, hi.max(lo + 1e-3));

        let mut max_r2 = 0.0f32;
        for pt in &f.points {
            let dx = pt[0] - target.x;
            let dy = pt[1] - target.y;
            let dz = pt[2] - target.z;
            max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
        }
        self.scene_radius = max_r2.sqrt().max(30.0);
    }

    /// Синхронизирует шкалу активной числовой раскраски с режимом и загруженными кадрами.
    fn sync_active_color_scale(&mut self) {
        let loaded = self.loaded;
        let finished = self.rx.is_none();
        let current_frame_ready = self.current_frame().is_some();
        match self.color_mode {
            ColorMode::File | ColorMode::Depth | ColorMode::Confidence => {}
            ColorMode::Displacement => match self.disp_scale_mode {
                ColorScaleMode::AllFrames => {
                    // Автошкала кадра недействительна вне своего режима.
                    self.disp_frame_cache = None;
                    if self.disp_all_frames_scale_is_stale(loaded, finished) {
                        self.recompute_disp_all_frames_range();
                        self.disp_all_cache = Some((loaded, finished, self.anchor_generation));
                    }
                }
                ColorScaleMode::CurrentFrame => {
                    self.disp_all_cache = None;
                    let key = (self.current, current_frame_ready, self.anchor_generation);
                    if self.disp_frame_cache != Some(key) {
                        self.recompute_disp_current_range();
                        self.disp_frame_cache = Some(key);
                    }
                }
                ColorScaleMode::Manual => {
                    // Ручные границы никогда не перезаписываются автоматически.
                    self.disp_all_cache = None;
                    self.disp_frame_cache = None;
                }
            },
            ColorMode::Sigma3d => match self.sigma_scale_mode {
                ColorScaleMode::AllFrames => {
                    self.sigma_frame_cache = None;
                    if Self::all_frames_scale_is_stale(
                        self.sigma_all_cache,
                        loaded,
                        finished,
                        self.sigma_all_has_signal,
                    ) {
                        self.recompute_sigma_all_frames_range();
                        self.sigma_all_cache = Some((loaded, finished));
                    }
                }
                ColorScaleMode::CurrentFrame => {
                    self.sigma_all_cache = None;
                    let key = (self.current, current_frame_ready);
                    if self.sigma_frame_cache != Some(key) {
                        self.recompute_sigma_current_range();
                        self.sigma_frame_cache = Some(key);
                    }
                }
                ColorScaleMode::Manual => {
                    self.sigma_all_cache = None;
                    self.sigma_frame_cache = None;
                }
            },
        }
    }

    /// Устарел ли кэш единой шкалы |ΔX| с учётом поколения якорей.
    fn disp_all_frames_scale_is_stale(&self, loaded: usize, finished: bool) -> bool {
        match self.disp_all_cache {
            Some((cached_loaded, cached_finished, cached_generation))
                if cached_generation == self.anchor_generation =>
            {
                Self::all_frames_scale_is_stale(
                    Some((cached_loaded, cached_finished)),
                    loaded,
                    finished,
                    self.disp_all_has_signal,
                )
            }
            _ => true,
        }
    }

    /// Устарел ли кэш единой шкалы по всем загруженным кадрам.
    ///
    /// `has_signal` показывает, что в шкале уже есть данные: пока их нет, шкала
    /// считается неоткалиброванной и пересчитывается при каждом приросте кадров.
    fn all_frames_scale_is_stale(
        cache: Option<(usize, bool)>,
        loaded: usize,
        finished: bool,
        has_signal: bool,
    ) -> bool {
        let Some((cached_loaded, cached_finished)) = cache else {
            return true;
        };
        if finished {
            // Завершение загрузки фиксирует итоговую шкалу по всей записи.
            return !cached_finished || cached_loaded != loaded;
        }
        if cached_loaded == loaded {
            return false;
        }
        if cached_loaded > loaded {
            return true;
        }
        loaded.saturating_sub(cached_loaded) >= SCALE_RELOAD_STRIDE_FRAMES || !has_signal
    }

    /// Равномерно выбирает до `SCALE_SAMPLE_FRAMES` загруженных `Ok`-кадров (первый и
    /// последний включены) и до `SCALE_SAMPLE_FRAME_POINTS` точек из каждого кадра
    /// со смещением по номеру кадра.
    fn sample_all_frames_scale(
        frames: &[Option<Result<PlyFrame, String>>],
        mut value_at: impl FnMut(&PlyFrame, usize) -> Option<f32>,
    ) -> Vec<f32> {
        let ok_indices: Vec<usize> = frames
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| matches!(slot, Some(Ok(_))).then_some(i))
            .collect();
        if ok_indices.is_empty() {
            return Vec::new();
        }
        let frame_count = ok_indices.len();
        let take_frames = frame_count.min(SCALE_SAMPLE_FRAMES);
        let mut vals = Vec::with_capacity(take_frames * SCALE_SAMPLE_FRAME_POINTS);
        for t in 0..take_frames {
            let pos = if take_frames > 1 {
                t * (frame_count - 1) / (take_frames - 1)
            } else {
                0
            };
            let frame_idx = ok_indices[pos];
            let Some(Ok(f)) = &frames[frame_idx] else {
                continue;
            };
            let n = f.points.len();
            if n == 0 {
                continue;
            }
            let step = n.div_ceil(SCALE_SAMPLE_FRAME_POINTS).max(1);
            let offset = (frame_idx * 7) % step;
            for k in (offset..n).step_by(step).take(SCALE_SAMPLE_FRAME_POINTS) {
                if let Some(v) = value_at(f, k)
                    && v.is_finite()
                {
                    vals.push(v);
                }
            }
        }
        vals
    }

    /// Процентиль отсортированного ряда: индекс `len * percent / 100`.
    fn percentile_sorted(sorted: &[f32], percent: usize) -> f32 {
        let idx = (sorted.len() * percent / 100).min(sorted.len() - 1);
        sorted[idx]
    }

    /// Единая шкала |ΔX| по всем загруженным кадрам: `0..p98`.
    fn recompute_disp_all_frames_range(&mut self) {
        let anchors = &self.anchor_by_track;
        let vals = Self::sample_all_frames_scale(&self.frames, |f, k| {
            let tid = f.track_ids.get(k).copied().flatten()?;
            let (_, p0) = anchors.get(&tid)?;
            let pt = f.points.get(k)?;
            Some(Self::displacement_from_anchor(pt, p0))
        });
        if vals.is_empty() {
            self.disp_all_has_signal = false;
            return;
        }
        let mut sorted = vals;
        sorted.sort_unstable_by(f32::total_cmp);
        let p98 = Self::percentile_sorted(&sorted, 98);
        self.disp_all_has_signal = p98 > DISP_ZERO_EPS;
        self.disp_range = (0.0, p98.max(1e-3));
    }

    /// Автошкала |ΔX| по текущему кадру: `p2..p98`, нулевой кадр — чистый `0..0.01`.
    fn recompute_disp_current_range(&mut self) {
        let mut vals: Vec<f32> = Vec::new();
        if let Some(Ok(f)) = self.current_frame() {
            for (pt, tid) in f.points.iter().zip(f.track_ids.iter()) {
                if let Some(d) = self.point_displacement(pt, *tid) {
                    vals.push(d);
                }
            }
        }
        if vals.is_empty() {
            self.disp_range = (0.0, 0.01);
            return;
        }
        vals.sort_unstable_by(f32::total_cmp);
        let p2 = Self::percentile_sorted(&vals, 2);
        let p98 = Self::percentile_sorted(&vals, 98);
        if p98 <= DISP_ZERO_EPS {
            // Кадр 0: смещения нулевые — не оставляем диапазон с другого кадра.
            self.disp_range = (0.0, 0.01);
        } else {
            let lo = if p2 < DISP_ZERO_EPS { 0.0 } else { p2 };
            self.disp_range = (lo, p98.max(lo + SCALE_MIN_SPAN));
        }
    }

    /// Единая шкала σ_3D по всем загруженным кадрам: `p2..p98`.
    fn recompute_sigma_all_frames_range(&mut self) {
        let vals = Self::sample_all_frames_scale(&self.frames, |f, k| {
            f.sigma_3d_mm.get(k).copied().flatten()
        });
        if vals.is_empty() {
            self.sigma_all_has_signal = false;
            self.sigma_range = (0.0, 0.1);
            return;
        }
        let mut sorted = vals;
        sorted.sort_unstable_by(f32::total_cmp);
        let lo = Self::percentile_sorted(&sorted, 2);
        let hi = Self::percentile_sorted(&sorted, 98);
        self.sigma_all_has_signal = true;
        self.sigma_range = (lo, hi.max(lo + SCALE_MIN_SPAN));
    }

    /// Автошкала σ_3D по текущему кадру: `p2..p98`.
    fn recompute_sigma_current_range(&mut self) {
        let vals: Vec<f32> = match self.current_frame() {
            Some(Ok(f)) => f.sigma_3d_mm.iter().copied().flatten().collect(),
            _ => Vec::new(),
        };
        if vals.is_empty() {
            self.sigma_range = (0.0, 0.1);
            return;
        }
        let mut sorted = vals;
        sorted.sort_unstable_by(f32::total_cmp);
        let lo = Self::percentile_sorted(&sorted, 2);
        let hi = Self::percentile_sorted(&sorted, 98);
        self.sigma_range = (lo, hi.max(lo + SCALE_MIN_SPAN));
    }

    /// Длина смещения точки от её позиции в самом раннем кадре трека.
    fn displacement_from_anchor(pt: &[f32; 3], p0: &[f32; 3]) -> f32 {
        let dx = pt[0] - p0[0];
        let dy = pt[1] - p0[1];
        let dz = pt[2] - p0[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    fn point_displacement(&self, pt: &[f32; 3], tid: Option<u64>) -> Option<f32> {
        let tid = tid?;
        let &(_, p0) = self.anchor_by_track.get(&tid)?;
        Some(Self::displacement_from_anchor(pt, &p0))
    }

    fn current_frame(&self) -> Option<&Result<PlyFrame, String>> {
        self.frames.get(self.current)?.as_ref()
    }

    fn frame_seconds(&self) -> Option<f64> {
        let sample = *self.samples.get(self.current)?;
        if let Some(t) = self.times.get(&sample) {
            return Some(*t);
        }
        if let Some(Ok(f)) = self.current_frame()
            && let Some(pts) = f.pts_micros_comment
        {
            return Some(pts as f64 / 1e6);
        }
        let fps = self.video.as_ref()?.meta.fps as f64;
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
        if ui.ctx().egui_wants_keyboard_input() || self.frames.is_empty() {
            return;
        }
        let (space, left, right, home, end, esc) = ui.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::Home),
                i.key_pressed(Key::End),
                i.key_pressed(Key::Escape),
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
        if esc {
            self.selected = None;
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
                self.step(1);
            }
            self.last_advance = now;
        }
        ui.ctx().request_repaint();
    }

    fn sync_video(&mut self, ctx: &egui::Context) {
        let t = self.video_seconds_for_camera(self.projection_cam_idx);
        let Some(video) = &mut self.video else { return };
        video.poll(ctx);
        if (self.camera_view || self.inset)
            && let Some(t) = t
        {
            video.request_time_if_changed(t);
        }
    }

    fn point_color(
        &self,
        pt: &[f32; 3],
        col: &[u8; 3],
        conf: f32,
        sigma: Option<f32>,
        tid: Option<u64>,
    ) -> Color32 {
        match self.color_mode {
            ColorMode::File => Color32::from_rgb(col[0], col[1], col[2]),
            ColorMode::Depth => {
                let (lo, hi) = self.depth_range;
                let t = ((pt[2] - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
                viridis(t)
            }
            ColorMode::Sigma3d => match sigma {
                Some(s) => {
                    let (lo, hi) = self.sigma_range;
                    let t = ((s - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
                    inferno_like(t)
                }
                None => Color32::from_gray(120),
            },
            ColorMode::Confidence => viridis(conf.clamp(0.0, 1.0)),
            ColorMode::Displacement => match self.point_displacement(pt, tid) {
                Some(d) => {
                    let (lo, hi) = self.disp_range;
                    let t = ((d - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
                    inferno_like(t)
                }
                None => Color32::from_gray(120),
            },
        }
    }

    fn is_selected(&self, vertex_idx: usize, track_id: Option<u64>) -> bool {
        match self.selected {
            Some(SelectedPoint::Track(t)) => track_id == Some(t),
            Some(SelectedPoint::Vertex(v)) => v == vertex_idx,
            None => false,
        }
    }

    fn draw_points_and_highlight(
        &self,
        painter: &egui::Painter,
        mut visible: Vec<ProjectedPoint>,
        p: &Palette,
    ) -> Vec<ProjectedPoint> {
        visible.sort_by(|a, b| b.depth.total_cmp(&a.depth));
        let mut mesh = Mesh::default();
        let size = Vec2::splat(self.point_size);
        let mut selected_pos: Option<Pos2> = None;

        for pt in &visible {
            if self.is_selected(pt.vertex_idx, pt.track_id) {
                selected_pos = Some(pt.pos);
            }
            mesh.add_colored_rect(Rect::from_center_size(pt.pos, size), pt.color);
        }
        painter.add(Shape::mesh(mesh));

        if let Some(pos) = selected_pos {
            painter.circle_stroke(pos, (self.point_size * 1.6).max(7.0), Stroke::new(2.0, Color32::WHITE));
            painter.circle_stroke(pos, (self.point_size * 1.6).max(7.0) + 1.5, Stroke::new(1.5, p.accent));
        }

        visible
    }

    fn try_pick_point(&mut self, click_pos: Pos2, visible: &[ProjectedPoint]) {
        let mut best: Option<(f32, &ProjectedPoint)> = None;
        let max_dist2 = 14.0f32 * 14.0;
        for pt in visible {
            let d2 = (pt.pos - click_pos).length_sq();
            if d2 <= max_dist2 {
                match best {
                    // При близкой 2D-позиции выбираем более близкую к камере точку (меньший depth).
                    Some((bd2, bpt))
                        if d2 > bd2 + 1.0 || ((d2 - bd2).abs() <= 1.0 && pt.depth >= bpt.depth) => {}
                    _ => best = Some((d2, pt)),
                }
            }
        }
        self.selected = best.map(|(_, pt)| match pt.track_id {
            Some(tid) => SelectedPoint::Track(tid),
            None => SelectedPoint::Vertex(pt.vertex_idx),
        });
    }

    fn draw_trajectories(
        &mut self,
        painter: &egui::Painter,
        cam: &OrbitCamera,
        view: &nalgebra::Isometry3<f32>,
        rect: Rect,
        p: &Palette,
    ) {
        if !self.show_all_trails && !matches!(self.selected, Some(SelectedPoint::Track(_))) {
            return;
        }
        if self.show_all_trails {
            self.ensure_all_dirty_sorted();
        } else if let Some(SelectedPoint::Track(tid)) = self.selected {
            self.ensure_track_sorted(tid);
        }
        let center = rect.center();
        let h = rect.height();

        // 1. Хвосты всех видимых треков (ограничиваем шаг для плавных 60 Гц).
        if self.show_all_trails {
            let min_frame = self.current.saturating_sub(self.trail_len);
            let total_tracks = self.track_history.len();
            let stride = (total_tracks / 350).max(1);
            let stroke = Stroke::new(1.0, p.accent.gamma_multiply(0.45));

            for (i, hist) in self.track_history.values().enumerate() {
                if i % stride != 0 {
                    continue;
                }
                let mut prev: Option<Point3<f32>> = None;
                for &(fi, pos) in hist {
                    if fi < min_frame {
                        continue;
                    }
                    if fi > self.current {
                        break;
                    }
                    let cur = Point3::new(pos[0], pos[1], pos[2]);
                    if let Some(pr) = prev {
                        draw_segment_3d(painter, cam, view, pr, cur, center, h, stroke);
                    }
                    prev = Some(cur);
                }
            }
        }

        // 2. Полная траектория выбранного трека (пройденная ярко, будущая приглушённо).
        if let Some(SelectedPoint::Track(tid)) = self.selected
            && let Some(hist) = self.track_history.get(&tid)
        {
            let past_stroke = Stroke::new(2.2, p.accent);
            let future_stroke = Stroke::new(1.2, p.warn.gamma_multiply(0.55));
            for seg in hist.windows(2) {
                let (fi_a, a) = seg[0];
                let (fi_b, b) = seg[1];
                let pa = Point3::new(a[0], a[1], a[2]);
                let pb = Point3::new(b[0], b[1], b[2]);
                let stroke = if fi_b <= self.current {
                    past_stroke
                } else {
                    future_stroke
                };
                draw_segment_3d(painter, cam, view, pa, pb, center, h, stroke);
                if fi_a == 0
                    && let Some((sp, _)) = cam.project(view, &pa, center, h)
                {
                    painter.circle_filled(sp, 3.5, p.ok);
                }
            }
        }
    }

    fn draw_active_colorbar(&self, painter: &egui::Painter, rect: Rect, p: &Palette) {
        match self.color_mode {
            ColorMode::File => {}
            ColorMode::Depth => {
                let (lo, hi) = self.depth_range;
                draw_colorbar_hud(
                    painter,
                    rect,
                    p,
                    "Глубина Z (мм)",
                    &format_scale_mm(lo),
                    &format_scale_mm(hi),
                    viridis,
                );
            }
            ColorMode::Sigma3d => {
                let (lo, hi) = self.sigma_range;
                let (lo_label, hi_label) = format_scale_pair(lo, hi);
                let title = format!(
                    "Погрешность σ_3D (мм) · {}",
                    self.sigma_scale_mode.title_suffix()
                );
                draw_colorbar_hud(painter, rect, p, &title, &lo_label, &hi_label, inferno_like);
            }
            ColorMode::Confidence => {
                draw_colorbar_hud(painter, rect, p, "Уверенность", "0.0", "1.0", viridis);
            }
            ColorMode::Displacement => {
                let (lo, hi) = self.disp_range;
                let (lo_label, hi_label) = format_scale_pair(lo, hi);
                let title = format!(
                    "Смещение |ΔX| (мм) · {}",
                    self.disp_scale_mode.title_suffix()
                );
                draw_colorbar_hud(painter, rect, p, &title, &lo_label, &hi_label, inferno_like);
            }
        }
    }

    /// Центральная область вкладки «Просмотр 3D»: ракурсы + 3D-холст + полоса метрик + таймлайн.
    pub fn show_center(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        active_calib: Option<&Arc<CalibrationBundle>>,
        toasts: &mut ToastManager,
    ) {
        self.drain_loader();
        self.handle_keys(ui);
        self.advance_playback(ui);
        self.sync_active_color_scale();
        self.ensure_video_for_selected_camera(ui.ctx(), toasts);
        self.sync_video(ui.ctx());

        if self.frames.is_empty() {
            full_canvas_placeholder(ui, p, 440.0, |ui| {
                ui.label(heading("Откройте облака точек", p));
                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(muted(
                        "Выберите каталог с файлами frame_*.ply (или завершите \
                         реконструкцию — результаты откроются здесь в один клик).",
                        p,
                    ))
                    .wrap(),
                );
                ui.add_space(14.0);
                if primary_button(ui, p, "Открыть каталог с PLY…", true).clicked()
                    && let Some(dir) = rfd::FileDialog::new()
                        .set_title("Выбрать каталог с frame_*.ply")
                        .pick_folder()
                {
                    self.open_dir(ui.ctx(), dir, toasts);
                }
            });
            return;
        }

        let num_calib_cams = self
            .local_calib
            .as_deref()
            .or(active_calib.map(|c| c.as_ref()))
            .map(|c| c.export.cameras.len())
            .unwrap_or(0);
        let num_cams = num_calib_cams.max(self.camera_videos.len()).max(1);
        if self.projection_cam_idx >= num_cams {
            self.projection_cam_idx = 0;
        }

        // Верхняя полоса ракурсов и слоёв.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let cam_label = format!("Из камеры {}", self.projection_cam_idx);
            segmented_track(ui, p, |ui| {
                for (label, preset) in [
                    ("Изометрия", ViewPreset::Iso),
                    ("Сверху", ViewPreset::Top),
                    ("Сбоку", ViewPreset::Side),
                ] {
                    if segment_button(ui, p, false, label).clicked() {
                        let fov = self.camera.map_or(30.0, |c| c.fov_deg);
                        self.camera = Some(OrbitCamera::preset(
                            preset,
                            self.scene_center,
                            self.scene_radius,
                            fov,
                        ));
                        self.camera_view = false;
                    }
                }
                if segment_button(ui, p, false, &cam_label).clicked() {
                    let calib_ref = self
                        .local_calib
                        .as_deref()
                        .or(active_calib.map(|c| c.as_ref()));
                    let eye = calib_ref
                        .and_then(|c| c.export.cam_se3_rig.get(self.projection_cam_idx))
                        .map(|iso| {
                            let t = iso.inverse().translation.vector;
                            Point3::new(t.x as f32, t.y as f32, t.z as f32)
                        })
                        .unwrap_or_else(Point3::origin);
                    let fov = self.camera.map_or(30.0, |c| c.fov_deg);
                    self.camera = Some(OrbitCamera::looking_from(eye, self.scene_center, fov));
                    self.camera_view = false;
                }
            });
            if num_cams > 1 {
                ComboBox::from_id_salt("viewer_cam_select")
                    .width(96.0)
                    .selected_text(format!("Камера {}", self.projection_cam_idx))
                    .show_ui(ui, |ui| {
                        for idx in 0..num_cams {
                            ui.selectable_value(
                                &mut self.projection_cam_idx,
                                idx,
                                format!("Камера {idx}"),
                            );
                        }
                    });
            }
            // Переключаем видео немедленно в этом же кадре, если сменилась камера.
            self.ensure_video_for_selected_camera(ui.ctx(), toasts);

            if self.has_any_video() {
                ui.separator();
                toggle_chip(ui, p, &mut self.camera_view, "Видео на фоне");
            }
            ui.separator();
            toggle_chip(ui, p, &mut self.show_all_trails, "Хвосты");
            toggle_chip(ui, p, &mut self.show_axes, "Оси");
            toggle_chip(ui, p, &mut self.show_grid, "Сетка");
            if self.summary.is_some() {
                toggle_chip(ui, p, &mut self.show_metric_strip, "График");
            }

            if self.loaded < self.frames.len() {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(caption(
                        format!("загрузка {} / {}", self.loaded, self.frames.len()),
                        p,
                    ));
                });
            }
        });

        ui.add_space(5.0);

        let has_strip = self.show_metric_strip
            && self
                .summary
                .as_ref()
                .is_some_and(|s| s.per_sample.len() >= 2);
        let strip_h = if has_strip { 64.0 } else { 0.0 };
        let timeline_h = 42.0;
        let viewport_h = (ui.available_height() - timeline_h - strip_h - 10.0).max(180.0);

        let (response, painter) =
            ui.allocate_painter(vec2(ui.available_width(), viewport_h), Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, CornerRadius::ZERO, p.bg_canvas);
        painter.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, p.border_subtle),
            StrokeKind::Inside,
        );
        draw_corner_ticks(&painter, rect.shrink(6.0), 8.0, p.border_strong);
        let clipped = painter.with_clip_rect(rect.shrink(1.0));

        if self.camera_view {
            let calib_opt = self
                .local_calib
                .clone()
                .or_else(|| active_calib.cloned());
            self.render_camera_viewport(&response, &clipped, rect, p, calib_opt.as_deref());
        } else {
            self.render_orbit_viewport(ui, &response, &clipped, rect, p);
        }

        // --- Кликабельная полоса метрик из summary.yaml над таймлайном ---
        if has_strip
            && let Some(summary) = self.summary.clone()
        {
            ui.add_space(4.0);
            // Привязываем точки графика к реальным номерам `sample` из `summary.per_sample`.
            let sample_ids: Vec<u64> = summary.per_sample.iter().map(|s| s.sample).collect();
            let (vals, color, unit): (Vec<Option<f32>>, Color32, &str) = match self.timeline_metric {
                TimelineMetric::PlyPoints => (
                    summary
                        .per_sample
                        .iter()
                        .map(|s| Some(s.ply_points as f32))
                        .collect(),
                    p.accent,
                    "точек",
                ),
                TimelineMetric::EpipolarP95 => (
                    summary
                        .per_sample
                        .iter()
                        .map(|s| s.raw_epipolar_p95_px.map(|v| v as f32))
                        .collect(),
                    p.warn,
                    "px",
                ),
            };
            let cur_sample = self.samples.get(self.current).copied();
            let cursor_in_summary = cur_sample
                .and_then(|s| sample_ids.iter().position(|&id| id == s));
            if let Some(clicked_idx) = draw_sparkline_opt(
                ui,
                p,
                &vals,
                Some(&sample_ids),
                cursor_in_summary,
                color,
                unit,
            ) && let Some(&target_sample) = sample_ids.get(clicked_idx)
            {
                let target_frame = self
                    .samples
                    .binary_search(&target_sample)
                    .unwrap_or_else(|ins| ins.min(self.frames.len().saturating_sub(1)));
                self.playing = false;
                self.current = target_frame;
            }
        }

        ui.add_space(6.0);

        // --- Нижний таймлайн ---
        Frame::new()
            .fill(p.bg_card)
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if icon_button(ui, p, Icon::StepBack, false, "Предыдущий кадр (←)").clicked() {
                        self.playing = false;
                        self.step(-1);
                    }
                    let play_icon = if self.playing { Icon::Pause } else { Icon::Play };
                    if icon_button(ui, p, play_icon, self.playing, "Пуск / Пауза (Пробел)")
                        .clicked()
                    {
                        self.playing = !self.playing;
                    }
                    if icon_button(ui, p, Icon::StepForward, false, "Следующий кадр (→)").clicked()
                    {
                        self.playing = false;
                        self.step(1);
                    }

                    ui.add_space(4.0);
                    let last = self.frames.len() - 1;
                    let mut idx = self.current;
                    let sample = self
                        .current_frame()
                        .and_then(|r| r.as_ref().ok())
                        .and_then(|f| f.sample_comment)
                        .unwrap_or(self.samples[self.current]);
                    let time_str = self
                        .frame_seconds()
                        .map(|t| format!(" · {t:.3} с"))
                        .unwrap_or_default();
                    let label = format!(
                        "{} / {} (s#{sample}){time_str}",
                        self.current + 1,
                        self.frames.len()
                    );

                    let slider_w = (ui.available_width() - 210.0).max(100.0);
                    if precision_slider_usize(ui, p, &mut idx, 0..=last, slider_w).changed() {
                        self.playing = false;
                        self.current = idx;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(label)
                                .font(font_mono(11.5))
                                .color(p.text_secondary),
                        );
                    });
                });
            });
    }

    fn render_camera_viewport(
        &mut self,
        response: &egui::Response,
        painter: &egui::Painter,
        rect: Rect,
        p: &Palette,
        calib: Option<&CalibrationBundle>,
    ) {
        let Some(video) = self.video.as_ref() else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                format!(
                    "Видео для Камеры {} не выбрано.\nНазначьте файл в правом инспекторе или выберите другую камеру.",
                    self.projection_cam_idx
                ),
                font_semibold(13.5),
                p.text_secondary,
            );
            return;
        };
        let (w, h, tex_id, video_t) = (
            video.meta.size[0],
            video.meta.size[1],
            video.texture.as_ref().map(|t| t.id()),
            video.current_time_sec,
        );
        let scale = (rect.width() / w.max(1) as f32).min(rect.height() / h.max(1) as f32);
        let img = Rect::from_center_size(rect.center(), vec2(w as f32, h as f32) * scale);
        if let Some(tid) = tex_id {
            painter.image(
                tid,
                img,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let Some(Ok(frame)) = self.current_frame() else {
            return;
        };
        let fov = self.camera.map_or(30.0, |c| c.fov_deg);
        let focal = 0.5 * h as f64 / (0.5 * (fov as f64).to_radians()).tan();
        let cam_idx = self.projection_cam_idx;
        let cam_model = calib.and_then(|c| {
            let cam = c.export.cameras.get(cam_idx)?;
            let pose = *c.export.cam_se3_rig.get(cam_idx)?;
            Some((pose, cam.build().ok()?))
        });
        if cam_idx > 0 && cam_model.is_none() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                format!(
                    "Для наложения точек на видео Камеры {cam_idx} нужна калибровка.\n\
                     Загрузите calibration.yaml в инспекторе или выберите Камеру 0."
                ),
                font_semibold(13.5),
                p.text_secondary,
            );
            return;
        }

        let visible: Vec<ProjectedPoint> = frame
            .points
            .iter()
            .enumerate()
            .filter_map(|(vi, pt)| {
                let world = Point3::new(pt[0] as f64, pt[1] as f64, pt[2] as f64);
                let (px, depth) = match &cam_model {
                    Some((cam_se3_rig, model)) => {
                        let pc = *cam_se3_rig * world;
                        if pc.z <= 0.0 {
                            return None;
                        }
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
                let pos = img.min + vec2(px.x as f32, px.y as f32) * scale;
                if !img.contains(pos) {
                    return None;
                }
                let tid = frame.track_ids[vi];
                let color =
                    self.point_color(pt, &frame.colors[vi], frame.confidence[vi], frame.sigma_3d_mm[vi], tid);
                Some(ProjectedPoint {
                    depth: depth as f32,
                    pos,
                    color,
                    vertex_idx: vi,
                    track_id: tid,
                })
            })
            .collect();
        let count = visible.len();
        let sorted = self.draw_points_and_highlight(painter, visible, p);
        if response.clicked_by(PointerButton::Primary)
            && let Some(click) = response.interact_pointer_pos()
        {
            self.try_pick_point(click, &sorted);
        }

        self.draw_active_colorbar(painter, rect, p);
        painter.text(
            rect.left_top() + vec2(10.0, 8.0),
            Align2::LEFT_TOP,
            format!("{count} точек · Камера {cam_idx} · видео {video_t:.3} с"),
            font_mono(11.5),
            p.text_primary,
        );
    }

    fn render_orbit_viewport(
        &mut self,
        ui: &Ui,
        response: &egui::Response,
        painter: &egui::Painter,
        rect: Rect,
        p: &Palette,
    ) {
        let Some(cam_mut) = &mut self.camera else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Нет точек для отображения",
                font_semibold(14.0),
                p.text_muted,
            );
            return;
        };

        handle_orbit_input(cam_mut, ui, response, rect);
        let cam = *cam_mut;
        let view = cam.view();
        let center = rect.center();
        let h = rect.height();

        if self.show_grid {
            let step = nice_grid_step_mm(self.scene_radius * 2.0);
            draw_xz_grid(
                painter,
                &cam,
                &view,
                rect,
                p,
                self.scene_center.x,
                self.scene_center.z,
                self.scene_center.y + self.scene_radius * 0.75,
                self.scene_radius * 1.4,
                step,
            );
        }
        if self.show_axes {
            let axis_len = (self.scene_radius * 0.25).clamp(10.0, 120.0);
            draw_world_axes(painter, &cam, &view, rect, p, Point3::origin(), axis_len);
        }

        // 3D-траектории рисуются под облаком точек.
        self.draw_trajectories(painter, &cam, &view, rect, p);

        if let Some(Ok(frame)) = self.current_frame() {
            let visible: Vec<ProjectedPoint> = frame
                .points
                .iter()
                .enumerate()
                .filter_map(|(vi, pt)| {
                    let (pos, depth) =
                        cam.project(&view, &Point3::new(pt[0], pt[1], pt[2]), center, h)?;
                    if !rect.contains(pos) {
                        return None;
                    }
                    let tid = frame.track_ids[vi];
                    let color = self.point_color(
                        pt,
                        &frame.colors[vi],
                        frame.confidence[vi],
                        frame.sigma_3d_mm[vi],
                        tid,
                    );
                    Some(ProjectedPoint {
                        depth,
                        pos,
                        color,
                        vertex_idx: vi,
                        track_id: tid,
                    })
                })
                .collect();
            let count = visible.len();
            let sorted = self.draw_points_and_highlight(painter, visible, p);
            if response.clicked_by(PointerButton::Primary)
                && let Some(click) = response.interact_pointer_pos()
            {
                self.try_pick_point(click, &sorted);
            }
            painter.text(
                rect.left_top() + vec2(10.0, 8.0),
                Align2::LEFT_TOP,
                format!("{count} точек в кадре · клик ЛКМ для инспекции точки"),
                font_mono(11.5),
                p.text_secondary,
            );
        }

        self.draw_active_colorbar(painter, rect, p);
        draw_orientation_gizmo(painter, &cam, rect, p);

        if self.inset
            && let Some(video) = &self.video
            && let Some(tex) = &video.texture
        {
            let [w, h] = video.meta.size;
            let width = (rect.width() * 0.25).min(360.0);
            let size = vec2(width, width * h as f32 / w.max(1) as f32);
            let inset = Rect::from_min_size(rect.right_top() + vec2(-size.x - 10.0, 10.0), size);
            painter.image(
                tex.id(),
                inset,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
            painter.rect_stroke(
                inset,
                CornerRadius::ZERO,
                Stroke::new(1.0, p.border_strong),
                StrokeKind::Outside,
            );
        }
    }

    /// Переключатель режима шкалы и поля Мин/Макс для активной числовой раскраски.
    fn scale_editor_ui(&mut self, ui: &mut Ui, p: &Palette) {
        let (mode, range, speed) = match self.color_mode {
            ColorMode::Displacement => (&mut self.disp_scale_mode, &mut self.disp_range, 0.01),
            ColorMode::Sigma3d => (&mut self.sigma_scale_mode, &mut self.sigma_range, 0.001),
            _ => return,
        };
        let mut mode_changed = false;
        ui.horizontal(|ui| {
            ui.label(muted("Шкала", p));
            segmented_track(ui, p, |ui| {
                for candidate in [
                    ColorScaleMode::AllFrames,
                    ColorScaleMode::CurrentFrame,
                    ColorScaleMode::Manual,
                ] {
                    let selected = *mode == candidate;
                    let response = segment_button(ui, p, selected, candidate.label())
                        .on_hover_text(candidate.hint());
                    if response.clicked() && !selected {
                        *mode = candidate;
                        mode_changed = true;
                    }
                }
            });
        });
        let mut bounds_edited = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(muted("Мин", p));
            let lo = ui.add_sized(
                vec2(72.0, 22.0),
                egui::DragValue::new(&mut range.0)
                    .speed(speed)
                    .suffix(" мм"),
            );
            ui.label(muted("Макс", p));
            let hi = ui.add_sized(
                vec2(72.0, 22.0),
                egui::DragValue::new(&mut range.1)
                    .speed(speed)
                    .suffix(" мм"),
            );
            bounds_edited = lo.changed() || hi.changed();
        });
        if bounds_edited {
            // Ручная правка границ автоматически фиксирует режим «Вручную».
            *mode = ColorScaleMode::Manual;
            normalize_manual_scale(range);
        }
        if mode_changed || bounds_edited {
            self.sync_active_color_scale();
        }
    }

    /// Правый инспектор вкладки «Просмотр 3D».
    pub fn show_inspector(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        active_calib: Option<&Arc<CalibrationBundle>>,
        toasts: &mut ToastManager,
    ) {
        inspector_section_label(ui, p, "Источники данных", 0);
        ui.add_space(4.0);
        if secondary_button(ui, p, "Открыть каталог с PLY…").clicked()
            && let Some(dir) = rfd::FileDialog::new()
                .set_title("Выбрать каталог с frame_*.ply")
                .pick_folder()
        {
            self.open_dir_fresh(ui.ctx(), dir, toasts);
        }
        if let Some(dir) = &self.dir {
            ui.label(caption(dir.display().to_string(), p));
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let video_btn = format!("Видео камеры {}…", self.projection_cam_idx);
            if secondary_button(ui, p, &video_btn).clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .set_title(format!("Выбрать видео для Камеры {}", self.projection_cam_idx))
                    .add_filter("Видео", &["mp4", "avi", "mkv", "mov", "m4v"])
                    .pick_file()
            {
                let idx = self.projection_cam_idx;
                self.set_camera_video(ui.ctx(), idx, &path, toasts);
            }
            if secondary_button(ui, p, "Калибровка…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("YAML", &["yaml", "yml"])
                    .pick_file()
            {
                self.load_calib(&path, toasts);
            }
        });
        if self.has_any_video() {
            ui.checkbox(&mut self.inset, "Видео в углу (PiP)");
            if self.local_calib.is_none() && active_calib.is_none() {
                ui.label(caption("Без калибровки наложение приблизительное", p));
            }
        }
        if let Some(err) = &self.error {
            ui.colored_label(p.err, err);
        }

        if self.frames.is_empty() {
            return;
        }

        // --- Инспекция выбранной кликом точки ---
        if let Some(sel) = self.selected {
            ui.add_space(10.0);
            card_compact(ui, p, |ui| {
                ui.horizontal(|ui| {
                    let title = match sel {
                        SelectedPoint::Track(tid) => format!("Трек #{tid}"),
                        SelectedPoint::Vertex(vi) => format!("Вершина #{vi}"),
                    };
                    ui.label(card_title(title, p));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ghost_icon_button(ui, p, Icon::Close, "Сбросить выбор (Esc)").clicked() {
                            self.selected = None;
                        }
                    });
                });

                let found = self.current_frame().and_then(|r| r.as_ref().ok()).and_then(|f| {
                    let idx = match sel {
                        SelectedPoint::Track(tid) => {
                            f.track_ids.iter().position(|&id| id == Some(tid))?
                        }
                        SelectedPoint::Vertex(vi) => (vi < f.points.len()).then_some(vi)?,
                    };
                    Some((
                        f.points[idx],
                        f.confidence[idx],
                        f.sigma_3d_mm[idx],
                        f.track_ids[idx],
                    ))
                });

                if let Some((pt, conf, sigma, tid)) = found {
                    kv_row(
                        ui,
                        p,
                        "X / Y / Z (мм)",
                        &format!("{:.2}, {:.2}, {:.2}", pt[0], pt[1], pt[2]),
                    );
                    if let Some(tid) = tid
                        && let Some(&(_, p0)) = self.anchor_by_track.get(&tid)
                    {
                        let dx = pt[0] - p0[0];
                        let dy = pt[1] - p0[1];
                        let dz = pt[2] - p0[2];
                        let norm = (dx * dx + dy * dy + dz * dz).sqrt();
                        kv_row(ui, p, "Смещение |ΔX|", &format!("{norm:.3} мм"));
                        kv_row(
                            ui,
                            p,
                            "Δx / Δy / Δz",
                            &format!("{dx:+.2}, {dy:+.2}, {dz:+.2}"),
                        );
                    }
                    if let Some(s) = sigma {
                        kv_row(ui, p, "Погрешность σ_3D", &format!("{s:.4} мм"));
                    }
                    kv_row(ui, p, "Уверенность", &format!("{conf:.3}"));
                    if let Some(tid) = tid
                        && let Some(hist) = self.track_history.get(&tid)
                    {
                        kv_row(
                            ui,
                            p,
                            "Видим в кадрах",
                            &format!("{} из {}", hist.len(), self.loaded),
                        );
                    }
                } else {
                    ui.label(caption("Точка отсутствует на текущем кадре", p));
                }
            });
        }

        ui.add_space(10.0);
        card_compact(ui, p, |ui| {
            ui.label(card_title("Текущий кадр", p));
            ui.add_space(3.0);
            let sample = self.samples[self.current];
            kv_row(
                ui,
                p,
                "Кадр / сэмпл",
                &format!("{} из {} (#{sample})", self.current + 1, self.frames.len()),
            );
            if let Some(t) = self.frame_seconds() {
                kv_row(ui, p, "Время камеры 0", &format!("{t:.3} с"));
            }
            match self.current_frame() {
                Some(Ok(f)) => kv_row(ui, p, "Точек", &format!("{}", f.points.len())),
                Some(Err(e)) => {
                    ui.colored_label(p.err, format!("Ошибка чтения: {e}"));
                }
                None => kv_row(ui, p, "Статус", "загрузка…"),
            }
        });

        ui.add_space(10.0);
        inspector_section_label(ui, p, "Раскраска и траектории", 0);
        ui.add_space(4.0);
        let mut color_mode_changed = false;
        ComboBox::from_label("Режим цвета")
            .selected_text(self.color_mode.label())
            .show_ui(ui, |ui| {
                for mode in [
                    ColorMode::File,
                    ColorMode::Depth,
                    ColorMode::Displacement,
                    ColorMode::Sigma3d,
                    ColorMode::Confidence,
                ] {
                    if ui
                        .selectable_value(&mut self.color_mode, mode, mode.label())
                        .clicked()
                    {
                        color_mode_changed = true;
                    }
                }
            });
        if color_mode_changed {
            self.sync_active_color_scale();
        }
        if let Some(meaning) = self.color_mode.meaning() {
            ui.label(caption(meaning, p));
        }
        if matches!(
            self.color_mode,
            ColorMode::Displacement | ColorMode::Sigma3d
        ) {
            ui.add_space(4.0);
            self.scale_editor_ui(ui, p);
        }
        ui.add_space(4.0);
        precision_slider_row_f32(ui, p, "Размер точки", &mut self.point_size, 1.0..=12.0, 0.1, " px");
        if self.show_all_trails {
            precision_slider_row_usize(ui, p, "Длина хвоста", &mut self.trail_len, 3..=120, "");
        }
        if let Some(cam) = &mut self.camera {
            precision_slider_row_f32(ui, p, "Поле зрения", &mut cam.fov_deg, 5.0..=90.0, 0.5, "°");
        }

        if self.summary.is_some() && self.show_metric_strip {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(muted("График", p));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    segmented_track(ui, p, |ui| {
                        if segment_button(
                            ui,
                            p,
                            self.timeline_metric == TimelineMetric::PlyPoints,
                            "Точки PLY",
                        )
                        .clicked()
                        {
                            self.timeline_metric = TimelineMetric::PlyPoints;
                        }
                        if segment_button(
                            ui,
                            p,
                            self.timeline_metric == TimelineMetric::EpipolarP95,
                            "Эпиполярка",
                        )
                        .clicked()
                        {
                            self.timeline_metric = TimelineMetric::EpipolarP95;
                        }
                    });
                });
            });
        }

        ui.add_space(10.0);
        inspector_section_label(ui, p, "Воспроизведение", 0);
        ui.add_space(4.0);
        precision_slider_row_f32(ui, p, "Частота", &mut self.fps, 1.0..=120.0, 1.0, " fps");
        ui.checkbox(&mut self.looping, "По кругу");

        ui.add_space(8.0);
        dashed_separator(ui, p);
        ui.add_space(4.0);
        ui.label(caption(
            "ЛКМ: вращение / клик — точка / Esc — сброс\n\
             ПКМ/СКМ: сдвиг / Колесо: зум / Пробел: пуск / ←→: кадр",
            p,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Кадр с точками `(track_id, позиция, σ_3D)`.
    fn test_frame(points: &[(u64, [f32; 3], Option<f32>)]) -> PlyFrame {
        let mut frame = PlyFrame::default();
        for &(track_id, position, sigma) in points {
            frame.points.push(position);
            frame.colors.push([255, 255, 255]);
            frame.confidence.push(1.0);
            frame.sigma_3d_mm.push(sigma);
            frame.track_ids.push(Some(track_id));
        }
        frame
    }

    /// Добавляет кадр так же, как загрузчик: индексирует треки и считает `loaded`.
    fn install_frame(tab: &mut ViewerTab, index: usize, frame: PlyFrame) {
        tab.index_loaded_frame(index, &frame);
        if tab.frames.len() <= index {
            tab.frames.resize_with(index + 1, || None);
        }
        tab.frames[index] = Some(Ok(frame));
        tab.loaded += 1;
    }

    #[test]
    fn disp_all_frames_scale_does_not_freeze_on_early_noise() {
        let mut tab = ViewerTab {
            color_mode: ColorMode::Displacement,
            disp_scale_mode: ColorScaleMode::AllFrames,
            ..Default::default()
        };
        let (_tx, rx) = channel();
        tab.rx = Some(rx);
        install_frame(&mut tab, 0, test_frame(&[(1, [0.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert!(
            tab.disp_range.1 <= 0.01,
            "на нулевом кадре шкала ещё не откалибрована: {:?}",
            tab.disp_range
        );

        // Пришёл шумный кадр: шкала пересчитывается и не «залипает» на шуме.
        install_frame(&mut tab, 1, test_frame(&[(1, [0.005, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert!(
            tab.disp_range.1 >= 0.005,
            "шкала должна учитывать шумный кадр: {:?}",
            tab.disp_range
        );

        // Пришла реальная деформация; порог фонового пересчёта ещё не набран,
        // но завершение загрузки обязано обновить единую шкалу.
        install_frame(&mut tab, 2, test_frame(&[(1, [2.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        tab.rx = None;
        tab.sync_active_color_scale();
        assert!(
            tab.disp_range.1 >= 2.0,
            "единая шкала обязана охватывать реальную деформацию: {:?}",
            tab.disp_range
        );
        assert_eq!(tab.disp_range.0, 0.0);

        // На кадрах 0 и 1 шкала остаётся единой по всей записи.
        tab.current = 0;
        tab.sync_active_color_scale();
        assert!(
            tab.disp_range.1 >= 2.0,
            "на кадре 0 шкала не должна откатываться к шуму: {:?}",
            tab.disp_range
        );
        tab.current = 1;
        tab.sync_active_color_scale();
        assert!(
            tab.disp_range.1 >= 2.0,
            "на шумном кадре 1 шкала не должна залипать: {:?}",
            tab.disp_range
        );

        // Догрузка более позднего кадра обновляет единую шкалу.
        install_frame(&mut tab, 3, test_frame(&[(1, [5.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert!(
            tab.disp_range.1 >= 5.0,
            "единая шкала должна обновиться после догрузки кадра: {:?}",
            tab.disp_range
        );
    }

    #[test]
    fn disp_current_frame_scale_updates_per_frame() {
        let mut tab = ViewerTab {
            color_mode: ColorMode::Displacement,
            disp_scale_mode: ColorScaleMode::CurrentFrame,
            ..Default::default()
        };
        install_frame(
            &mut tab,
            0,
            test_frame(&[(1, [0.0, 0.0, 0.0], None), (2, [10.0, 0.0, 0.0], None)]),
        );
        install_frame(
            &mut tab,
            1,
            test_frame(&[(1, [0.005, 0.0, 0.0], None), (2, [10.005, 0.0, 0.0], None)]),
        );
        install_frame(
            &mut tab,
            2,
            test_frame(&[(1, [2.0, 0.0, 0.0], None), (2, [12.0, 0.0, 0.0], None)]),
        );

        tab.current = 0;
        tab.sync_active_color_scale();
        assert_eq!(
            tab.disp_range,
            (0.0, 0.01),
            "нулевой кадр должен давать чистый диапазон 0..0.01"
        );

        tab.current = 1;
        tab.sync_active_color_scale();
        assert!(
            tab.disp_range.0 >= 0.004 && tab.disp_range.1 <= 0.006,
            "кадр 1 должен давать шкалу около 0.005: {:?}",
            tab.disp_range
        );

        tab.current = 2;
        tab.sync_active_color_scale();
        assert!(
            (tab.disp_range.0 - 2.0).abs() < 1e-3 && tab.disp_range.1 >= 2.0,
            "кадр 2 должен давать шкалу около 2.0: {:?}",
            tab.disp_range
        );

        // Возврат на нулевой кадр снова даёт чистый диапазон, а не старый.
        tab.current = 0;
        tab.sync_active_color_scale();
        assert_eq!(tab.disp_range, (0.0, 0.01));
    }

    #[test]
    fn disp_manual_scale_is_preserved() {
        let mut tab = ViewerTab {
            color_mode: ColorMode::Displacement,
            disp_scale_mode: ColorScaleMode::Manual,
            disp_range: (0.25, 0.75),
            ..Default::default()
        };
        let (_tx, rx) = channel();
        tab.rx = Some(rx);
        install_frame(&mut tab, 0, test_frame(&[(1, [0.0, 0.0, 0.0], None)]));
        install_frame(&mut tab, 1, test_frame(&[(1, [0.005, 0.0, 0.0], None)]));
        install_frame(&mut tab, 2, test_frame(&[(1, [2.0, 0.0, 0.0], None)]));

        for current in [0usize, 1, 2] {
            tab.current = current;
            tab.sync_active_color_scale();
            assert_eq!(
                tab.disp_range,
                (0.25, 0.75),
                "смена кадра не должна менять ручную шкалу"
            );
        }

        // Догрузка новых кадров в ручном режиме тоже не перезаписывает диапазон.
        install_frame(&mut tab, 3, test_frame(&[(1, [5.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert_eq!(tab.disp_range, (0.25, 0.75));

        // И завершение загрузки не перезаписывает диапазон.
        tab.rx = None;
        tab.sync_active_color_scale();
        assert_eq!(tab.disp_range, (0.25, 0.75));
    }

    #[test]
    fn format_scale_pair_uses_adaptive_precision() {
        assert_eq!(
            format_scale_pair(0.0, 0.005),
            ("0".to_owned(), "0.005".to_owned())
        );
        assert_eq!(
            format_scale_pair(0.0, 0.08),
            ("0".to_owned(), "0.08".to_owned())
        );
        assert_eq!(
            format_scale_pair(0.0, 2.5),
            ("0".to_owned(), "2.5".to_owned())
        );
        assert_eq!(
            format_scale_pair(100.0, 250.0),
            ("100.0".to_owned(), "250.0".to_owned())
        );
        // Узкий ручной диапазон: точность выбирается по span, а не по абсолютной величине.
        assert_eq!(
            format_scale_pair(10.0, 10.05),
            ("10.00".to_owned(), "10.05".to_owned())
        );
        // -0.0 и не-finite значения не превращаются в "-0" / "NaN".
        assert_eq!(format_scale_mm(-0.0), "0");
        assert_eq!(format_scale_mm(f32::NAN), "0");
        assert_eq!(
            format_scale_pair(f32::NAN, f32::INFINITY),
            ("0".to_owned(), "0".to_owned())
        );
    }

    #[test]
    fn sigma_scale_handles_missing_values_and_modes() {
        let mut tab = ViewerTab {
            color_mode: ColorMode::Sigma3d,
            sigma_scale_mode: ColorScaleMode::AllFrames,
            ..Default::default()
        };
        let (_tx, rx) = channel();
        tab.rx = Some(rx);
        // Первые загруженные кадры без sigma_3d_mm.
        install_frame(&mut tab, 0, test_frame(&[(1, [0.0, 0.0, 0.0], None)]));
        install_frame(&mut tab, 1, test_frame(&[(1, [1.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert_eq!(
            tab.sigma_range,
            (0.0, 0.1),
            "без sigma_3d_mm единая шкала остаётся дефолтной"
        );

        // Сигнал появился на позднем кадре во время фоновой загрузки.
        install_frame(
            &mut tab,
            2,
            test_frame(&[
                (1, [2.0, 0.0, 0.0], Some(0.02)),
                (2, [3.0, 0.0, 0.0], Some(0.05)),
            ]),
        );
        tab.sync_active_color_scale();
        assert!(
            (tab.sigma_range.0 - 0.02).abs() < 1e-6 && (tab.sigma_range.1 - 0.05).abs() < 1e-6,
            "единая шкала σ_3D должна обновиться после появления значений: {:?}",
            tab.sigma_range
        );

        // CurrentFrame берёт σ_3D только текущего кадра.
        tab.sigma_scale_mode = ColorScaleMode::CurrentFrame;
        tab.current = 0;
        tab.sync_active_color_scale();
        assert_eq!(tab.sigma_range, (0.0, 0.1));
        tab.current = 2;
        tab.sync_active_color_scale();
        assert!(
            (tab.sigma_range.0 - 0.02).abs() < 1e-6 && (tab.sigma_range.1 - 0.05).abs() < 1e-6,
            "автошкала кадра должна брать σ_3D текущего кадра: {:?}",
            tab.sigma_range
        );

        // Manual не перезаписывается загрузкой и сменой кадра.
        tab.sigma_scale_mode = ColorScaleMode::Manual;
        tab.sigma_range = (0.2, 0.4);
        tab.current = 0;
        tab.sync_active_color_scale();
        install_frame(&mut tab, 3, test_frame(&[(1, [4.0, 0.0, 0.0], Some(0.9))]));
        tab.sync_active_color_scale();
        assert_eq!(tab.sigma_range, (0.2, 0.4));

        // Возврат Manual -> AllFrames пересчитывает шкалу, а не оставляет ручную.
        tab.sigma_scale_mode = ColorScaleMode::AllFrames;
        tab.sync_active_color_scale();
        assert!(
            tab.sigma_range.1 >= 0.9,
            "после Manual -> AllFrames шкала должна пересчитаться по данным: {:?}",
            tab.sigma_range
        );
    }

    #[test]
    fn disp_all_frames_recomputes_when_anchor_frame_loads_late() {
        let mut tab = ViewerTab {
            color_mode: ColorMode::Displacement,
            disp_scale_mode: ColorScaleMode::AllFrames,
            ..Default::default()
        };
        let (_tx, rx) = channel();
        tab.rx = Some(rx);
        // start > 0: сначала загружается кадр 2, затем 1 и 0.
        install_frame(&mut tab, 2, test_frame(&[(1, [2.0, 0.0, 0.0], None)]));
        install_frame(&mut tab, 1, test_frame(&[(1, [1.0, 0.0, 0.0], None)]));
        let generation_before = tab.anchor_generation;
        tab.sync_active_color_scale();
        assert!(
            (tab.disp_range.1 - 1.0).abs() < 1e-6,
            "якорь пока кадр 1: смещение кадра 2 равно 1.0: {:?}",
            tab.disp_range
        );

        // Приход кадра 0 сдвигает якорь; loaded растёт всего на 1 (< 64),
        // но поколение якорей обязано инвалидировать кэш единой шкалы.
        install_frame(&mut tab, 0, test_frame(&[(1, [0.0, 0.0, 0.0], None)]));
        assert!(tab.anchor_generation > generation_before);
        tab.sync_active_color_scale();
        assert!(
            (tab.disp_range.1 - 2.0).abs() < 1e-6,
            "после прихода кадра 0 якорь сместился, шкала должна стать 0..2: {:?}",
            tab.disp_range
        );
    }

    #[test]
    fn disp_current_frame_cache_ignores_foreign_frames_but_tracks_anchor_generation() {
        let mut tab = ViewerTab {
            color_mode: ColorMode::Displacement,
            disp_scale_mode: ColorScaleMode::CurrentFrame,
            current: 2,
            ..Default::default()
        };
        let (_tx, rx) = channel();
        tab.rx = Some(rx);
        install_frame(&mut tab, 2, test_frame(&[(1, [2.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert_eq!(
            tab.disp_range,
            (0.0, 0.01),
            "пока якорь в кадре 2, смещение текущего кадра равно нулю"
        );
        let cache_before = tab.disp_frame_cache;

        // Фоновый чужой кадр (позже текущего) не меняет ключ и не пересчитывает шкалу.
        install_frame(&mut tab, 3, test_frame(&[(1, [5.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert_eq!(
            tab.disp_frame_cache, cache_before,
            "фоновый чужой кадр не должен инвалидировать кэш текущего кадра"
        );

        // Приход кадра 0 меняет якорь — текущий кадр 2 обязан пересчитаться.
        install_frame(&mut tab, 0, test_frame(&[(1, [0.0, 0.0, 0.0], None)]));
        tab.sync_active_color_scale();
        assert!(
            (tab.disp_range.0 - 2.0).abs() < 1e-3 && tab.disp_range.1 >= 2.0,
            "смена якоря должна пересчитать автошкалу текущего кадра: {:?}",
            tab.disp_range
        );
    }

    #[test]
    fn normalize_manual_scale_clamps_invalid_bounds() {
        let mut range = (2.0, 1.0);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (2.0, 2.0 + SCALE_MIN_SPAN));

        let mut range = (-1.0, 0.5);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (0.0, 0.5));

        let mut range = (-1.0, -2.0);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (0.0, SCALE_MIN_SPAN));

        let mut range = (f32::NAN, 0.5);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (0.0, 0.5));

        let mut range = (f32::INFINITY, 0.5);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (0.0, 0.5));

        let mut range = (0.25, f32::INFINITY);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (0.25, 0.25 + SCALE_MIN_SPAN));

        let mut range = (0.25, f32::NAN);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (0.25, 0.25 + SCALE_MIN_SPAN));

        let mut range = (0.25, 0.75);
        normalize_manual_scale(&mut range);
        assert_eq!(range, (0.25, 0.75));
    }
}
