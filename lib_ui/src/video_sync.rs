//! Единый компонент синхронизации видео камер для Калибровки и Реконструкции.
//!
//! Особенности:
//! - Асинхронное декодирование без блокировки UI;
//! - Адаптивная раскладка сетки камер, максимизирующая размер кадра без лишнего скролла;
//! - Общий синхронный сдвиг всех камер вместе (шаги `±1 / ±10 / ±100` кадров и
//!   общий таймлайн-ползунок по пересечению длительностей) с сохранением лагов `Δt`;
//! - Отображение метаданных (`W×H`, FPS), кадра, времени, лага `Δt` к камере 0
//!   и сверка разрешения с паспортом калибровки;
//! - Опциональная фоновая детекция калибровочной мишени поверх кадра.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use calib_targets::charuco::CharucoBoard;
use calib_targets::printable::ChessboardTargetSpec;
use eframe::egui::{
    self, Align, CentralPanel, Color32, CornerRadius, DragValue, Frame, Id, Image, Layout, Margin,
    Panel, RichText, ScrollArea, Stroke, TextureHandle, TextureOptions, Ui, UiBuilder,
    Vec2, vec2,
};
use image::DynamicImage;
use lib_cv::calibration::{
    DetectionParams, chessboard::detect_chessboard_canonical, get_charuco_marker_first,
};
use lib_cv::utils::{draw_charuco_detection, draw_chessboard_detection};
use lib_pipeline::config::CameraConfig;

use crate::icons::{Icon, ghost_icon_button, icon_button};
use crate::theme::{
    Palette, camera_bar, caption, font_mono, font_semibold, mono_muted, muted,
    precision_slider_f64,
};
use crate::utils::dynamic_image_to_color_image;
use crate::video_async::AsyncVideoPlayer;

/// Спецификация мишени для опциональной подсветки детекции на экране синхронизации.
#[derive(Clone)]
pub enum TargetOverlaySpec {
    Charuco {
        board: CharucoBoard,
        params: DetectionParams,
    },
    Chessboard {
        spec: ChessboardTargetSpec,
    },
}

struct OverlayResult {
    generation: u64,
    cam_idx: usize,
    revision: u64,
    corners: usize,
    color: Option<egui::ColorImage>,
}

/// Действия, которые пользователь может инициировать из карточек камер.
#[derive(Debug, Default)]
pub struct DeckActions {
    pub move_up: Option<usize>,
    pub move_down: Option<usize>,
    pub remove: Option<usize>,
    pub offsets_changed: bool,
}

/// Диапазон синхронного перемещения всех камер с сохранением относительных лагов.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SyncRange {
    /// Текущая позиция в общем диапазоне (`min_i t_i`), с.
    current_sec: f64,
    /// Полная длина общего диапазона (`min_i t_i + min_i (D_i - t_i)`), с.
    span_sec: f64,
}

/// Якорь перетаскивания общего ползунка: фиксирует относительные лаги на старте
/// драга, чтобы квантование PTS во время превью не накапливало дрейф `Δt`.
#[derive(Debug, Clone)]
struct SyncSliderDrag {
    base_times: Vec<Option<f64>>,
    span_sec: f64,
    draft_sec: f64,
}

/// Набор асинхронных видеоплееров и состояние подсветки мишени.
pub struct VideoSyncDeck {
    id_prefix: String,
    players: Vec<Option<AsyncVideoPlayer>>,
    cached_paths: Vec<PathBuf>,
    open_errors: Vec<Option<String>>,
    /// Оверлей-текстуры с отрисованной детекцией мишени (только при включённом тумблере).
    overlay_textures: Vec<Option<TextureHandle>>,
    overlay_revisions: Vec<u64>,
    overlay_corners: Vec<Option<usize>>,
    overlay_pending: Vec<bool>,
    /// Единый постоянный канал для всех фоновых задач детекции мишени (не перезатирается!).
    overlay_tx: Sender<OverlayResult>,
    overlay_rx: Receiver<OverlayResult>,
    pub show_target_overlay: bool,
    overlay_spec_generation: u64,
    sync_drag: Option<SyncSliderDrag>,
    card_slider_dragging: bool,
}

impl VideoSyncDeck {
    pub fn new(id_prefix: impl Into<String>) -> Self {
        let (overlay_tx, overlay_rx) = channel();
        Self {
            id_prefix: id_prefix.into(),
            players: Vec::new(),
            cached_paths: Vec::new(),
            open_errors: Vec::new(),
            overlay_textures: Vec::new(),
            overlay_revisions: Vec::new(),
            overlay_corners: Vec::new(),
            overlay_pending: Vec::new(),
            overlay_tx,
            overlay_rx,
            show_target_overlay: false,
            overlay_spec_generation: 0,
            sync_drag: None,
            card_slider_dragging: false,
        }
    }

    /// Сбросить кэш подсветки мишени (вызывать при изменении параметров доски/детекции).
    pub fn invalidate_overlay(&mut self) {
        self.overlay_spec_generation = self.overlay_spec_generation.wrapping_add(1);
        self.overlay_textures.fill(None);
        self.overlay_revisions.fill(0);
        self.overlay_corners.fill(None);
        self.overlay_pending.fill(false);
    }

    /// Аккуратно синхронизирует открытые плееры со списком `cameras`:
    /// неизменившиеся пути сохраняют свои плееры и текущие кадры.
    pub fn sync_cameras(&mut self, ctx: &egui::Context, cameras: &[CameraConfig]) {
        let new_paths: Vec<PathBuf> = cameras.iter().map(|c| c.video_path.clone()).collect();
        if new_paths == self.cached_paths && self.players.len() == new_paths.len() {
            return;
        }

        let mut old_by_path: Vec<(PathBuf, Option<AsyncVideoPlayer>)> = self
            .cached_paths
            .drain(..)
            .zip(self.players.drain(..))
            .collect();

        let mut next_players = Vec::with_capacity(cameras.len());
        let mut next_errors = Vec::with_capacity(cameras.len());

        for (i, cam) in cameras.iter().enumerate() {
            if cam.video_path.as_os_str().is_empty() {
                next_players.push(None);
                next_errors.push(None);
                continue;
            }
            if let Some(pos) = old_by_path.iter().position(|(p, _)| *p == cam.video_path) {
                let (_, existing) = old_by_path.swap_remove(pos);
                next_players.push(existing);
                next_errors.push(None);
            } else {
                let tex_name = format!("{}_cam_{i}_{}", self.id_prefix, cam.video_path.display());
                match AsyncVideoPlayer::open(&cam.video_path, cam.start_time_in_seconds, tex_name, ctx) {
                    Ok(player) => {
                        next_players.push(Some(player));
                        next_errors.push(None);
                    }
                    Err(e) => {
                        next_players.push(None);
                        next_errors.push(Some(e));
                    }
                }
            }
        }

        self.players = next_players;
        self.open_errors = next_errors;
        self.cached_paths = new_paths;
        self.overlay_textures = (0..cameras.len()).map(|_| None).collect();
        self.overlay_revisions = vec![0; cameras.len()];
        self.overlay_corners = vec![None; cameras.len()];
        self.overlay_pending = vec![false; cameras.len()];
        self.overlay_spec_generation = self.overlay_spec_generation.wrapping_add(1);
        self.sync_drag = None;
        self.card_slider_dragging = false;
    }

    /// Метаданные камеры `idx`, если видео открыто.
    pub fn video_size(&self, idx: usize) -> Option<(u32, u32)> {
        self.players
            .get(idx)
            .and_then(|p| p.as_ref())
            .map(|p| (p.meta.size[0], p.meta.size[1]))
    }

    pub fn video_fps(&self, idx: usize) -> Option<f32> {
        self.players
            .get(idx)
            .and_then(|p| p.as_ref())
            .map(|p| p.meta.fps)
    }

    pub fn video_duration(&self, idx: usize) -> Option<f64> {
        self.players
            .get(idx)
            .and_then(|p| p.as_ref())
            .map(|p| p.meta.duration_sec)
    }

    pub fn open_error(&self, idx: usize) -> Option<&str> {
        self.open_errors.get(idx).and_then(|e| e.as_deref())
    }

    /// Опросить все фоновые декодеры и обновить `start_time_in_seconds` камер.
    pub fn poll(&mut self, ctx: &egui::Context, cameras: &mut [CameraConfig]) -> bool {
        let mut any_changed = false;
        for (i, slot) in self.players.iter_mut().enumerate() {
            if let Some(player) = slot
                && player.poll(ctx)
            {
                if let Some(cam) = cameras.get_mut(i)
                    && self.cached_paths.get(i) == Some(&cam.video_path)
                {
                    cam.start_time_in_seconds = player.current_time_sec;
                }
                // На новом кадре сразу убираем устаревший оверлей, чтобы показывался живой кадр.
                if let Some(tex) = self.overlay_textures.get_mut(i) {
                    *tex = None;
                }
                if let Some(c) = self.overlay_corners.get_mut(i) {
                    *c = None;
                }
                any_changed = true;
            }
        }
        // Забираем результаты фоновой детекции мишени.
        while let Ok(res) = self.overlay_rx.try_recv() {
            if res.generation != self.overlay_spec_generation {
                continue;
            }
            if res.cam_idx < self.overlay_pending.len() {
                self.overlay_pending[res.cam_idx] = false;
                let current_rev = self
                    .players
                    .get(res.cam_idx)
                    .and_then(|p| p.as_ref())
                    .map_or(0, |p| p.frame_revision);
                if res.revision == current_rev {
                    self.overlay_revisions[res.cam_idx] = res.revision;
                    self.overlay_corners[res.cam_idx] = Some(res.corners);
                    if let Some(color) = res.color {
                        let name = format!("{}_overlay_{}", self.id_prefix, res.cam_idx);
                        match &mut self.overlay_textures[res.cam_idx] {
                            Some(tex) => tex.set(color, TextureOptions::LINEAR),
                            None => {
                                self.overlay_textures[res.cam_idx] =
                                    Some(ctx.load_texture(name, color, TextureOptions::LINEAR));
                            }
                        }
                    } else {
                        self.overlay_textures[res.cam_idx] = None;
                    }
                }
            }
        }
        any_changed
    }

    /// Синхронный сдвиг всех открытых камер на единый шаг времени (по FPS опорной
    /// камеры 0) с общим ограничением границ, чтобы относительные лаги `Δt`
    /// сохранялись даже при разных FPS и у краёв клипов.
    pub fn step_all(&mut self, delta_frames: i64) {
        if delta_frames == 0 {
            return;
        }
        self.sync_drag = None;
        let ref_fps = self
            .players
            .first()
            .and_then(|slot| slot.as_ref())
            .and_then(|p| (p.meta.fps.is_finite() && p.meta.fps > 0.0).then_some(p.meta.fps as f64))
            .or_else(|| {
                self.players
                    .iter()
                    .flatten()
                    .find_map(|p| {
                        (p.meta.fps.is_finite() && p.meta.fps > 0.0).then_some(p.meta.fps as f64)
                    })
            })
            .unwrap_or(30.0);
        let mut dt = delta_frames as f64 / ref_fps;

        let mut max_fwd = f64::INFINITY;
        let mut max_back = f64::INFINITY;
        for player in self.players.iter().flatten() {
            let base_t = player.target_time_sec();
            max_fwd = max_fwd.min((player.meta.max_seek_sec - base_t).max(0.0));
            max_back = max_back.min(base_t.max(0.0));
        }
        if dt > 0.0 {
            dt = dt.min(max_fwd);
        } else {
            dt = -(-dt).min(max_back);
        }
        if dt.abs() < 1e-6 {
            return;
        }
        for player in self.players.iter_mut().flatten() {
            let base_t = player.target_time_sec();
            player.seek_time(base_t + dt);
        }
    }

    /// Сбросить все камеры в `0.0` с.
    pub fn reset_all_to_zero(&mut self) {
        self.sync_drag = None;
        for player in self.players.iter_mut().flatten() {
            player.seek_time(0.0);
        }
    }

    fn current_sync_range(&self) -> Option<SyncRange> {
        let states: Vec<(f64, f64)> = self
            .players
            .iter()
            .flatten()
            .map(|pl| (pl.target_time_sec(), pl.meta.max_seek_sec))
            .collect();
        compute_sync_range(&states)
    }

    fn capture_sync_anchor(&self) -> Option<(Vec<Option<f64>>, f64)> {
        let range = self.current_sync_range()?;
        let base_times = self
            .players
            .iter()
            .map(|slot| {
                slot.as_ref()
                    .map(|pl| (pl.target_time_sec() - range.current_sec).max(0.0))
            })
            .collect();
        Some((base_times, range.span_sec))
    }

    fn any_player_busy(&self) -> bool {
        self.players.iter().flatten().any(|pl| pl.busy)
    }

    fn seek_all_from_anchor(&mut self, base_times: &[Option<f64>], pos_sec: f64, preview: bool) {
        for (slot, base) in self.players.iter_mut().zip(base_times.iter()) {
            if let (Some(player), Some(b)) = (slot, base) {
                let target = (*b + pos_sec).clamp(0.0, player.meta.max_seek_sec);
                if preview {
                    player.request_time_if_changed(target);
                } else {
                    player.seek_time(target);
                }
            }
        }
    }

    /// Записать текущие времена плееров в `cameras[i].start_time_in_seconds`.
    /// Копирует только если путь камеры совпадает с открытым плеером (защита после swap).
    pub fn sync_offsets_into(&self, cameras: &mut [CameraConfig]) {
        for (i, cam) in cameras.iter_mut().enumerate() {
            if self.cached_paths.get(i) == Some(&cam.video_path)
                && let Some(Some(player)) = self.players.get(i)
            {
                cam.start_time_in_seconds = player.target_time_sec();
            }
        }
    }

    /// Принудительно перемотать плееры к `cameras[i].start_time_in_seconds` (после загрузки YAML).
    pub fn seek_to_config_offsets(&mut self, cameras: &[CameraConfig]) {
        self.sync_drag = None;
        for (cam, slot) in cameras.iter().zip(self.players.iter_mut()) {
            if let Some(player) = slot {
                player.seek_time(cam.start_time_in_seconds);
            }
        }
    }

    fn ensure_target_overlays(&mut self, ctx: &egui::Context, spec: &TargetOverlaySpec) {
        if !self.show_target_overlay || self.sync_drag.is_some() || self.card_slider_dragging {
            return;
        }
        let mut jobs: Vec<(usize, u64, Arc<DynamicImage>)> = Vec::new();
        for (i, slot) in self.players.iter().enumerate() {
            let Some(player) = slot else { continue };
            if self.overlay_pending[i] || self.overlay_revisions[i] == player.frame_revision {
                continue;
            }
            if let Some(img) = &player.last_image {
                self.overlay_pending[i] = true;
                jobs.push((i, player.frame_revision, Arc::clone(img)));
            }
        }
        if jobs.is_empty() {
            return;
        }

        let tx = self.overlay_tx.clone();
        let generation = self.overlay_spec_generation;
        let spec = spec.clone();
        let ctx_bg = ctx.clone();

        std::thread::spawn(move || {
            for (cam_idx, revision, img) in jobs {
                let gray = img.to_luma8();
                let (corners, drawn) = match &spec {
                    TargetOverlaySpec::Charuco { board, params } => {
                        match get_charuco_marker_first(board, &gray, params) {
                            Some(det) => {
                                let n = det.corners.len();
                                let out = draw_charuco_detection(&img, &det);
                                (n, Some(dynamic_image_to_color_image(&out)))
                            }
                            None => (0, None),
                        }
                    }
                    TargetOverlaySpec::Chessboard { spec } => {
                        match detect_chessboard_canonical(spec, &gray) {
                            Some(det) => {
                                let n = det.corners.len();
                                let out = draw_chessboard_detection(&img, &det);
                                (n, Some(dynamic_image_to_color_image(&out)))
                            }
                            None => (0, None),
                        }
                    }
                };
                if tx
                    .send(OverlayResult {
                        generation,
                        cam_idx,
                        revision,
                        corners,
                        color: drawn,
                    })
                    .is_err()
                {
                    return;
                }
                ctx_bg.request_repaint();
            }
        });
    }

    /// Рисует сетку камер и фиксированную нижнюю полосу синхронного сдвига.
    ///
    /// - `expected_sizes`: опциональный паспорт разрешений камер из калибровки.
    /// - `allow_reorder_remove`: показывать ли кнопки перестановки и удаления на карточках.
    /// - `target_overlay`: опциональная мишень (для вкладки Калибровки).
    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cameras: &mut [CameraConfig],
        expected_sizes: Option<&[(u32, u32)]>,
        allow_reorder_remove: bool,
        target_overlay: Option<&TargetOverlaySpec>,
    ) -> DeckActions {
        let mut actions = DeckActions::default();
        self.sync_cameras(ui.ctx(), cameras);
        if self.poll(ui.ctx(), cameras) {
            actions.offsets_changed = true;
        }
        if let Some(spec) = target_overlay {
            self.ensure_target_overlays(ui.ctx(), spec);
        }

        let total = cameras.len();
        if total == 0 {
            return actions;
        }

        let was_scrubbing = self.sync_drag.is_some() || self.card_slider_dragging;
        self.card_slider_dragging = false;

        // 1. Фиксированная нижняя панель синхронного управления (всегда на виду;
        //    `Panel::bottom` автоматически выделяет точную высоту без подгона констант).
        Panel::bottom((&self.id_prefix, "sync_bar"))
            .frame(Frame::NONE)
            .show_separator_line(false)
            .show(ui, |ui| {
                ui.add_space(6.0);
                self.render_sync_bar(ui, p, &mut actions);
            });

        let cam0_time = self
            .sync_drag
            .as_ref()
            .and_then(|d| d.base_times.first().and_then(|&b| b).map(|b| b + d.draft_sec))
            .or_else(|| {
                self.players
                    .first()
                    .and_then(|s| s.as_ref())
                    .map(|pl| pl.target_time_sec())
            })
            .unwrap_or(0.0);

        // 2. Сетка камер занимает ровно оставшуюся область без лишнего скролла.
        CentralPanel::default()
            .frame(Frame::NONE)
            .show(ui, |ui| {
                let avail = ui.available_size();
                let spacing = 10.0;
                let min_cell_w = 280.0;
                let min_cell_h = 210.0;
                let video_aspect = self.estimate_video_aspect(expected_sizes);
                let (cols, rows) = choose_optimal_grid(
                    total,
                    avail.x,
                    avail.y,
                    video_aspect,
                    spacing,
                    16.0,
                    102.0,
                    min_cell_w,
                    min_cell_h,
                );
                let raw_cell_w =
                    (avail.x - spacing * (cols.saturating_sub(1)) as f32) / cols as f32;
                let raw_cell_h =
                    (avail.y - spacing * (rows.saturating_sub(1)) as f32) / rows as f32;
                let needs_scroll = raw_cell_w < min_cell_w || raw_cell_h < min_cell_h;
                let cell_w = raw_cell_w.max(min_cell_w).floor();
                let cell_h = raw_cell_h.max(min_cell_h).floor();
                let cell_size = vec2(cell_w, cell_h);

                if needs_scroll {
                    ScrollArea::both()
                        .id_salt(format!("{}_scroll", self.id_prefix))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            self.render_camera_grid(
                                ui,
                                p,
                                cameras,
                                expected_sizes,
                                allow_reorder_remove,
                                cols,
                                rows,
                                spacing,
                                cell_size,
                                cam0_time,
                                &mut actions,
                            );
                        });
                } else {
                    self.render_camera_grid(
                        ui,
                        p,
                        cameras,
                        expected_sizes,
                        allow_reorder_remove,
                        cols,
                        rows,
                        spacing,
                        cell_size,
                        cam0_time,
                        &mut actions,
                    );
                }
            });

        let now_scrubbing = self.sync_drag.is_some() || self.card_slider_dragging;
        if was_scrubbing && !now_scrubbing && self.show_target_overlay {
            // Сразу запускаем детекцию мишени на следующем кадре после отпускания ползунка.
            ui.ctx().request_repaint();
        }

        actions
    }

    fn estimate_video_aspect(&self, expected_sizes: Option<&[(u32, u32)]>) -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for pl in self.players.iter().flatten() {
            let [w, h] = pl.meta.size;
            if w > 0 && h > 0 {
                sum += w as f32 / h as f32;
                count += 1;
            }
        }
        if count > 0 {
            return sum / count as f32;
        }
        if let Some(sizes) = expected_sizes {
            for &(w, h) in sizes {
                if w > 0 && h > 0 {
                    sum += w as f32 / h as f32;
                    count += 1;
                }
            }
            if count > 0 {
                return sum / count as f32;
            }
        }
        16.0 / 10.0
    }

    #[allow(clippy::too_many_arguments)]
    fn render_camera_grid(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cameras: &mut [CameraConfig],
        expected_sizes: Option<&[(u32, u32)]>,
        allow_reorder_remove: bool,
        cols: usize,
        rows: usize,
        spacing: f32,
        cell_size: Vec2,
        cam0_time: f64,
        actions: &mut DeckActions,
    ) {
        let total = cameras.len();
        ui.spacing_mut().item_spacing = vec2(spacing, spacing);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = vec2(spacing, spacing);
            for row in 0..rows {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = vec2(spacing, spacing);
                    for col in 0..cols {
                        let i = row * cols + col;
                        if i >= total {
                            break;
                        }
                        let expected = expected_sizes.and_then(|s| s.get(i).copied());
                        self.render_camera_card(
                            ui,
                            p,
                            i,
                            total,
                            &mut cameras[i],
                            cam0_time,
                            expected,
                            allow_reorder_remove,
                            cell_size,
                            actions,
                        );
                    }
                });
            }
        });
    }

    fn render_sync_bar(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        actions: &mut DeckActions,
    ) {
        Frame::new()
            .fill(p.bg_card)
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());

                // Строка 1: точные шаги по кадрам и сброс t0.
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Синхронный сдвиг")
                            .font(font_semibold(12.0))
                            .color(p.text_secondary),
                    );
                    ui.add_space(4.0);
                    Frame::new()
                        .fill(p.bg_track)
                        .stroke(Stroke::new(1.0, p.border_subtle))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(2))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 2.0;
                                for (label, delta) in [
                                    ("-100", -100i64),
                                    ("-10", -10),
                                    ("-1", -1),
                                    ("+1", 1),
                                    ("+10", 10),
                                    ("+100", 100),
                                ] {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(label)
                                                    .font(font_mono(11.0))
                                                    .color(p.text_primary),
                                            )
                                            .fill(p.bg_card)
                                            .stroke(Stroke::new(1.0, p.border_subtle))
                                            .corner_radius(CornerRadius::ZERO)
                                            .min_size(vec2(32.0, 20.0)),
                                        )
                                        .on_hover_text(
                                            "Сдвинуть все камеры одновременно с сохранением лага Δt",
                                        )
                                        .clicked()
                                    {
                                        self.step_all(delta);
                                        actions.offsets_changed = true;
                                    }
                                }
                            });
                        });

                    ui.separator();
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Сброс t₀")
                                    .size(11.5)
                                    .color(p.text_secondary),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::new(1.0, p.border_subtle))
                            .corner_radius(CornerRadius::ZERO)
                            .min_size(vec2(0.0, 24.0)),
                        )
                        .on_hover_text("Вернуть все камеры в 0.000 с (сбросит относительные лаги)")
                        .clicked()
                    {
                        self.reset_all_to_zero();
                        actions.offsets_changed = true;
                    }
                });

                ui.add_space(4.0);

                // Строка 2: полноширинный синхронный ползунок по общему диапазону всех камер.
                let live_range = self.current_sync_range();
                let (mut slider_val, max_span, enabled) = if let Some(drag) = &self.sync_drag {
                    (
                        drag.draft_sec.clamp(0.0, drag.span_sec),
                        drag.span_sec,
                        drag.span_sec > 1e-4,
                    )
                } else if let Some(r) = live_range {
                    (r.current_sec, r.span_sec, r.span_sec > 1e-4)
                } else {
                    (0.0, 1.0, false)
                };

                let readout = if enabled {
                    format!("{slider_val:.3} / {max_span:.3} с")
                } else if live_range.is_some() {
                    "0.000 / 0.000 с".to_owned()
                } else {
                    "—".to_owned()
                };

                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(readout)
                                .font(font_mono(11.5))
                                .color(p.text_secondary),
                        )
                        .on_hover_text(
                            "Позиция в общем синхронном диапазоне всех камер (лаги Δt сохраняются)",
                        );

                        ui.add_enabled_ui(enabled, |ui| {
                            let slider_w = (ui.available_width() - 8.0).max(80.0);
                            let resp = styled_timeline_slider(
                                ui,
                                p,
                                &mut slider_val,
                                0.0..=max_span.max(0.001),
                                slider_w,
                            )
                            .on_hover_text(if enabled {
                                "Общая перемотка всех камер с сохранением относительных лагов Δt"
                            } else {
                                "Общий диапазон исчерпан при текущих сдвигах — уменьшите разницу между камерами"
                            });

                            let dragged = resp.dragged();
                            let stopped = resp.drag_stopped();
                            let clicked_direct = resp.changed() && !dragged;

                            if dragged {
                                if self.sync_drag.is_none()
                                    && let Some((base_times, span_sec)) = self.capture_sync_anchor()
                                {
                                    self.sync_drag = Some(SyncSliderDrag {
                                        base_times,
                                        span_sec,
                                        draft_sec: slider_val.clamp(0.0, span_sec),
                                    });
                                }
                                if let Some(drag) = &mut self.sync_drag {
                                    let s = slider_val.clamp(0.0, drag.span_sec);
                                    drag.draft_sec = s;
                                    let base_times = drag.base_times.clone();
                                    if !self.any_player_busy() {
                                        self.seek_all_from_anchor(&base_times, s, true);
                                        actions.offsets_changed = true;
                                    }
                                }
                            } else if stopped || clicked_direct {
                                let anchor = self
                                    .sync_drag
                                    .take()
                                    .map(|d| (d.base_times, d.span_sec))
                                    .or_else(|| self.capture_sync_anchor());
                                if let Some((base_times, span_sec)) = anchor {
                                    let s = slider_val.clamp(0.0, span_sec);
                                    self.seek_all_from_anchor(&base_times, s, false);
                                    actions.offsets_changed = true;
                                }
                            } else if self.sync_drag.is_some() {
                                self.sync_drag = None;
                            }
                        });
                    });
                });
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn render_camera_card(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        idx: usize,
        total: usize,
        cam: &mut CameraConfig,
        cam0_time: f64,
        expected_size: Option<(u32, u32)>,
        allow_reorder_remove: bool,
        cell_size: Vec2,
        actions: &mut DeckActions,
    ) {
        let cam_color = p.camera_color(idx);
        let file_name = cam
            .video_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("Видео не выбрано");

        let (card_rect, _) = ui.allocate_exact_size(cell_size, egui::Sense::hover());
        ui.painter().rect(
            card_rect,
            CornerRadius::ZERO,
            p.bg_card,
            Stroke::new(1.0, p.border_subtle),
            egui::StrokeKind::Inside,
        );

        let inner_rect = card_rect.shrink(8.0);
        let mut card_ui = ui.new_child(
            UiBuilder::new()
                .id_salt((&self.id_prefix, "card", idx))
                .max_rect(inner_rect)
                .layout(Layout::top_down(Align::Min)),
        );
        // Восстанавливаем стандартный внутренний item_spacing внутри карточки
        // (снаружи у сетки был spacing = 10px).
        card_ui.spacing_mut().item_spacing = vec2(8.0, 5.0);

        let has_player = self.players.get(idx).and_then(|s| s.as_ref()).is_some();
        let sync_preview_t = self
            .sync_drag
            .as_ref()
            .and_then(|d| d.base_times.get(idx).and_then(|&b| b).map(|b| b + d.draft_sec));

        // 1. Заголовок карточки камеры (точная высота сверху).
        Panel::top((&self.id_prefix, "card_hdr", idx))
            .frame(Frame::NONE)
            .show_separator_line(false)
            .show(&mut card_ui, |ui| {
                ui.horizontal(|ui| {
                    camera_bar(ui, cam_color);

                    ui.label(
                        RichText::new(format!("Камера {idx}"))
                            .font(font_semibold(12.5))
                            .color(p.text_primary),
                    );
                    ui.add(egui::Label::new(muted(file_name, p)).truncate())
                        .on_hover_text(cam.video_path.display().to_string());

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if allow_reorder_remove {
                            if ghost_icon_button(ui, p, Icon::Close, "Убрать камеру").clicked() {
                                actions.remove = Some(idx);
                            }
                            if idx + 1 < total
                                && ghost_icon_button(ui, p, Icon::ArrowDown, "Переместить ниже")
                                    .clicked()
                            {
                                actions.move_down = Some(idx);
                            }
                            if idx > 0
                                && ghost_icon_button(ui, p, Icon::ArrowUp, "Переместить выше")
                                    .clicked()
                            {
                                actions.move_up = Some(idx);
                            }
                        }

                        if let Some(Some(player)) = self.players.get(idx) {
                            let [w, h] = player.meta.size;
                            let fps = player.meta.fps;
                            let size_mismatch = expected_size.is_some_and(|exp| exp != (w, h));
                            let badge_color = if size_mismatch {
                                p.err
                            } else {
                                p.text_muted
                            };
                            let label = format!("{w}×{h}  {fps:.0} fps");
                            let resp = ui.label(
                                RichText::new(label).font(font_mono(11.0)).color(badge_color),
                            );
                            if let Some((ew, eh)) = expected_size
                                && size_mismatch
                            {
                                resp.on_hover_text(format!(
                                    "Несовпадение с паспортом калибровки: ожидается {ew}×{eh}"
                                ));
                            }

                            if self.show_target_overlay {
                                if self.overlay_pending.get(idx).copied().unwrap_or(false) {
                                    ui.label(caption("детекция…", p));
                                } else if let Some(Some(corners)) = self.overlay_corners.get(idx) {
                                    let c = if *corners > 0 { p.ok } else { p.warn };
                                    ui.label(
                                        RichText::new(format!("{corners} угл."))
                                            .font(font_mono(11.0))
                                            .color(c),
                                    );
                                }
                            }
                        }
                    });
                });
                ui.add_space(4.0);
            });

        // 2. Панель перемотки и точного времени камеры (точная высота снизу).
        if has_player {
            Panel::bottom((&self.id_prefix, "card_ctl", idx))
                .frame(Frame::NONE)
                .show_separator_line(false)
                .show(&mut card_ui, |ui| {
                    ui.add_space(4.0);
                    let Some(Some(player)) = self.players.get_mut(idx) else {
                        return;
                    };
                    let max_time = player.meta.max_seek_sec.max(0.001);
                    let draft_id = Id::unique((&self.id_prefix, "slider_draft", idx));
                    let draft = ui
                        .ctx()
                        .data_mut(|d| *d.get_temp_mut_or_default::<Option<f64>>(draft_id));
                    let base_display = sync_preview_t.unwrap_or_else(|| player.target_time_sec());
                    let mut requested = draft.unwrap_or(base_display).clamp(0.0, max_time);
                    let mut live_display = requested;

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        if icon_button(ui, p, Icon::FastBack, false, "-10 кадров").clicked() {
                            player.step_frames(-10);
                        }
                        if icon_button(ui, p, Icon::StepBack, false, "-1 кадр").clicked() {
                            player.step_frames(-1);
                        }
                        if icon_button(ui, p, Icon::StepForward, false, "+1 кадр").clicked() {
                            player.step_frames(1);
                        }
                        if icon_button(ui, p, Icon::FastForward, false, "+10 кадров").clicked() {
                            player.step_frames(10);
                        }

                        let slider_w = (ui.available_width() - 8.0).max(60.0);
                        let resp =
                            styled_timeline_slider(ui, p, &mut requested, 0.0..=max_time, slider_w);
                        let released =
                            resp.drag_stopped() || (resp.changed() && !resp.dragged());
                        if resp.dragged() {
                            self.card_slider_dragging = true;
                            live_display = requested;
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, Some(requested)));
                            if !player.busy {
                                player.request_time_if_changed(requested);
                            }
                        } else if released {
                            live_display = requested;
                            player.seek_time(requested);
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                            actions.offsets_changed = true;
                        } else if draft.is_some() {
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                        }
                    });

                    // Нижняя строка: точный ввод времени/кадра + лаг Δt относительно камеры 0.
                    ui.horizontal(|ui| {
                        ui.label(caption("t₀:", p));
                        let mut t_edit = live_display;
                        let t_resp = ui.add(
                            DragValue::new(&mut t_edit)
                                .range(0.0..=player.meta.max_seek_sec.max(0.0))
                                .speed(0.01)
                                .fixed_decimals(3)
                                .suffix(" с"),
                        );
                        if t_resp.changed() {
                            player.seek_time(t_edit);
                            cam.start_time_in_seconds = t_edit;
                            actions.offsets_changed = true;
                        }

                        let mut frame_edit = player.current_frame;
                        let max_frame = player.meta.total_frames.saturating_sub(1);
                        let f_resp = ui.add(
                            DragValue::new(&mut frame_edit)
                                .range(0..=max_frame)
                                .prefix("#"),
                        );
                        if f_resp.changed() {
                            player.seek_frame(frame_edit);
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if idx > 0 {
                                let dt = live_display - cam0_time;
                                ui.label(mono_muted(format!("Δ {dt:+.3} с"), p))
                                    .on_hover_text("Смещение времени относительно камеры 0");
                            } else {
                                ui.label(caption("опорная", p));
                            }
                            if player.busy {
                                ui.label(caption("…", p));
                            }
                            if let Some(err) = &player.error {
                                ui.label(
                                    RichText::new("ошибка seek")
                                        .size(11.0)
                                        .color(p.err),
                                )
                                .on_hover_text(err);
                            }
                        });
                    });
                });
        }

        // 3. Область кадра видео — ровно всё оставшееся пространство между заголовком и контролами.
        CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(p.bg_canvas)
                    .corner_radius(CornerRadius::ZERO),
            )
            .show(&mut card_ui, |ui| {
                let frame_rect_size = ui.available_size().max(vec2(64.0, 48.0));
                ui.allocate_ui_with_layout(
                    frame_rect_size,
                    Layout::centered_and_justified(egui::Direction::TopDown),
                    |ui| {
                        if let Some(Some(err)) = self.open_errors.get(idx) {
                            ui.colored_label(p.err, format!("Ошибка открытия: {err}"));
                        } else if let Some(Some(player)) = self.players.get(idx) {
                            let tex = if self.show_target_overlay {
                                self.overlay_textures
                                    .get(idx)
                                    .and_then(|t| t.as_ref())
                                    .or(player.texture.as_ref())
                            } else {
                                player.texture.as_ref()
                            };
                            if let Some(tex) = tex {
                                ui.add(
                                    Image::new(tex)
                                        .max_size(frame_rect_size)
                                        .shrink_to_fit(),
                                );
                            } else {
                                ui.label(muted("Загрузка кадра…", p));
                            }
                        } else {
                            ui.label(muted("Выберите видеофайл", p));
                        }
                    },
                );
            });
    }
}

/// Единый прецизионный таймлайн-ползунок для карточек камер и общей синхронной панели.
fn styled_timeline_slider(
    ui: &mut Ui,
    p: &Palette,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    width: f32,
) -> egui::Response {
    precision_slider_f64(ui, p, value, range, width)
}

/// Считает общий синхронный диапазон `[0 .. span_sec]` и текущую позицию `current_sec`
/// по набору пар `(current_time_sec, max_seek_sec)` всех открытых камер.
fn compute_sync_range(cam_states: &[(f64, f64)]) -> Option<SyncRange> {
    if cam_states.is_empty() {
        return None;
    }
    let mut back_headroom = f64::INFINITY;
    let mut fwd_headroom = f64::INFINITY;
    for &(t, max_t) in cam_states {
        let max_clamped = max_t.max(0.0);
        let t_clamped = t.clamp(0.0, max_clamped);
        back_headroom = back_headroom.min(t_clamped);
        fwd_headroom = fwd_headroom.min((max_clamped - t_clamped).max(0.0));
    }
    let span = (back_headroom + fwd_headroom).max(0.0);
    Some(SyncRange {
        current_sec: back_headroom.clamp(0.0, span),
        span_sec: span,
    })
}

/// Выбирает раскладку сетки `(cols, rows)`, максимизирующую видимую площадь кадра видео
/// без лишнего скролла. Если без скролла все камеры не вмещаются, укладывает максимум
/// колонок по ширине, чтобы прокрутка оставалась только вертикальной.
#[allow(clippy::too_many_arguments)]
fn choose_optimal_grid(
    total: usize,
    avail_w: f32,
    avail_h: f32,
    video_aspect: f32,
    spacing: f32,
    chrome_w: f32,
    chrome_h: f32,
    min_cell_w: f32,
    min_cell_h: f32,
) -> (usize, usize) {
    if total <= 1 {
        return (1, 1);
    }
    let aspect = if video_aspect.is_finite() && video_aspect > 0.1 {
        video_aspect
    } else {
        16.0 / 10.0
    };

    let mut best_fit: Option<(usize, usize, f32, usize)> = None;
    for cols in 1..=total {
        let rows = total.div_ceil(cols);
        // Пропускаем избыточное число колонок, дающее то же число строк.
        if cols > 1 && total.div_ceil(cols - 1) == rows {
            continue;
        }
        let cell_w = (avail_w - spacing * (cols - 1) as f32) / cols as f32;
        let cell_h = (avail_h - spacing * (rows - 1) as f32) / rows as f32;
        if cell_w < min_cell_w || cell_h < min_cell_h {
            continue;
        }
        let img_w = (cell_w - chrome_w).max(1.0);
        let img_h = (cell_h - chrome_h).max(1.0);
        let vid_w = img_w.min(img_h * aspect);
        let vid_h = vid_w / aspect;
        let area = vid_w * vid_h;
        let empty_slots = cols * rows - total;

        let better = match best_fit {
            None => true,
            Some((_, _, best_area, best_empty)) => {
                area > best_area + 1.0 || ((area - best_area).abs() <= 1.0 && empty_slots < best_empty)
            }
        };
        if better {
            best_fit = Some((cols, rows, area, empty_slots));
        }
    }

    if let Some((cols, rows, _, _)) = best_fit {
        return (cols, rows);
    }

    // Если все карточки физически не помещаются — помещаем максимум колонок по ширине,
    // чтобы скролл был только вертикальным.
    let max_horiz_cols = ((avail_w + spacing) / (min_cell_w + spacing))
        .floor()
        .max(1.0) as usize;
    let cols = max_horiz_cols.min(total).max(1);
    let rows = total.div_ceil(cols);
    (cols, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimal_grid_stacks_two_landscape_videos_in_square_viewport() {
        // Типичное соотношение окна со скриншота (~940x830) и видео 1280x800 (1.6:1):
        // друг над другом (1x2) даёт существенно больший кадр, чем рядом (2x1).
        let (cols, rows) =
            choose_optimal_grid(2, 940.0, 830.0, 1280.0 / 800.0, 10.0, 16.0, 102.0, 280.0, 210.0);
        assert_eq!((cols, rows), (1, 2));
    }

    #[test]
    fn optimal_grid_places_two_landscape_videos_side_by_side_in_wide_viewport() {
        let (cols, rows) =
            choose_optimal_grid(2, 1550.0, 830.0, 1280.0 / 800.0, 10.0, 16.0, 102.0, 280.0, 210.0);
        assert_eq!((cols, rows), (2, 1));
    }

    #[test]
    fn optimal_grid_places_two_portrait_videos_side_by_side_in_square_viewport() {
        let (cols, rows) =
            choose_optimal_grid(2, 940.0, 830.0, 800.0 / 1280.0, 10.0, 16.0, 102.0, 280.0, 210.0);
        assert_eq!((cols, rows), (2, 1));
    }

    #[test]
    fn optimal_grid_handles_three_and_four_cameras() {
        assert_eq!(
            choose_optimal_grid(3, 1000.0, 820.0, 1.6, 10.0, 16.0, 102.0, 280.0, 210.0),
            (2, 2)
        );
        assert_eq!(
            choose_optimal_grid(4, 1200.0, 820.0, 1.6, 10.0, 16.0, 102.0, 280.0, 210.0),
            (2, 2)
        );
    }

    #[test]
    fn sync_range_preserves_lags_across_full_span() {
        // 2 камеры: t0=1.217, t1=2.625, обе по 120 с (лаг +1.408 с).
        let r = compute_sync_range(&[(1.217, 120.0), (2.625, 120.0)]).expect("range");
        assert!((r.current_sec - 1.217).abs() < 1e-9);
        assert!((r.span_sec - (120.0 - 1.408)).abs() < 1e-9);

        // 3 камеры с разной длиной и разнознаковыми лагами.
        let r3 = compute_sync_range(&[(10.0, 60.0), (15.0, 50.0), (8.0, 70.0)]).expect("range3");
        assert!((r3.current_sec - 8.0).abs() < 1e-9);
        assert!((r3.span_sec - 43.0).abs() < 1e-9);

        // Нулевое пересечение, когда одна камера в 0, а другая на самом конце.
        let r0 = compute_sync_range(&[(0.0, 10.0), (10.0, 10.0)]).expect("range0");
        assert_eq!(r0.current_sec, 0.0);
        assert_eq!(r0.span_sec, 0.0);
    }
}
