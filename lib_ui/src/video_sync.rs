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
    Palette, camera_bar, caption, compact_button, font_mono, font_semibold, mono_muted, muted,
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

/// Логическое (эталонное) время камеры на общей временной оси.
///
/// Хранится отдельно от фактического PTS декодированного кадра (`player.current_time_sec`),
/// чтобы квантование PTS, разные FPS, VFR-разрывы и ошибки seek у края клипа
/// не накапливали дрейф относительных лагов `Δt` при работе с общим таймлайном.
#[derive(Debug, Clone, Copy, PartialEq)]
struct LogicalSlot {
    /// Точное целевое время камеры в `[0.0, max_seek_sec]`, с.
    time_sec: f64,
    /// Принять фактический PTS декодера в `time_sec`, когда завершится текущая
    /// индивидуальная операция на карточке (`step_frames`, `seek_frame`, ползунок карточки).
    /// Сбрасывается при любом общем синхронном действии.
    adopt_decoded_on_idle: bool,
}

/// Набор асинхронных видеоплееров и состояние подсветки мишени.
pub struct VideoSyncDeck {
    id_prefix: String,
    players: Vec<Option<AsyncVideoPlayer>>,
    logical_slots: Vec<Option<LogicalSlot>>,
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
            logical_slots: Vec::new(),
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
        if new_paths == self.cached_paths
            && self.players.len() == new_paths.len()
            && self.logical_slots.len() == new_paths.len()
        {
            return;
        }

        let mut old_by_path: Vec<(PathBuf, Option<AsyncVideoPlayer>, Option<LogicalSlot>)> = self
            .cached_paths
            .drain(..)
            .zip(self.players.drain(..))
            .zip(self.logical_slots.drain(..))
            .map(|((path, player), logical)| (path, player, logical))
            .collect();

        let mut next_players = Vec::with_capacity(cameras.len());
        let mut next_logical = Vec::with_capacity(cameras.len());
        let mut next_errors = Vec::with_capacity(cameras.len());

        for (i, cam) in cameras.iter().enumerate() {
            if cam.video_path.as_os_str().is_empty() {
                next_players.push(None);
                next_logical.push(None);
                next_errors.push(None);
                continue;
            }
            if let Some(pos) = old_by_path.iter().position(|(p, _, _)| *p == cam.video_path) {
                let (_, existing, existing_logical) = old_by_path.swap_remove(pos);
                next_players.push(existing);
                next_logical.push(existing_logical);
                next_errors.push(None);
            } else {
                let tex_name = format!("{}_cam_{i}_{}", self.id_prefix, cam.video_path.display());
                match AsyncVideoPlayer::open(&cam.video_path, cam.start_time_in_seconds, tex_name, ctx) {
                    Ok(player) => {
                        let max_seek = player.meta.max_seek_sec.max(0.0);
                        let init_t = initial_logical_time(
                            cam.start_time_in_seconds,
                            player.current_time_sec,
                            max_seek,
                            player.error.is_none(),
                        );
                        next_players.push(Some(player));
                        next_logical.push(Some(LogicalSlot {
                            time_sec: init_t,
                            adopt_decoded_on_idle: false,
                        }));
                        next_errors.push(None);
                    }
                    Err(e) => {
                        next_players.push(None);
                        next_logical.push(None);
                        next_errors.push(Some(e));
                    }
                }
            }
        }

        self.players = next_players;
        self.logical_slots = next_logical;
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
            let Some(player) = slot else { continue };
            let got_frame = player.poll(ctx);
            if got_frame {
                // На новом кадре сразу убираем устаревший оверлей, чтобы показывался живой кадр.
                if let Some(tex) = self.overlay_textures.get_mut(i) {
                    *tex = None;
                }
                if let Some(c) = self.overlay_corners.get_mut(i) {
                    *c = None;
                }
            }
            // Принимаем фактический PTS декодера в логическое время ТОЛЬКО после
            // завершения индивидуальной правки этой камеры (`adopt_decoded_on_idle`)
            // и только когда декодер догнал последнюю команду (`!player.busy`).
            // Общий таймлайн и синхронный шаг `logical_slots` квантованием PTS не переписывают.
            if !player.busy
                && let Some(Some(logical)) = self.logical_slots.get_mut(i)
                && let Some(adopted) = resolve_idle_adoption(
                    logical,
                    player.current_time_sec,
                    player.meta.max_seek_sec,
                )
            {
                if let Some(cam) = cameras.get_mut(i)
                    && self.cached_paths.get(i) == Some(&cam.video_path)
                {
                    cam.start_time_in_seconds = adopted;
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
    /// камеры 0) в логическом времени с общим ограничением границ, чтобы относительные
    /// лаги `Δt` сохранялись без накопления дрейфа даже при разных FPS, VFR и у краёв клипов.
    pub fn step_all(&mut self, delta_frames: i64) -> bool {
        if delta_frames == 0 {
            return false;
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
        let raw_dt = delta_frames as f64 / ref_fps;
        let states = self.logical_cam_states();
        let Some(next_times) = step_logical_times(&states, raw_dt) else {
            return false;
        };
        for ((slot, logical), next_t) in self
            .players
            .iter_mut()
            .zip(self.logical_slots.iter_mut())
            .zip(next_times)
        {
            if let (Some(player), Some(t)) = (slot, next_t) {
                *logical = Some(LogicalSlot {
                    time_sec: t,
                    adopt_decoded_on_idle: false,
                });
                player.seek_time(t);
            }
        }
        true
    }

    /// Сбросить все камеры в `0.0` с.
    pub fn reset_all_to_zero(&mut self) {
        self.sync_drag = None;
        for (slot, logical) in self.players.iter_mut().zip(self.logical_slots.iter_mut()) {
            if let Some(player) = slot {
                *logical = Some(LogicalSlot {
                    time_sec: 0.0,
                    adopt_decoded_on_idle: false,
                });
                player.seek_time(0.0);
            }
        }
    }

    fn logical_time(&self, idx: usize) -> Option<f64> {
        self.logical_slots
            .get(idx)
            .and_then(|slot| slot.as_ref())
            .map(|slot| slot.time_sec)
    }

    fn logical_cam_states(&self) -> Vec<Option<(f64, f64)>> {
        self.players
            .iter()
            .zip(self.logical_slots.iter())
            .map(|(player, logical)| match (player, logical) {
                (Some(pl), Some(l)) => Some((l.time_sec, pl.meta.max_seek_sec.max(0.0))),
                (Some(pl), None) => Some((pl.target_time_sec(), pl.meta.max_seek_sec.max(0.0))),
                _ => None,
            })
            .collect()
    }

    fn current_sync_range(&self) -> Option<SyncRange> {
        let states: Vec<(f64, f64)> = self.logical_cam_states().into_iter().flatten().collect();
        compute_sync_range(&states)
    }

    fn capture_sync_anchor(&self) -> Option<(Vec<Option<f64>>, f64)> {
        let states = self.logical_cam_states();
        build_sync_anchor(&states)
    }

    fn any_player_busy(&self) -> bool {
        self.players.iter().flatten().any(|pl| pl.busy)
    }

    fn seek_all_from_anchor(
        &mut self,
        base_times: &[Option<f64>],
        span_sec: f64,
        pos_sec: f64,
        preview: bool,
    ) -> bool {
        let max_seeks: Vec<Option<f64>> = self
            .players
            .iter()
            .map(|slot| slot.as_ref().map(|pl| pl.meta.max_seek_sec.max(0.0)))
            .collect();
        let targets = apply_sync_anchor(base_times, span_sec, pos_sec, &max_seeks);
        let mut changed = false;
        for ((slot, logical), target_opt) in self
            .players
            .iter_mut()
            .zip(self.logical_slots.iter_mut())
            .zip(targets)
        {
            if let (Some(player), Some(target)) = (slot, target_opt) {
                let prev_t = logical.map(|l| l.time_sec);
                if prev_t.is_none_or(|prev| (prev - target).abs() >= 1e-9) {
                    changed = true;
                }
                *logical = Some(LogicalSlot {
                    time_sec: target,
                    adopt_decoded_on_idle: false,
                });
                if preview {
                    player.request_time_if_changed(target);
                } else {
                    player.seek_time(target);
                    changed = true;
                }
            }
        }
        changed
    }

    /// Записать текущие логические времена камер в `cameras[i].start_time_in_seconds`.
    /// Копирует только если путь камеры совпадает с открытым плеером (защита после swap).
    pub fn sync_offsets_into(&self, cameras: &mut [CameraConfig]) {
        for (i, cam) in cameras.iter_mut().enumerate() {
            if self.cached_paths.get(i) == Some(&cam.video_path)
                && let Some(t) = self.logical_time(i)
            {
                cam.start_time_in_seconds = t;
            }
        }
    }

    /// Принудительно перемотать плееры к `cameras[i].start_time_in_seconds` (после загрузки YAML).
    pub fn seek_to_config_offsets(&mut self, cameras: &[CameraConfig]) {
        self.sync_drag = None;
        for ((cam, slot), logical) in cameras
            .iter()
            .zip(self.players.iter_mut())
            .zip(self.logical_slots.iter_mut())
        {
            if let Some(player) = slot {
                let clamped = sanitize_time(cam.start_time_in_seconds, player.meta.max_seek_sec);
                // При старте в 0.0 принимаем фактический PTS первого кадра (как при открытии),
                // если поток начинается не с 0; для явного ненулевого офсета сохраняем точное значение YAML.
                *logical = Some(LogicalSlot {
                    time_sec: clamped,
                    adopt_decoded_on_idle: clamped == 0.0,
                });
                player.seek_time(clamped);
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
            .or_else(|| self.logical_time(0))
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
        // Держим `cameras[i].start_time_in_seconds` синхронными с логическим временем
        // на том же кадре (не дожидаясь декодера и не затирая квантованным PTS).
        if actions.offsets_changed {
            self.sync_offsets_into(cameras);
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
                                    if compact_button(
                                        ui,
                                        p,
                                        label,
                                        font_mono(11.0),
                                        vec2(32.0, 22.0),
                                        p.bg_card,
                                    )
                                        .on_hover_text(
                                            "Сдвинуть все камеры одновременно с сохранением лага Δt",
                                        )
                                        .clicked()
                                        && self.step_all(delta)
                                    {
                                        actions.offsets_changed = true;
                                    }
                                }
                            });
                        });

                    ui.separator();
                    if compact_button(
                        ui,
                        p,
                        "Сброс t₀",
                        egui::FontId::proportional(11.5),
                        vec2(0.0, 24.0),
                        Color32::TRANSPARENT,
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
                                    let span_sec = drag.span_sec;
                                    if !self.any_player_busy()
                                        && self.seek_all_from_anchor(&base_times, span_sec, s, true)
                                    {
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
                                    if self.seek_all_from_anchor(&base_times, span_sec, s, false) {
                                        actions.offsets_changed = true;
                                    }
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
                    let (Some(Some(player)), Some(Some(logical))) = (
                        self.players.get_mut(idx),
                        self.logical_slots.get_mut(idx),
                    ) else {
                        return;
                    };
                    let max_seek = player.meta.max_seek_sec.max(0.0);
                    let max_time = max_seek.max(0.001);
                    let draft_id = Id::unique((&self.id_prefix, "slider_draft", idx));
                    let draft = ui
                        .ctx()
                        .data_mut(|d| *d.get_temp_mut_or_default::<Option<f64>>(draft_id));
                    let base_display = sync_preview_t.unwrap_or(logical.time_sec);
                    let mut requested = draft.unwrap_or(base_display).clamp(0.0, max_time);
                    let mut live_display = requested;

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        let mut step_delta = 0i64;
                        if icon_button(ui, p, Icon::FastBack, false, "-10 кадров").clicked() {
                            step_delta = -10;
                        }
                        if icon_button(ui, p, Icon::StepBack, false, "-1 кадр").clicked() {
                            step_delta = -1;
                        }
                        if icon_button(ui, p, Icon::StepForward, false, "+1 кадр").clicked() {
                            step_delta = 1;
                        }
                        if icon_button(ui, p, Icon::FastForward, false, "+10 кадров").clicked() {
                            step_delta = 10;
                        }
                        if step_delta != 0 {
                            let fps = if player.meta.fps.is_finite() && player.meta.fps > 0.0 {
                                player.meta.fps as f64
                            } else {
                                30.0
                            };
                            let base_t = card_step_base_time(
                                *logical,
                                player.current_time_sec,
                                max_seek,
                                player.busy,
                            );
                            logical.time_sec = (base_t + step_delta as f64 / fps).clamp(0.0, max_seek);
                            logical.adopt_decoded_on_idle = true;
                            live_display = logical.time_sec;
                            player.step_frames(step_delta);
                            actions.offsets_changed = true;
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
                            let clamped = requested.clamp(0.0, max_seek);
                            live_display = clamped;
                            logical.time_sec = clamped;
                            logical.adopt_decoded_on_idle = true;
                            player.seek_time(clamped);
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                            actions.offsets_changed = true;
                        } else if draft.is_some() {
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                            logical.adopt_decoded_on_idle = false;
                            live_display = logical.time_sec;
                            player.seek_time(logical.time_sec);
                        }
                    });

                    // Нижняя строка: точный ввод времени/кадра + лаг Δt относительно камеры 0.
                    ui.horizontal(|ui| {
                        ui.label(caption("t₀:", p));
                        let mut t_edit = live_display;
                        let t_resp = ui.add(
                            DragValue::new(&mut t_edit)
                                .range(0.0..=max_seek)
                                .speed(0.01)
                                .fixed_decimals(3)
                                .suffix(" с"),
                        );
                        if t_resp.changed() {
                            let clamped = t_edit.clamp(0.0, max_seek);
                            logical.time_sec = clamped;
                            logical.adopt_decoded_on_idle = false;
                            live_display = clamped;
                            player.seek_time(clamped);
                            cam.start_time_in_seconds = clamped;
                            actions.offsets_changed = true;
                        }
                        t_resp.on_hover_text(format!(
                            "Фактический PTS показанного кадра: {:.3} с",
                            player.current_time_sec
                        ));

                        let mut frame_edit = player.current_frame;
                        let max_frame = player.meta.total_frames.saturating_sub(1);
                        let f_resp = ui.add(
                            DragValue::new(&mut frame_edit)
                                .range(0..=max_frame)
                                .prefix("#"),
                        );
                        if f_resp.changed() {
                            let fps = if player.meta.fps.is_finite() && player.meta.fps > 0.0 {
                                player.meta.fps as f64
                            } else {
                                30.0
                            };
                            logical.time_sec = (frame_edit as f64 / fps).clamp(0.0, max_seek);
                            logical.adopt_decoded_on_idle = true;
                            player.seek_frame(frame_edit);
                            actions.offsets_changed = true;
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
                            } else if !player.busy
                                && self.sync_drag.is_none()
                                && !self.card_slider_dragging
                            {
                                let frame_dt = if player.meta.fps.is_finite() && player.meta.fps > 0.0 {
                                    1.0 / player.meta.fps as f64
                                } else {
                                    1.0 / 30.0
                                };
                                let skew = player.current_time_sec - live_display;
                                if skew.abs() > frame_dt * 1.5 {
                                    ui.label(
                                        RichText::new("разрыв PTS")
                                            .size(11.0)
                                            .color(p.warn),
                                    )
                                    .on_hover_text(format!(
                                        "Показанный кадр ({:.3} с) отличается от цели ({:.3} с) на {:+.0} мс — \
                                         возможен разрыв VFR или конец видеопотока",
                                        player.current_time_sec,
                                        live_display,
                                        skew * 1000.0
                                    ));
                                }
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

/// Приводит произвольное (в том числе невалидное NaN/Inf) время в `[0.0, max_t]`.
fn sanitize_time(t: f64, max_t: f64) -> f64 {
    let max_clamped = if max_t.is_finite() { max_t.max(0.0) } else { 0.0 };
    if t.is_finite() {
        t.clamp(0.0, max_clamped)
    } else {
        0.0
    }
}

/// Выбирает начальное логическое время при открытии видео:
/// если начальный seek к `requested_start > 0` успешен — сохраняет точный офсет конфига,
/// иначе (старт в 0 или ошибка seek) берёт фактический PTS открытого кадра.
fn initial_logical_time(
    requested_start: f64,
    decoded_pts: f64,
    max_seek: f64,
    seek_ok: bool,
) -> f64 {
    let req = sanitize_time(requested_start, max_seek);
    if seek_ok && req > 0.0 {
        req
    } else {
        sanitize_time(decoded_pts, max_seek)
    }
}

/// Опорное время для индивидуального шага карточки `step_frames`:
/// пока декодер занят предыдущей командой (включая общий seek), воркер применит шаг
/// поверх неё — отталкиваемся от `logical.time_sec`, а не от устаревшего `current_pts`.
fn card_step_base_time(
    logical: LogicalSlot,
    current_pts: f64,
    max_seek: f64,
    player_busy: bool,
) -> f64 {
    if player_busy || logical.adopt_decoded_on_idle {
        sanitize_time(logical.time_sec, max_seek)
    } else {
        sanitize_time(current_pts, max_seek)
    }
}

/// Завершает отложенное принятие фактического PTS декодера после индивидуальной
/// операции на карточке (`adopt_decoded_on_idle`). Возвращает `Some(new_t)`, если
/// логическое время действительно изменилось и конфиг нужно обновить.
fn resolve_idle_adoption(
    logical: &mut LogicalSlot,
    current_pts: f64,
    max_seek: f64,
) -> Option<f64> {
    if !logical.adopt_decoded_on_idle {
        return None;
    }
    let adopted = sanitize_time(current_pts, max_seek);
    let changed = (logical.time_sec - adopted).abs() >= 1e-9;
    logical.time_sec = adopted;
    logical.adopt_decoded_on_idle = false;
    changed.then_some(adopted)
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
        let max_clamped = if max_t.is_finite() { max_t.max(0.0) } else { 0.0 };
        let t_clamped = sanitize_time(t, max_clamped);
        back_headroom = back_headroom.min(t_clamped);
        fwd_headroom = fwd_headroom.min((max_clamped - t_clamped).max(0.0));
    }
    let span = (back_headroom + fwd_headroom).max(0.0);
    Some(SyncRange {
        current_sec: back_headroom.clamp(0.0, span),
        span_sec: span,
    })
}

/// Фиксирует базовые смещения `base_times` и общую длину диапазона `span_sec`
/// по логическим парам `(time_sec, max_seek_sec)` всех открытых камер.
fn build_sync_anchor(cam_states: &[Option<(f64, f64)>]) -> Option<(Vec<Option<f64>>, f64)> {
    let active: Vec<(f64, f64)> = cam_states.iter().copied().flatten().collect();
    let range = compute_sync_range(&active)?;
    let base_times = cam_states
        .iter()
        .map(|slot| {
            slot.map(|(t, max_t)| {
                let clamped = sanitize_time(t, max_t);
                (clamped - range.current_sec).max(0.0)
            })
        })
        .collect();
    Some((base_times, range.span_sec))
}

/// Вычисляет целевые логические времена всех камер для позиции `pos_sec` на общем таймлайне.
fn apply_sync_anchor(
    base_times: &[Option<f64>],
    span_sec: f64,
    pos_sec: f64,
    max_seeks: &[Option<f64>],
) -> Vec<Option<f64>> {
    let s = sanitize_time(pos_sec, span_sec);
    base_times
        .iter()
        .zip(max_seeks.iter())
        .map(|(base, max_t)| match (base, max_t) {
            (Some(b), Some(m)) => Some(sanitize_time(*b + s, *m)),
            _ => None,
        })
        .collect()
}

/// Сдвигает все открытые камеры на единое `delta_sec` с общим ограничением границ,
/// гарантирующим сохранение относительных лагов `Δt`.
fn step_logical_times(
    cam_states: &[Option<(f64, f64)>],
    delta_sec: f64,
) -> Option<Vec<Option<f64>>> {
    if !delta_sec.is_finite() {
        return None;
    }
    let mut max_fwd = f64::INFINITY;
    let mut max_back = f64::INFINITY;
    let mut any_open = false;
    for &(t, max_t) in cam_states.iter().flatten() {
        any_open = true;
        let max_clamped = if max_t.is_finite() { max_t.max(0.0) } else { 0.0 };
        let t_clamped = sanitize_time(t, max_clamped);
        max_fwd = max_fwd.min((max_clamped - t_clamped).max(0.0));
        max_back = max_back.min(t_clamped);
    }
    if !any_open {
        return None;
    }
    let dt = if delta_sec > 0.0 {
        delta_sec.min(max_fwd)
    } else {
        -(-delta_sec).min(max_back)
    };
    if dt.abs() < 1e-9 {
        return None;
    }
    Some(
        cam_states
            .iter()
            .map(|slot| {
                slot.map(|(t, max_t)| sanitize_time(sanitize_time(t, max_t) + dt, max_t))
            })
            .collect(),
    )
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

    #[test]
    fn step_logical_times_has_zero_drift_across_mixed_fps_and_quantization() {
        // Камера 0: 60 fps, камера 1: 30 fps (ранее при +1 кадре по 60 fps камера 1
        // застревала на кадре 0 навсегда из-за округления PTS в ближайший кадр).
        // Камера 2: 25 fps (ранее на каждом +1 уезжала вперёд на +6.7 мс).
        let fps = [60.0_f64, 30.0_f64, 25.0_f64];
        let max_seeks = [20.0, 20.0, 20.0];
        let mut logical = [Some(0.5), Some(1.75), Some(0.2)];
        let init_lag_1 = logical[1].unwrap() - logical[0].unwrap();
        let init_lag_2 = logical[2].unwrap() - logical[0].unwrap();
        let dt = 1.0 / fps[0];

        for _ in 0..120 {
            let states: Vec<Option<(f64, f64)>> = logical
                .iter()
                .zip(max_seeks.iter())
                .map(|(t, &m)| t.map(|v| (v, m)))
                .collect();
            let next = step_logical_times(&states, dt).expect("step");
            logical.copy_from_slice(&next[..3]);
        }

        let t0 = logical[0].unwrap();
        let t1 = logical[1].unwrap();
        let t2 = logical[2].unwrap();
        assert!((t0 - 2.5).abs() < 1e-9);
        assert!(((t1 - t0) - init_lag_1).abs() < 1e-12);
        assert!(((t2 - t0) - init_lag_2).abs() < 1e-12);

        // При декодировании в ближайший кадр каждая камера попадает на правильный кадр,
        // а не застревает и не убегает.
        let decoded_0 = (t0 * fps[0]).round() / fps[0];
        let decoded_1 = (t1 * fps[1]).round() / fps[1];
        let decoded_2 = (t2 * fps[2]).round() / fps[2];
        assert!((decoded_0 - 2.5).abs() <= 0.5 / fps[0] + 1e-9);
        assert!((decoded_1 - 3.75).abs() <= 0.5 / fps[1] + 1e-9);
        assert!((decoded_2 - 2.2).abs() <= 0.5 / fps[2] + 1e-9);
    }

    #[test]
    fn repeated_shared_timeline_seeks_preserve_exact_lags_and_clamp_boundaries() {
        let max_seeks = [Some(10.0), None, Some(12.0), Some(9.5)];
        let mut logical = vec![Some(1.2), None, Some(2.7), Some(0.4)];
        let lag_2 = 2.7 - 1.2;
        let lag_3 = 0.4 - 1.2;

        // Серия прыжков по общему таймлайну, включая оба края (0.0 и span_sec).
        for pos in [0.0, 4.321, 99.0, 0.0, 7.5, 2.123] {
            let states: Vec<Option<(f64, f64)>> = logical
                .iter()
                .zip(max_seeks.iter())
                .map(|(t, m)| t.zip(*m))
                .collect();
            let (base, span) = build_sync_anchor(&states).expect("anchor");
            logical = apply_sync_anchor(&base, span, pos, &max_seeks);
            let t0 = logical[0].unwrap();
            let t2 = logical[2].unwrap();
            let t3 = logical[3].unwrap();
            assert!(logical[1].is_none());
            assert!(((t2 - t0) - lag_2).abs() < 1e-12);
            assert!(((t3 - t0) - lag_3).abs() < 1e-12);
            assert!((0.0..=10.0).contains(&t0));
            assert!((0.0..=12.0).contains(&t2));
            assert!((0.0..=9.5).contains(&t3));
        }
    }

    #[test]
    fn step_logical_times_clamps_symmetrically_at_both_ends() {
        // Камера 0 на 1.0/10.0, камера 1 на 9.5/10.0 (запас вперёд 0.5, назад 1.0).
        let states = [Some((1.0, 10.0)), Some((9.5, 10.0))];
        let fwd = step_logical_times(&states, 5.0).expect("fwd");
        assert!((fwd[0].unwrap() - 1.5).abs() < 1e-12);
        assert!((fwd[1].unwrap() - 10.0).abs() < 1e-12);

        // Дальше вперёд сдвиг невозможен — лаг не ломается.
        let at_end = [Some((1.5, 10.0)), Some((10.0, 10.0))];
        assert!(step_logical_times(&at_end, 1.0).is_none());

        let back = step_logical_times(&states, -5.0).expect("back");
        assert!((back[0].unwrap() - 0.0).abs() < 1e-12);
        assert!((back[1].unwrap() - 8.5).abs() < 1e-12);
    }

    #[test]
    fn card_step_while_busy_uses_logical_target_not_stale_decoded_pts() {
        // После общего +100 (с 1.0 до 4.333) декодер ещё занят и показывает старый кадр 1.0.
        let slot = LogicalSlot {
            time_sec: 4.333,
            adopt_decoded_on_idle: false,
        };
        assert!((card_step_base_time(slot, 1.0, 20.0, true) - 4.333).abs() < 1e-12);

        // Когда декодер свободен, индивидуальный шаг отталкивается от фактического кадра,
        // как и `VideoPlayer::rewind_forward`.
        assert!((card_step_base_time(slot, 4.300, 20.0, false) - 4.300).abs() < 1e-12);
    }

    #[test]
    fn idle_adoption_reverts_tentative_step_on_error_and_skips_unchanged_error() {
        let mut slot = LogicalSlot {
            time_sec: 9.967,
            adopt_decoded_on_idle: true,
        };
        // Шаг на краю клипа упал с EOF — возвращаем logical к фактическому последнему кадру 9.933.
        let adopted = resolve_idle_adoption(&mut slot, 9.933, 9.967);
        assert_eq!(adopted, Some(9.933));
        assert!(!slot.adopt_decoded_on_idle);
        assert!((slot.time_sec - 9.933).abs() < 1e-12);

        // Если логическое время не изменилось и команда упала — лишнего dirty не создаём.
        let mut same = LogicalSlot {
            time_sec: 5.0,
            adopt_decoded_on_idle: true,
        };
        assert_eq!(resolve_idle_adoption(&mut same, 5.0, 10.0), None);
        assert!(!same.adopt_decoded_on_idle);
    }

    #[test]
    fn initial_logical_time_falls_back_to_decoded_pts_on_seek_error_or_zero() {
        assert!((initial_logical_time(2.5, 2.48, 10.0, true) - 2.5).abs() < 1e-12);
        assert!((initial_logical_time(2.5, 0.0, 10.0, false) - 0.0).abs() < 1e-12);
        assert!((initial_logical_time(0.0, 0.066, 10.0, true) - 0.066).abs() < 1e-12);
    }

    #[test]
    fn non_finite_offsets_from_unchecked_yaml_are_sanitized() {
        let states = [Some((f64::NAN, 10.0)), Some((f64::INFINITY, 10.0))];
        let r = compute_sync_range(&[(f64::NAN, 10.0), (2.0, 10.0)]).expect("range");
        assert_eq!(r.current_sec, 0.0);
        assert!((r.span_sec - 8.0).abs() < 1e-12);

        let (base, span) = build_sync_anchor(&states).expect("anchor");
        assert_eq!(base, vec![Some(0.0), Some(0.0)]);
        assert!((span - 10.0).abs() < 1e-12);
        assert!(step_logical_times(&states, f64::NAN).is_none());
    }
}
