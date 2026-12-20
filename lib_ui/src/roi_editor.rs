//! Интерактивный редактор области интереса (ROI) кистью поверх видео камеры 0
//! с прокруткой по всему эксперименту, накоплением единой маски, упрощением в
//! полигон (Дуглас-Пекер) и визуальной проверкой SIFT-сидов кадра 0.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, Frame, Key, Layout, Margin, Modifiers,
    PointerButton, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Ui, Vec2, pos2, vec2,
};
use lib_cv::calibration::CalibrationBundle;
use lib_cv::roi::{RoiCanvas, RoiRegion};
use lib_pipeline::config::ReconstructionConfig;
use lib_pipeline::runner::{SeedPreview, preview_frame0_seeds};

use crate::icons::{Icon, icon_button};
use crate::theme::{
    Palette, caption, font_mono, full_canvas_placeholder, muted, precision_slider_f64,
    primary_button, secondary_button, toggle_chip,
};
use crate::toast::ToastManager;
use crate::video_async::AsyncVideoPlayer;

const MAX_UNDO_STEPS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushTool {
    Brush,
    Eraser,
}

/// Компактный RLE-снимок бинарной маски для истории Undo/Redo.
#[derive(Clone)]
struct RleMask {
    runs: Vec<(u8, u32)>,
}

impl RleMask {
    fn encode(mask: &[u8]) -> Self {
        let mut runs = Vec::new();
        let mut iter = mask.iter().copied();
        if let Some(mut cur) = iter.next() {
            let mut count = 1u32;
            for v in iter {
                if v == cur && count < u32::MAX {
                    count += 1;
                } else {
                    runs.push((cur, count));
                    cur = v;
                    count = 1;
                }
            }
            runs.push((cur, count));
        }
        Self { runs }
    }

    fn decode(&self, expected_len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(expected_len);
        for &(val, count) in &self.runs {
            out.resize(out.len() + count as usize, val);
        }
        out.resize(expected_len, 0);
        out
    }
}

/// Действия редактора ROI, сообщаемые во вкладку Реконструкции.
#[derive(Debug, Default)]
pub struct RoiEditorActions {
    pub roi_changed: bool,
    pub depth_corridor_applied: bool,
}

pub struct RoiEditor {
    video: Option<AsyncVideoPlayer>,
    video_path: Option<PathBuf>,
    last_start_sec: f64,
    video_error: Option<String>,
    playing: bool,
    last_advance: f64,

    canvas: Option<RoiCanvas>,
    mask_texture: Option<TextureHandle>,
    /// Переиспользуемый буфер пикселей маски (избегает реаллокаций 8 МБ на каждый кадр).
    mask_pixels: Vec<Color32>,
    last_mask_accent: Option<Color32>,
    mask_dirty_tex: bool,
    /// Флаг: мы уже синхронизировали холст с текущим `cfg.roi`.
    synced_region: Option<RoiRegion>,

    undo_stack: Vec<RleMask>,
    redo_stack: Vec<RleMask>,

    pub tool: BrushTool,
    pub brush_radius_px: f32,
    pub show_fill: bool,
    pub show_polygon: bool,
    pub show_seeds: bool,

    /// Зум и сдвиг (в пикселях экрана относительно центра холста).
    zoom: f32,
    pan: Vec2,
    last_paint_img_pos: Option<[f32; 2]>,
    stroke_active: bool,

    // Фоновый предпросмотр сидов кадра 0.
    seed_rx: Option<Receiver<Result<SeedPreview, String>>>,
    pub seed_preview: Option<SeedPreview>,
    pub seed_error: Option<String>,
}

impl Default for RoiEditor {
    fn default() -> Self {
        Self {
            video: None,
            video_path: None,
            last_start_sec: 0.0,
            video_error: None,
            playing: false,
            last_advance: 0.0,
            canvas: None,
            mask_texture: None,
            mask_pixels: Vec::new(),
            last_mask_accent: None,
            mask_dirty_tex: false,
            synced_region: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            tool: BrushTool::Brush,
            brush_radius_px: 32.0,
            show_fill: true,
            show_polygon: true,
            show_seeds: true,
            zoom: 1.0,
            pan: Vec2::ZERO,
            last_paint_img_pos: None,
            stroke_active: false,
            seed_rx: None,
            seed_preview: None,
            seed_error: None,
        }
    }
}

impl RoiEditor {
    pub fn is_previewing_seeds(&self) -> bool {
        self.seed_rx.is_some()
    }

    /// Сбрасывает кэш сидов (например, при смене видео, калибровки или офсетов).
    pub fn invalidate_seeds(&mut self) {
        self.seed_rx = None;
        self.seed_preview = None;
        self.seed_error = None;
    }

    fn sync_video(&mut self, ctx: &egui::Context, cfg: &ReconstructionConfig) {
        let cam0_path = cfg
            .cameras
            .first()
            .map(|c| c.video_path.clone())
            .filter(|p| !p.as_os_str().is_empty());
        let cam0_start = cfg
            .cameras
            .first()
            .map(|c| c.start_time_in_seconds)
            .unwrap_or(0.0);

        if cam0_path != self.video_path {
            self.video = None;
            self.video_error = None;
            self.video_path = cam0_path.clone();
            self.playing = false;
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            self.invalidate_seeds();

            if let Some(path) = cam0_path {
                match AsyncVideoPlayer::open(&path, cam0_start, "roi_cam0_video", ctx) {
                    Ok(v) => {
                        let [w, h] = v.meta.size;
                        self.canvas = Some(RoiCanvas::from_region(w, h, &cfg.roi));
                        self.synced_region = Some(cfg.roi.clone());
                        self.mask_dirty_tex = true;
                        self.undo_stack.clear();
                        self.redo_stack.clear();
                        self.last_start_sec = cam0_start;
                        self.video = Some(v);
                    }
                    Err(e) => {
                        self.video_error = Some(e);
                        self.canvas = None;
                    }
                }
            } else {
                self.canvas = None;
            }
        } else if (cam0_start - self.last_start_sec).abs() > 1e-4 {
            self.last_start_sec = cam0_start;
            if let Some(video) = &mut self.video {
                video.seek_time(cam0_start);
            }
            self.invalidate_seeds();
        }

        // Если `cfg.roi` изменился извне (например, загрузили проект или конфиг YAML),
        // растеризуем его обратно на холст.
        if let Some(video) = &self.video {
            let [w, h] = video.meta.size;
            let need_resync = self
                .canvas
                .as_ref()
                .is_none_or(|c| c.width() != w || c.height() != h)
                || self.synced_region.as_ref() != Some(&cfg.roi);
            if need_resync {
                self.canvas = Some(RoiCanvas::from_region(w, h, &cfg.roi));
                self.synced_region = Some(cfg.roi.clone());
                self.mask_dirty_tex = true;
                self.undo_stack.clear();
                self.redo_stack.clear();
            }
        }
    }

    fn poll_seeds(&mut self, ctx: &egui::Context, toasts: &mut ToastManager) {
        let Some(rx) = &self.seed_rx else { return };
        match rx.try_recv() {
            Ok(Ok(preview)) => {
                self.seed_rx = None;
                self.seed_error = None;
                if let Some(swapped) = preview.swapped_hint {
                    toasts.warn(
                        "Похоже, камеры перепутаны местами",
                        format!("При обратном порядке найдено {swapped} пар на кадре 0"),
                    );
                } else {
                    toasts.success(format!(
                        "Сиды кадра 0: {} в ROI (прошли фильтры: {})",
                        preview.inside_roi, preview.passed_filters
                    ));
                }
                self.seed_preview = Some(preview);
                self.show_seeds = true;
            }
            Ok(Err(e)) => {
                self.seed_rx = None;
                self.seed_error = Some(e.clone());
                toasts.error("Ошибка проверки сидов", e);
            }
            Err(TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
            }
            Err(TryRecvError::Disconnected) => {
                self.seed_rx = None;
                self.seed_error = Some("Поток проверки сидов завершился без результата".to_owned());
            }
        }
    }

    fn start_seed_preview(
        &mut self,
        ctx: &egui::Context,
        cfg: &ReconstructionConfig,
        calib: &Arc<CalibrationBundle>,
    ) {
        if self.seed_rx.is_some() {
            return;
        }
        let cfg_clone = cfg.clone();
        let calib_clone = Arc::clone(calib);
        let (tx, rx) = channel();
        let ctx_bg = ctx.clone();
        self.seed_rx = Some(rx);
        self.seed_error = None;
        std::thread::spawn(move || {
            let res = preview_frame0_seeds(&cfg_clone, &calib_clone);
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
    }

    /// Мгновенно пересчитывает `in_roi` / `passed` для уже найденных сидов
    /// при правке маски, коридора глубин или `min_confidence`.
    pub fn refresh_seed_roi_flags(&mut self, cfg: &ReconstructionConfig) {
        let Some(preview) = &mut self.seed_preview else {
            return;
        };
        let mut inside = 0usize;
        let mut passed = 0usize;
        let mut depths = Vec::new();
        for pt in &mut preview.points {
            pt.in_roi = cfg.roi.allows(pt.cam0_px[0], pt.cam0_px[1]);
            if pt.in_roi {
                inside += 1;
            }
            let geom_ok = match pt.depth_mm {
                Some(z) => {
                    let depth_ok = (cfg.params.depth_min_mm <= 0.0
                        || z >= cfg.params.depth_min_mm)
                        && (cfg.params.depth_max_mm <= 0.0 || z <= cfg.params.depth_max_mm);
                    let conf_ok = pt.confidence >= cfg.params.min_confidence;
                    if pt.in_roi && conf_ok && z.is_finite() && z > 0.0 {
                        depths.push(z);
                    }
                    depth_ok && conf_ok
                }
                None => false,
            };
            pt.passed = pt.in_roi && geom_ok;
            if pt.passed {
                passed += 1;
            }
        }
        preview.inside_roi = inside;
        preview.passed_filters = passed;
        preview.depth_quantiles_mm = lib_pipeline::summary::Quantiles::from_f64(&depths);
    }

    fn push_undo_snapshot(&mut self) {
        if let Some(canvas) = &self.canvas {
            self.undo_stack.push(RleMask::encode(canvas.mask()));
            if self.undo_stack.len() > MAX_UNDO_STEPS {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
        }
    }

    fn undo(&mut self, cfg: &mut ReconstructionConfig) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        let Some(canvas) = &mut self.canvas else {
            return false;
        };
        self.redo_stack.push(RleMask::encode(canvas.mask()));
        let len = canvas.mask().len();
        let restored = prev.decode(len);
        apply_raw_mask(canvas, &restored);
        self.mask_dirty_tex = true;
        self.commit_polygon(cfg);
        true
    }

    fn redo(&mut self, cfg: &mut ReconstructionConfig) -> bool {
        let Some(next_rle) = self.redo_stack.pop() else {
            return false;
        };
        let Some(canvas) = &mut self.canvas else {
            return false;
        };
        self.undo_stack.push(RleMask::encode(canvas.mask()));
        let len = canvas.mask().len();
        let restored = next_rle.decode(len);
        apply_raw_mask(canvas, &restored);
        self.mask_dirty_tex = true;
        self.commit_polygon(cfg);
        true
    }

    fn commit_polygon(&mut self, cfg: &mut ReconstructionConfig) {
        if let Some(canvas) = &self.canvas {
            let eps = cfg.roi.simplify_epsilon_px;
            let region = canvas.to_region(eps);
            cfg.roi = region.clone();
            self.synced_region = Some(region);
            self.refresh_seed_roi_flags(cfg);
        }
    }

    fn upload_mask_texture_if_dirty(&mut self, ctx: &egui::Context, p: &Palette) {
        if self.last_mask_accent != Some(p.accent) {
            self.mask_dirty_tex = true;
        }
        if !self.show_fill || !self.mask_dirty_tex {
            return;
        }
        self.mask_dirty_tex = false;
        self.last_mask_accent = Some(p.accent);
        let Some(canvas) = &self.canvas else {
            self.mask_texture = None;
            return;
        };
        let w = canvas.width() as usize;
        let h = canvas.height() as usize;
        if w == 0 || h == 0 {
            return;
        }
        let accent = p.accent;
        let fill = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 82);
        self.mask_pixels.resize(w * h, Color32::TRANSPARENT);
        for (dst, &m) in self.mask_pixels.iter_mut().zip(canvas.mask().iter()) {
            *dst = if m != 0 { fill } else { Color32::TRANSPARENT };
        }
        let img = ColorImage::new([w, h], self.mask_pixels.clone());
        match &mut self.mask_texture {
            Some(tex) => tex.set(img, TextureOptions::NEAREST),
            None => {
                self.mask_texture = Some(ctx.load_texture("roi_mask_overlay", img, TextureOptions::NEAREST));
            }
        }
    }

    fn advance_playback(&mut self, ui: &Ui, start_sec: f64) {
        let now = ui.input(|i| i.time);
        let Some(video) = &mut self.video else {
            self.playing = false;
            return;
        };
        if !self.playing {
            self.last_advance = now;
            return;
        }
        let step_dt = 1.0 / 12.0; // Плавный предпросмотр 12 Гц для комфортной обводки движения.
        if now - self.last_advance >= step_dt {
            let next_t = video.current_time_sec + 0.25;
            if next_t >= video.meta.max_seek_sec {
                video.seek_time(start_sec);
                self.playing = false;
            } else {
                video.seek_time(next_t);
            }
            self.last_advance = now;
        }
        ui.ctx().request_repaint();
    }

    /// Полноценный интерфейс редактора ROI-кисти + проверки сидов на кадре 0.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        cfg: &mut ReconstructionConfig,
        calib: &Arc<CalibrationBundle>,
        disabled: bool,
        toasts: &mut ToastManager,
    ) -> RoiEditorActions {
        let mut actions = RoiEditorActions::default();
        self.sync_video(ui.ctx(), cfg);
        self.poll_seeds(ui.ctx(), toasts);

        if let Some(video) = &mut self.video {
            video.poll(ui.ctx());
        }

        let start_sec = cfg
            .cameras
            .first()
            .map(|c| c.start_time_in_seconds)
            .unwrap_or(0.0);
        self.advance_playback(ui, start_sec);

        if let Some(err) = &self.video_error {
            let msg = format!("Ошибка открытия видео камеры 0: {err}");
            full_canvas_placeholder(ui, p, 480.0, |ui| {
                ui.colored_label(p.err, msg);
            });
            return actions;
        }

        if self.video.is_none() {
            full_canvas_placeholder(ui, p, 460.0, |ui| {
                ui.add(
                    egui::Label::new(muted(
                        "Сначала выберите видео камеры 0 на шаге «Камеры и синхронизация».",
                        p,
                    ))
                    .wrap(),
                );
            });
            return actions;
        }

        // Горячие клавиши редактора ROI (только когда не вводится текст).
        if !disabled && !ui.ctx().egui_wants_keyboard_input() {
            let (k_b, k_e, k_r, k_undo, k_redo, k_dec, k_inc) = ui.input(|i| {
                (
                    i.key_pressed(Key::B),
                    i.key_pressed(Key::E),
                    i.key_pressed(Key::R),
                    i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::Z),
                    i.modifiers.matches_logically(Modifiers::COMMAND)
                        && (i.key_pressed(Key::Y)
                            || (i.modifiers.shift && i.key_pressed(Key::Z))),
                    i.key_pressed(Key::OpenBracket),
                    i.key_pressed(Key::CloseBracket),
                )
            });
            if k_b {
                self.tool = BrushTool::Brush;
            }
            if k_e {
                self.tool = BrushTool::Eraser;
            }
            if k_r {
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
            }
            if k_redo {
                if self.redo(cfg) {
                    actions.roi_changed = true;
                }
            } else if k_undo && self.undo(cfg) {
                actions.roi_changed = true;
            }
            if k_dec {
                self.brush_radius_px = (self.brush_radius_px - 4.0).clamp(3.0, 200.0);
            }
            if k_inc {
                self.brush_radius_px = (self.brush_radius_px + 4.0).clamp(3.0, 200.0);
            }
        }

        // --- Верхняя панель инструментов кисти и проверки сидов ---
        Frame::new()
            .fill(p.bg_card)
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    ui.add_enabled_ui(!disabled, |ui| {
                        if icon_button(
                            ui,
                            p,
                            Icon::Brush,
                            self.tool == BrushTool::Brush,
                            "Кисть (B) — закрасить объект",
                        )
                        .clicked()
                        {
                            self.tool = BrushTool::Brush;
                        }
                        if icon_button(
                            ui,
                            p,
                            Icon::Eraser,
                            self.tool == BrushTool::Eraser,
                            "Ластик (E или Shift+ЛКМ) — стереть лишнее",
                        )
                        .clicked()
                        {
                            self.tool = BrushTool::Eraser;
                        }

                        ui.label(caption("Радиус", p));
                        ui.add(
                            egui::DragValue::new(&mut self.brush_radius_px)
                                .range(3.0..=200.0)
                                .speed(1.0)
                                .suffix(" px"),
                        );

                        ui.separator();

                        ui.add_enabled_ui(!self.undo_stack.is_empty(), |ui| {
                            if icon_button(ui, p, Icon::Undo, false, "Отменить (Ctrl+Z)").clicked()
                                && self.undo(cfg)
                            {
                                actions.roi_changed = true;
                            }
                        });
                        ui.add_enabled_ui(!self.redo_stack.is_empty(), |ui| {
                            if icon_button(ui, p, Icon::Redo, false, "Повторить (Ctrl+Y)").clicked()
                                && self.redo(cfg)
                            {
                                actions.roi_changed = true;
                            }
                        });
                        if icon_button(ui, p, Icon::Trash, false, "Очистить маску ROI").clicked()
                            && let Some(canvas) = &mut self.canvas
                            && !canvas.is_empty()
                        {
                            self.push_undo_snapshot();
                            if let Some(canvas) = &mut self.canvas {
                                canvas.clear();
                            }
                            self.mask_dirty_tex = true;
                            self.commit_polygon(cfg);
                            actions.roi_changed = true;
                        }

                        ui.separator();
                        ui.label(caption("Упрощение ε", p))
                            .on_hover_text("Допуск Дугласа-Пекера при конвертации маски в полигон");
                        let mut eps = cfg.roi.simplify_epsilon_px;
                        if ui
                            .add(
                                egui::DragValue::new(&mut eps)
                                    .range(0.5..=20.0)
                                    .speed(0.2)
                                    .fixed_decimals(1)
                                    .suffix(" px"),
                            )
                            .changed()
                        {
                            cfg.roi.simplify_epsilon_px = eps;
                            self.commit_polygon(cfg);
                            actions.roi_changed = true;
                        }
                    });

                    ui.separator();
                    toggle_chip(ui, p, &mut self.show_fill, "Маска");
                    toggle_chip(ui, p, &mut self.show_polygon, "Полигон");
                    if self.seed_preview.is_some() {
                        toggle_chip(ui, p, &mut self.show_seeds, "Сиды");
                    }

                    if ((self.zoom - 1.0).abs() > 0.02 || self.pan.length_sq() > 1.0)
                        && ui
                            .small_button(format!("{:.0}% · Сброс", self.zoom * 100.0))
                            .on_hover_text("Сбросить масштаб и сдвиг (R)")
                            .clicked()
                    {
                        self.zoom = 1.0;
                        self.pan = Vec2::ZERO;
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let all_videos_ready = cfg.cameras.len() == calib.export.cameras.len()
                            && cfg
                                .cameras
                                .iter()
                                .all(|c| !c.video_path.as_os_str().is_empty());
                        let busy = self.is_previewing_seeds();
                        let btn_text = if busy {
                            "Поиск сидов…"
                        } else {
                            "Проверить сиды (кадр 0)"
                        };
                        if primary_button(ui, p, btn_text, all_videos_ready && !busy && !disabled)
                            .clicked()
                        {
                            self.start_seed_preview(ui.ctx(), cfg, calib);
                        }
                    });
                });
            });

        // --- Плашка статистики проверки сидов (если запускалась) ---
        let mut apply_depth_range: Option<(f64, f64)> = None;
        if let Some(preview) = self.seed_preview.as_ref() {
            ui.add_space(4.0);
            Frame::new()
                .fill(p.bg_card)
                .stroke(Stroke::new(1.0, p.border_subtle))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let color = if preview.passed_filters > 0 { p.ok } else { p.warn };
                        ui.label(
                            RichText::new(format!(
                                "Сиды кадра 0: матчей {} · в ROI {} · прошли фильтры {}",
                                preview.raw_matches, preview.inside_roi, preview.passed_filters
                            ))
                            .font(font_mono(11.5))
                            .color(color),
                        );
                        if let Some(q) = &preview.depth_quantiles_mm {
                            ui.separator();
                            ui.label(
                                RichText::new(format!(
                                    "Глубина Z (p05–p95): {:.1}–{:.1} мм (med {:.1})",
                                    q.p05, q.p95, q.median
                                ))
                                .font(font_mono(11.5))
                                .color(p.text_secondary),
                            );
                            if !disabled
                                && secondary_button(ui, p, "Заполнить коридор глубин").clicked()
                            {
                                let span = (q.p95 - q.p05).max(20.0);
                                let pad = (span * 0.25).clamp(10.0, 100.0);
                                apply_depth_range =
                                    Some((((q.p05 - pad).max(1.0)).round(), (q.p95 + pad).round()));
                            }
                        }
                        if let Some(swapped) = preview.swapped_hint {
                            ui.colored_label(
                                p.err,
                                format!("Возможно, камеры перепутаны (наоборот: {swapped} пар)!"),
                            );
                        }
                    });
                });
        } else if let Some(err) = &self.seed_error {
            ui.add_space(4.0);
            ui.colored_label(p.err, format!("Проверка сидов: {err}"));
        }
        if let Some((dmin, dmax)) = apply_depth_range {
            cfg.params.depth_min_mm = dmin;
            cfg.params.depth_max_mm = dmax;
            self.refresh_seed_roi_flags(cfg);
            actions.depth_corridor_applied = true;
            toasts.success(format!("Коридор глубин: {dmin:.0}–{dmax:.0} мм"));
        }

        ui.add_space(6.0);

        // Обновляем GPU-текстуру маски только при изменении.
        self.upload_mask_texture_if_dirty(ui.ctx(), p);

        // --- Центральный холст с видео, маской, полигоном и сидами ---
        let timeline_h = 44.0;
        let canvas_h = (ui.available_height() - timeline_h - 8.0).max(220.0);
        let (response, painter) =
            ui.allocate_painter(vec2(ui.available_width(), canvas_h), Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, CornerRadius::ZERO, p.bg_canvas);
        painter.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, p.border_subtle),
            StrokeKind::Inside,
        );
        let clipped = painter.with_clip_rect(rect.shrink(1.0));

        let [img_w, img_h] = self.video.as_ref().expect("проверено").meta.size;
        let fit_scale = (rect.width() / img_w.max(1) as f32)
            .min(rect.height() / img_h.max(1) as f32);
        let scale = fit_scale * self.zoom;
        let img_size_scr = vec2(img_w as f32, img_h as f32) * scale;
        let img_rect = Rect::from_center_size(rect.center() + self.pan, img_size_scr);

        let screen_to_img = |sp: Pos2| -> [f32; 2] {
            [(sp.x - img_rect.min.x) / scale, (sp.y - img_rect.min.y) / scale]
        };
        let img_to_screen = |ip: [f32; 2]| -> Pos2 {
            pos2(img_rect.min.x + ip[0] * scale, img_rect.min.y + ip[1] * scale)
        };

        // Зум колесом мыши (Ctrl+колесо меняет радиус кисти, обычное колесо — масштаб).
        if response.hovered() {
            let (scroll, ctrl) =
                ui.input(|i| (i.smooth_scroll_delta.y, i.modifiers.ctrl || i.modifiers.command));
            if scroll.abs() > 0.01 {
                if ctrl && !disabled {
                    self.brush_radius_px = (self.brush_radius_px + scroll * 0.08).clamp(3.0, 200.0);
                } else {
                    let old_zoom = self.zoom;
                    let new_zoom = (old_zoom * (scroll * 0.0025).exp()).clamp(0.8, 12.0);
                    if let Some(hp) = response.hover_pos() {
                        // Зумируем к позиции курсора.
                        let ratio = new_zoom / old_zoom;
                        let rel = hp - (rect.center() + self.pan);
                        self.pan -= rel * (ratio - 1.0);
                    }
                    self.zoom = new_zoom;
                }
            }
        }

        // Панорамирование ПКМ / СКМ.
        if response.dragged_by(PointerButton::Secondary) || response.dragged_by(PointerButton::Middle)
        {
            self.pan += response.drag_delta();
        }

        // Рисование кистью / ластиком ЛКМ.
        let shift_held = ui.input(|i| i.modifiers.shift);
        let effective_add = match self.tool {
            BrushTool::Brush => !shift_held,
            BrushTool::Eraser => false,
        };
        if !disabled {
            let ptr_pos = response.interact_pointer_pos();
            if (response.drag_started_by(PointerButton::Primary)
                || (response.clicked_by(PointerButton::Primary) && !self.stroke_active))
                && let Some(sp) = ptr_pos
                && img_rect.contains(sp)
            {
                self.push_undo_snapshot();
                let ip = screen_to_img(sp);
                if let Some(canvas) = &mut self.canvas {
                    canvas.paint_circle(ip[0], ip[1], self.brush_radius_px, effective_add);
                }
                self.mask_dirty_tex = true;
                self.last_paint_img_pos = Some(ip);
                self.stroke_active = true;
            }
            if response.dragged_by(PointerButton::Primary)
                && self.stroke_active
                && let Some(sp) = ptr_pos
                && rect.contains(sp)
            {
                let ip = screen_to_img(sp);
                let prev = self.last_paint_img_pos.unwrap_or(ip);
                if let Some(canvas) = &mut self.canvas {
                    canvas.paint_stroke(
                        prev[0],
                        prev[1],
                        ip[0],
                        ip[1],
                        self.brush_radius_px,
                        effective_add,
                    );
                }
                self.mask_dirty_tex = true;
                self.last_paint_img_pos = Some(ip);
            }
            if self.stroke_active
                && (response.drag_stopped_by(PointerButton::Primary)
                    || !ui.input(|i| i.pointer.primary_down()))
            {
                self.stroke_active = false;
                self.last_paint_img_pos = None;
                self.commit_polygon(cfg);
                actions.roi_changed = true;
            }
        }

        // 1. Кадр видео камеры 0.
        if let Some(video) = &self.video
            && let Some(tex) = &video.texture
        {
            clipped.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // 2. Полупрозрачная заливка растровой маски.
        if self.show_fill
            && let Some(tex) = &self.mask_texture
        {
            clipped.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // 3. Контуры упрощённого полигона (outer + holes).
        if self.show_polygon && !cfg.roi.is_empty() {
            let outer_stroke = Stroke::new(1.8, p.accent);
            let hole_stroke = Stroke::new(1.5, p.warn);
            for poly in &cfg.roi.polygons {
                draw_ring_screen(&clipped, &poly.outer, &img_to_screen, outer_stroke, true, p.accent);
                for hole in &poly.holes {
                    draw_ring_screen(&clipped, hole, &img_to_screen, hole_stroke, false, p.warn);
                }
            }
        }

        // 4. Предпросмотр сидов кадра 0 (если посчитан).
        if self.show_seeds
            && let Some(preview) = &self.seed_preview
        {
            for pt in &preview.points {
                let sp = img_to_screen(pt.cam0_px);
                if !rect.contains(sp) {
                    continue;
                }
                if pt.passed {
                    clipped.circle_filled(sp, 2.7, p.ok);
                } else if pt.in_roi {
                    clipped.circle_filled(sp, 2.3, p.warn);
                } else {
                    let c = p.text_muted.gamma_multiply(0.55);
                    clipped.line_segment([sp + vec2(-2.0, -2.0), sp + vec2(2.0, 2.0)], Stroke::new(1.0, c));
                    clipped.line_segment([sp + vec2(2.0, -2.0), sp + vec2(-2.0, 2.0)], Stroke::new(1.0, c));
                }
            }
        }

        // 5. Круглый курсор кисти реального радиуса.
        if !disabled
            && response.hovered()
            && let Some(hp) = response.hover_pos()
            && rect.contains(hp)
        {
            let r_scr = (self.brush_radius_px * scale).max(2.0);
            let cur_color = if effective_add { p.accent } else { p.err };
            clipped.circle_stroke(hp, r_scr, Stroke::new(1.5, cur_color));
            clipped.circle_stroke(hp, 1.5, Stroke::new(1.0, Color32::WHITE));
        }

        // 6. Компактный HUD статуса маски в углу холста.
        let hud_text = if cfg.roi.is_empty() {
            "ROI не задан (рисуйте ЛКМ по объекту, проматывайте видео и дорисовывайте)".to_owned()
        } else {
            format!(
                "ROI: {} полиг. · {} вершин · ε={:.1} px",
                cfg.roi.polygons.len(),
                cfg.roi.total_vertices(),
                cfg.roi.simplify_epsilon_px
            )
        };
        let galley = clipped.layout_no_wrap(hud_text, font_mono(11.0), p.text_primary);
        let hud_bg = Rect::from_min_size(
            rect.left_top() + vec2(8.0, 8.0),
            galley.size() + vec2(12.0, 6.0),
        );
        clipped.rect_filled(hud_bg, CornerRadius::ZERO, p.bg_panel.gamma_multiply(0.9));
        clipped.galley(hud_bg.min + vec2(6.0, 3.0), galley, p.text_primary);

        ui.add_space(6.0);

        // --- Нижний таймлайн прокрутки видео камеры 0 (для обводки по всему движению) ---
        if let Some(video) = &mut self.video {
            Frame::new()
                .fill(p.bg_card)
                .stroke(Stroke::new(1.0, p.border_subtle))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if icon_button(ui, p, Icon::FastBack, false, "-30 кадров").clicked() {
                            self.playing = false;
                            video.step_frames(-30);
                        }
                        if icon_button(ui, p, Icon::StepBack, false, "-1 кадр").clicked() {
                            self.playing = false;
                            video.step_frames(-1);
                        }
                        let play_icon = if self.playing { Icon::Pause } else { Icon::Play };
                        if icon_button(ui, p, play_icon, self.playing, "Просмотр движения").clicked()
                        {
                            self.playing = !self.playing;
                        }
                        if icon_button(ui, p, Icon::StepForward, false, "+1 кадр").clicked() {
                            self.playing = false;
                            video.step_frames(1);
                        }
                        if icon_button(ui, p, Icon::FastForward, false, "+30 кадров").clicked() {
                            self.playing = false;
                            video.step_frames(30);
                        }

                        ui.separator();
                        let max_t = video.meta.max_seek_sec.max(start_sec + 0.001);
                        let span = (max_t - start_sec).max(0.001);
                        for (lbl, frac) in [
                            ("t₀", 0.0f64),
                            ("25%", 0.25),
                            ("50%", 0.50),
                            ("75%", 0.75),
                            ("Конец", 1.0),
                        ] {
                            if ui
                                .small_button(lbl)
                                .on_hover_text("Перейти к этому моменту записи и дорисовать ROI")
                                .clicked()
                            {
                                self.playing = false;
                                video.seek_time(start_sec + span * frac);
                            }
                        }

                        let draft_id = egui::Id::unique("roi_video_slider_draft");
                        let draft = ui
                            .ctx()
                            .data_mut(|d| *d.get_temp_mut_or_default::<Option<f64>>(draft_id));
                        let mut req = draft.unwrap_or(video.current_time_sec).clamp(start_sec, max_t);

                        let slider_w = (ui.available_width() - 120.0).max(80.0);
                        let resp = precision_slider_f64(ui, p, &mut req, start_sec..=max_t, slider_w);
                        let released =
                            resp.drag_stopped() || (resp.changed() && !resp.dragged());
                        if resp.dragged() {
                            self.playing = false;
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, Some(req)));
                        } else if released {
                            self.playing = false;
                            video.seek_time(req);
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                        } else if draft.is_some() {
                            ui.ctx().data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{:.2} с · #{}",
                                    video.current_time_sec, video.current_frame
                                ))
                                .font(font_mono(11.0))
                                .color(p.text_secondary),
                            );
                        });
                    });
                });
        }

        actions
    }
}

fn draw_ring_screen(
    painter: &egui::Painter,
    ring: &[[f32; 2]],
    to_screen: &impl Fn([f32; 2]) -> Pos2,
    stroke: Stroke,
    draw_vertices: bool,
    vertex_color: Color32,
) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    let pts: Vec<Pos2> = ring.iter().map(|&p| to_screen(p)).collect();
    for i in 0..n {
        painter.line_segment([pts[i], pts[(i + 1) % n]], stroke);
    }
    if draw_vertices && n <= 200 {
        for &sp in &pts {
            painter.circle_filled(sp, 2.5, vertex_color);
        }
    }
}

/// Прямое восстановление бинарной маски на существующем `RoiCanvas` из байтов.
fn apply_raw_mask(canvas: &mut RoiCanvas, raw: &[u8]) {
    let w = canvas.width();
    let h = canvas.height();
    *canvas = RoiCanvas::from_mask_bytes(w, h, raw);
}
