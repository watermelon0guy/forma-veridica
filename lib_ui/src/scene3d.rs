//! Общий 3D-движок на `egui::Painter`: орбитальная камера, координатная сетка,
//! триада ориентации и интерактивная 3D-сцена калибровки камер и поз мишени.
//!
//! Система координат совпадает с камерой 0 пайплайна: `+X` вправо, `+Y` вниз,
//! `+Z` вперёд; «вверх» на экране — `-Y`.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, Frame, Margin, PointerButton, Pos2, Rect, Response,
    Sense, Shape, Stroke, Ui, pos2, vec2,
};
use lib_cv::calibration::{CalibrationBundle, compute_rig_pair_geometries};
use nalgebra::{Isometry3, Point3, Vector3};
use vision_calibration::core::Iso3;

use crate::theme::{
    Palette, draw_corner_ticks, font_mono, font_semibold, segment_button, segmented_track,
    toggle_chip,
};

const UP: Vector3<f32> = Vector3::new(0.0, -1.0, 0.0);
const MAX_PITCH: f32 = 1.55;

/// Контрастные цвета осей X/Y/Z с учётом темы (Dark / Light).
fn axis_colors(p: &Palette) -> [Color32; 3] {
    match p.mode {
        crate::theme::ThemeMode::Dark => [
            Color32::from_rgb(207, 98, 85),
            Color32::from_rgb(108, 163, 104),
            Color32::from_rgb(107, 153, 184),
        ],
        crate::theme::ThemeMode::Light => [
            Color32::from_rgb(179, 64, 52),
            Color32::from_rgb(47, 118, 68),
            Color32::from_rgb(46, 103, 133),
        ],
    }
}
/// Быстрые ракурсы орбитальной камеры.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewPreset {
    Iso,
    Top,
    Front,
    Side,
    Cam0,
}

/// Орбитальная камера в системе координат камеры 0 (`+X` вправо, `+Y` вниз, `+Z` вперёд).
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub target: Point3<f32>,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_deg: f32,
}

impl OrbitCamera {
    /// Камера в точке `eye`, смотрящая на `target`.
    pub fn looking_from(eye: Point3<f32>, target: Point3<f32>, fov_deg: f32) -> Self {
        let offset = eye - target;
        let distance = offset.norm().max(1e-3);
        let dir = offset / distance;
        Self {
            target,
            distance,
            yaw: dir.x.atan2(-dir.z),
            pitch: (-dir.y).clamp(-1.0, 1.0).asin().clamp(-MAX_PITCH, MAX_PITCH),
            fov_deg,
        }
    }

    /// Подобрать удобный ракурс на сцену с центром `center` и характерным радиусом `radius`.
    pub fn preset(preset: ViewPreset, center: Point3<f32>, radius: f32, fov_deg: f32) -> Self {
        let dist = (radius * 2.6).max(30.0);
        match preset {
            ViewPreset::Iso => {
                let eye = center + Vector3::new(dist * 0.58, -dist * 0.42, -dist * 0.70);
                Self::looking_from(eye, center, fov_deg)
            }
            ViewPreset::Top => {
                let eye = center + Vector3::new(0.0, -dist, -dist * 0.02);
                Self::looking_from(eye, center, fov_deg)
            }
            ViewPreset::Front => {
                let eye = center + Vector3::new(0.0, 0.0, -dist);
                Self::looking_from(eye, center, fov_deg)
            }
            ViewPreset::Side => {
                let eye = center + Vector3::new(dist, 0.0, 0.0);
                Self::looking_from(eye, center, fov_deg)
            }
            ViewPreset::Cam0 => {
                // Если центр сцены совпал с началом координат — смотрим вперёд по +Z камеры 0.
                let target = if center.coords.norm() < 1e-2 {
                    Point3::new(0.0, 0.0, dist)
                } else {
                    center
                };
                Self::looking_from(Point3::origin(), target, fov_deg)
            }
        }
    }

    pub fn eye(&self) -> Point3<f32> {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + self.distance * Vector3::new(cp * sy, -sp, -cp * cy)
    }

    /// Мир → камера (камера смотрит вдоль `-Z`, `+Y` камеры — экранный «вверх»).
    pub fn view(&self) -> Isometry3<f32> {
        Isometry3::look_at_rh(&self.eye(), &self.target, &UP)
    }

    /// Пиксели на единицу расстояния при глубине 1 для окна высотой `height` px.
    fn focal_px(&self, height: f32) -> f32 {
        0.5 * height / (0.5 * self.fov_deg.to_radians()).tan()
    }

    /// Экранная позиция и глубина точки; `None` — за камерой.
    pub fn project(
        &self,
        view: &Isometry3<f32>,
        p: &Point3<f32>,
        center: Pos2,
        height: f32,
    ) -> Option<(Pos2, f32)> {
        let c = view * p;
        let depth = -c.z;
        if depth <= 1e-3 * self.distance {
            return None;
        }
        let f = self.focal_px(height) / depth;
        Some((pos2(center.x + c.x * f, center.y - c.y * f), depth))
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * 0.0055;
        self.pitch = (self.pitch + dy * 0.0055).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Сдвиг цели так, чтобы сцена следовала за курсором.
    pub fn pan(&mut self, dx: f32, dy: f32, height: f32) {
        let rot = self.view().rotation.inverse();
        let right = rot * Vector3::x();
        let up = rot * Vector3::y();
        let scale = self.distance / self.focal_px(height).max(1.0);
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).max(1e-3);
    }
}

/// Обрабатывает стандартные жесты мыши на 3D-сцене (ЛКМ вращение, ПКМ/СКМ пан, колесо зум).
pub fn handle_orbit_input(cam: &mut OrbitCamera, ui: &Ui, response: &Response, rect: Rect) {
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
            cam.zoom((-scroll * 0.0022).exp());
        }
    }
}

/// Проецирует и рисует 3D-отрезок с аккуратным клиппингом по ближней плоскости камеры.
#[allow(clippy::too_many_arguments)]
pub fn draw_segment_3d(
    painter: &egui::Painter,
    cam: &OrbitCamera,
    view: &Isometry3<f32>,
    a: Point3<f32>,
    b: Point3<f32>,
    center: Pos2,
    height: f32,
    stroke: Stroke,
) {
    let ca = view * a;
    let cb = view * b;
    let near = (1e-3 * cam.distance).max(0.05);
    let da = -ca.z;
    let db = -cb.z;
    if da <= near && db <= near {
        return;
    }
    let (pa, pb) = if da <= near {
        let t = (near - da) / (db - da);
        (ca + (cb - ca) * t, cb)
    } else if db <= near {
        let t = (near - db) / (da - db);
        (ca, cb + (ca - cb) * t)
    } else {
        (ca, cb)
    };

    let f = cam.focal_px(height);
    let sa = pos2(center.x + pa.x * f / (-pa.z), center.y - pa.y * f / (-pa.z));
    let sb = pos2(center.x + pb.x * f / (-pb.z), center.y - pb.y * f / (-pb.z));
    painter.line_segment([sa, sb], stroke);
}

/// Подбирает «круглый» шаг координатной сетки в мм под масштаб сцены.
pub fn nice_grid_step_mm(scene_extent_mm: f32) -> f32 {
    let raw = (scene_extent_mm / 8.0).max(1.0);
    let exp = 10.0f32.powf(raw.log10().floor());
    let norm = raw / exp;
    let mult = if norm <= 1.5 {
        1.0
    } else if norm <= 3.5 {
        2.5
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    mult * exp
}

/// Рисует горизонтальную сетку в плоскости `XZ` (на уровне `y = floor_y`).
#[allow(clippy::too_many_arguments)]
pub fn draw_xz_grid(
    painter: &egui::Painter,
    cam: &OrbitCamera,
    view: &Isometry3<f32>,
    rect: Rect,
    p: &Palette,
    origin_x: f32,
    origin_z: f32,
    floor_y: f32,
    half_extent: f32,
    step: f32,
) {
    let center = rect.center();
    let h = rect.height();
    let count = (half_extent / step).ceil().clamp(2.0, 20.0) as i32;
    let base_x = (origin_x / step).round() * step;
    let base_z = (origin_z / step).round() * step;
    let span = count as f32 * step;

    for i in -count..=count {
        let major = i == 0 || i % 4 == 0;
        let stroke = Stroke::new(
            if major { 1.0 } else { 0.6 },
            if major { p.grid_major } else { p.grid_minor },
        );
        let x = base_x + i as f32 * step;
        draw_segment_3d(
            painter,
            cam,
            view,
            Point3::new(x, floor_y, base_z - span),
            Point3::new(x, floor_y, base_z + span),
            center,
            h,
            stroke,
        );
        let z = base_z + i as f32 * step;
        draw_segment_3d(
            painter,
            cam,
            view,
            Point3::new(base_x - span, floor_y, z),
            Point3::new(base_x + span, floor_y, z),
            center,
            h,
            stroke,
        );
    }
}

/// Рисует мировые оси `X/Y/Z` длиной `len` в начале координат (СК камеры 0).
pub fn draw_world_axes(
    painter: &egui::Painter,
    cam: &OrbitCamera,
    view: &Isometry3<f32>,
    rect: Rect,
    p: &Palette,
    origin: Point3<f32>,
    len: f32,
) {
    let center = rect.center();
    let h = rect.height();
    let [cx, cy, cz] = axis_colors(p);
    let axes = [
        (Vector3::x(), cx, "X"),
        (Vector3::y(), cy, "Y"),
        (Vector3::z(), cz, "Z"),
    ];
    for (dir, color, label) in axes {
        let tip = origin + dir * len;
        draw_segment_3d(painter, cam, view, origin, tip, center, h, Stroke::new(1.8, color));
        if let Some((pos, _)) = cam.project(view, &tip, center, h)
            && rect.contains(pos)
        {
            painter.text(
                pos + vec2(4.0, -4.0),
                Align2::LEFT_BOTTOM,
                label,
                font_mono(10.5),
                color,
            );
        }
    }
}

/// Мини-триада ориентации осей в правом нижнем углу 3D-холста.
pub fn draw_orientation_gizmo(
    painter: &egui::Painter,
    cam: &OrbitCamera,
    rect: Rect,
    p: &Palette,
) {
    let gizmo_center = rect.right_bottom() + vec2(-38.0, -38.0);
    let radius = 24.0;
    painter.circle_filled(gizmo_center, radius + 5.0, p.bg_panel.gamma_multiply(0.85));
    painter.circle_stroke(gizmo_center, radius + 5.0, Stroke::new(1.0, p.border_subtle));

    let rot = cam.view().rotation;
    let [cx, cy, cz] = axis_colors(p);
    let mut axes = [
        (rot * Vector3::x(), cx, "X"),
        (rot * Vector3::y(), cy, "Y"),
        (rot * Vector3::z(), cz, "Z"),
    ];
    // Рисуем дальние оси первыми (меньший z в СК камеры).
    axes.sort_by(|a, b| a.0.z.total_cmp(&b.0.z));
    for (v, color, label) in axes {
        let tip = pos2(gizmo_center.x + v.x * radius, gizmo_center.y - v.y * radius);
        painter.line_segment([gizmo_center, tip], Stroke::new(1.6, color));
        painter.circle_filled(tip, 2.2, color);
        let lbl = pos2(
            gizmo_center.x + v.x * (radius + 9.0),
            gizmo_center.y - v.y * (radius + 9.0),
        );
        painter.text(lbl, Align2::CENTER_CENTER, label, font_mono(9.5), color);
    }
}

// ============================================================================
// 3D-сцена калибровочного стенда (диспозиция камер + позы доски)
// ============================================================================

/// Состояние интерактивного 3D-просмотрщика калибровки.
pub struct CalibrationSceneState {
    pub camera: Option<OrbitCamera>,
    pub show_boards: bool,
    pub show_rays: bool,
    pub show_baselines: bool,
    pub show_grid: bool,
    /// Опционально выделенный индекс вида доски (`0..rig_se3_target.len()`).
    pub selected_board: Option<usize>,
    /// Хэш/идентификатор текущей калибровки для автосброса камеры при загрузке новой.
    last_signature: u64,
}

impl Default for CalibrationSceneState {
    fn default() -> Self {
        Self {
            camera: None,
            show_boards: true,
            show_rays: true,
            show_baselines: true,
            show_grid: true,
            selected_board: None,
            last_signature: 0,
        }
    }
}

impl CalibrationSceneState {
    fn board_origin_shift(bundle: &CalibrationBundle) -> f64 {
        // Для шахматной доски начало СК мишени — первый внутренний угол,
        // поэтому физическая рамка смещена на `-square_size_mm` по X и Y.
        bundle
            .metadata
            .as_ref()
            .filter(|m| m.target_summary.starts_with("Chessboard"))
            .map(|m| -m.square_size_mm)
            .unwrap_or(0.0)
    }

    fn compute_scene_bounds(bundle: &CalibrationBundle) -> (Point3<f32>, f32, f32, [f32; 2]) {
        let export = &bundle.export;
        let mut pts: Vec<Point3<f32>> = Vec::new();
        for iso in &export.cam_se3_rig {
            let p = iso.inverse().translation.vector;
            pts.push(Point3::new(p.x as f32, p.y as f32, p.z as f32));
        }

        // Определяем физический размер доски (мм) для отрисовки.
        let board_size = bundle
            .metadata
            .as_ref()
            .and_then(|m| m.board_size_mm)
            .map(|[w, h]| [w as f32, h as f32])
            .unwrap_or_else(|| {
                let s = bundle
                    .metadata
                    .as_ref()
                    .map(|m| m.square_size_mm as f32 * 8.0)
                    .filter(|&v| v > 1.0)
                    .unwrap_or(120.0);
                [s, s * 0.75]
            });

        let origin_shift = Self::board_origin_shift(bundle);
        let mut z_sum = 0.0f32;
        let mut z_cnt = 0usize;
        for pose in &export.rig_se3_target {
            let c = pose
                * Point3::new(
                    origin_shift + board_size[0] as f64 * 0.5,
                    origin_shift + board_size[1] as f64 * 0.5,
                    0.0,
                );
            let p = Point3::new(c.x as f32, c.y as f32, c.z as f32);
            if p.z.is_finite() {
                z_sum += p.z;
                z_cnt += 1;
            }
            pts.push(p);
        }

        let mean_z = if z_cnt > 0 {
            (z_sum / z_cnt as f32).max(20.0)
        } else {
            250.0
        };

        if pts.is_empty() {
            return (Point3::new(0.0, 0.0, 150.0), 150.0, 250.0, board_size);
        }

        let mut min_p = pts[0];
        let mut max_p = pts[0];
        for p in &pts {
            min_p.x = min_p.x.min(p.x);
            min_p.y = min_p.y.min(p.y);
            min_p.z = min_p.z.min(p.z);
            max_p.x = max_p.x.max(p.x);
            max_p.y = max_p.y.max(p.y);
            max_p.z = max_p.z.max(p.z);
        }
        let center = Point3::from((min_p.coords + max_p.coords) * 0.5);
        let radius = ((max_p - min_p).norm() * 0.55).max(mean_z * 0.45).max(40.0);
        (center, radius, mean_z, board_size)
    }

    fn bundle_signature(bundle: &CalibrationBundle) -> u64 {
        let mut h = bundle.export.cameras.len() as u64 * 1_000_003
            + bundle.export.rig_se3_target.len() as u64 * 97;
        for iso in &bundle.export.cam_se3_rig {
            let t = iso.translation.vector;
            h = h.wrapping_mul(31).wrapping_add(t.x.to_bits());
            h = h.wrapping_mul(31).wrapping_add(t.y.to_bits());
            h = h.wrapping_mul(31).wrapping_add(t.z.to_bits());
            let q = iso.rotation.coords;
            h = h.wrapping_mul(31).wrapping_add(q.x.to_bits());
            h = h.wrapping_mul(31).wrapping_add(q.y.to_bits());
            h = h.wrapping_mul(31).wrapping_add(q.z.to_bits());
            h = h.wrapping_mul(31).wrapping_add(q.w.to_bits());
        }
        for cam in &bundle.export.cameras {
            h = h.wrapping_mul(31).wrapping_add(cam.intrinsics.fx.to_bits());
            h = h.wrapping_mul(31).wrapping_add(cam.intrinsics.cy.to_bits());
        }
        if let Some(first) = bundle.export.rig_se3_target.first() {
            h = h
                .wrapping_mul(31)
                .wrapping_add(first.translation.vector.z.to_bits());
        }
        h
    }

    /// Отображает интерактивную 3D-сцену диспозиции камер и поз калибровочной доски.
    pub fn show(&mut self, ui: &mut Ui, p: &Palette, bundle: &CalibrationBundle) {
        let sig = Self::bundle_signature(bundle);
        let (scene_center, scene_radius, mean_board_z, board_size) =
            Self::compute_scene_bounds(bundle);

        if self.camera.is_none() || self.last_signature != sig {
            self.camera = Some(OrbitCamera::preset(
                ViewPreset::Iso,
                scene_center,
                scene_radius,
                40.0,
            ));
            self.last_signature = sig;
            self.selected_board = None;
        }

        // Верхняя полоса управления 3D-сценой.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            segmented_track(ui, p, |ui| {
                for (label, preset) in [
                    ("Изометрия", ViewPreset::Iso),
                    ("Сверху", ViewPreset::Top),
                    ("Спереди", ViewPreset::Front),
                    ("Сбоку", ViewPreset::Side),
                    ("Из камеры 0", ViewPreset::Cam0),
                ] {
                    if segment_button(ui, p, false, label).clicked() {
                        let fov = self.camera.map_or(40.0, |c| c.fov_deg);
                        self.camera =
                            Some(OrbitCamera::preset(preset, scene_center, scene_radius, fov));
                    }
                }
            });

            ui.separator();
            let boards_lbl = format!("Доски ({})", bundle.export.rig_se3_target.len());
            toggle_chip(ui, p, &mut self.show_boards, &boards_lbl);
            toggle_chip(ui, p, &mut self.show_rays, "Опт. оси");
            toggle_chip(ui, p, &mut self.show_baselines, "Базы");
            toggle_chip(ui, p, &mut self.show_grid, "Сетка");

            let n_boards = bundle.export.rig_se3_target.len();
            if self.show_boards && n_boards > 0 {
                ui.separator();
                let mut active = self.selected_board.is_some();
                if ui.checkbox(&mut active, "Вид").changed() {
                    self.selected_board = active.then_some(0);
                }
                if let Some(sel) = &mut self.selected_board {
                    let mut idx = (*sel).min(n_boards - 1);
                    ui.add(
                        egui::DragValue::new(&mut idx)
                            .range(0..=n_boards - 1)
                            .prefix("#"),
                    );
                    *sel = idx;
                }
            }
        });

        ui.add_space(4.0);

        let avail = ui.available_size();
        let canvas_size = vec2(avail.x.max(240.0), avail.y.max(240.0));
        let (response, painter) = ui.allocate_painter(canvas_size, Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, CornerRadius::ZERO, p.bg_canvas);
        painter.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, p.border_subtle),
            egui::StrokeKind::Inside,
        );
        draw_corner_ticks(&painter, rect.shrink(6.0), 8.0, p.border_strong);

        let cam_mut = self.camera.as_mut().expect("камера инициализирована");
        handle_orbit_input(cam_mut, ui, &response, rect);
        let cam = *cam_mut;
        let view = cam.view();
        let center = rect.center();
        let h = rect.height();
        let clipped = painter.with_clip_rect(rect.shrink(1.0));

        // 1. Сетка на уровне самого нижнего объекта (максимальный Y, т.к. Y вниз).
        let grid_step = nice_grid_step_mm(scene_radius * 2.0);
        if self.show_grid {
            let floor_y = scene_center.y + scene_radius * 0.65;
            draw_xz_grid(
                &clipped,
                &cam,
                &view,
                rect,
                p,
                scene_center.x,
                scene_center.z,
                floor_y,
                scene_radius * 1.4,
                grid_step,
            );
        }

        // 2. Мировые оси в начале координат (СК камеры 0).
        let axis_len = (scene_radius * 0.22).clamp(15.0, 120.0);
        draw_world_axes(&clipped, &cam, &view, rect, p, Point3::origin(), axis_len);

        // 3. Позы калибровочной доски.
        let export = &bundle.export;
        let mut behind_camera_count = 0usize;
        if self.show_boards {
            let [bw, bh] = board_size;
            let origin_shift = Self::board_origin_shift(bundle);
            let corners_local = [
                Point3::new(origin_shift, origin_shift, 0.0),
                Point3::new(origin_shift + bw as f64, origin_shift, 0.0),
                Point3::new(origin_shift + bw as f64, origin_shift + bh as f64, 0.0),
                Point3::new(origin_shift, origin_shift + bh as f64, 0.0),
            ];

            for (idx, pose) in export.rig_se3_target.iter().enumerate() {
                let is_selected = self.selected_board == Some(idx);
                let center_world = *pose
                    * Point3::new(
                        origin_shift + bw as f64 * 0.5,
                        origin_shift + bh as f64 * 0.5,
                        0.0,
                    );
                // Проверяем, что центр доски впереди всех камер (Z_cam > 0).
                let behind_any = export
                    .cam_se3_rig
                    .iter()
                    .any(|cam_se3_rig| (*cam_se3_rig * center_world).z <= 0.0);
                if behind_any {
                    behind_camera_count += 1;
                }

                let corners_world: [Point3<f32>; 4] = corners_local.map(|pt| {
                    let w = *pose * pt;
                    Point3::new(w.x as f32, w.y as f32, w.z as f32)
                });

                let (stroke, fill_alpha) = if behind_any {
                    (Stroke::new(1.5, p.err), 28u8)
                } else if is_selected {
                    (Stroke::new(2.0, p.accent), 44u8)
                } else if self.selected_board.is_some() {
                    (Stroke::new(0.7, p.text_muted.gamma_multiply(0.35)), 0u8)
                } else {
                    (Stroke::new(0.9, p.text_secondary.gamma_multiply(0.42)), 10u8)
                };

                if fill_alpha > 0 {
                    let projected: Option<Vec<Pos2>> = corners_world
                        .iter()
                        .map(|pt| cam.project(&view, pt, center, h).map(|(pos, _)| pos))
                        .collect();
                    if let Some(poly) = projected {
                        let base = if behind_any {
                            p.err
                        } else if is_selected {
                            p.accent
                        } else {
                            p.text_secondary
                        };
                        let fill = Color32::from_rgba_unmultiplied(
                            base.r(),
                            base.g(),
                            base.b(),
                            fill_alpha,
                        );
                        clipped.add(Shape::convex_polygon(poly, fill, Stroke::NONE));
                    }
                }

                for e in 0..4 {
                    draw_segment_3d(
                        &clipped,
                        &cam,
                        &view,
                        corners_world[e],
                        corners_world[(e + 1) % 4],
                        center,
                        h,
                        stroke,
                    );
                }

                if is_selected {
                    // Локальные оси и нормаль выделенной доски.
                    let norm_len = (bw.max(bh) * 0.35).max(8.0) as f64;
                    let o = *pose * Point3::origin();
                    let ox = *pose * Point3::new(norm_len, 0.0, 0.0);
                    let oy = *pose * Point3::new(0.0, norm_len, 0.0);
                    let oz = *pose * Point3::new(0.0, 0.0, norm_len);
                    let to_f32 = |pt: Point3<f64>| Point3::new(pt.x as f32, pt.y as f32, pt.z as f32);
                    let [cx, cy, cz] = axis_colors(p);
                    draw_segment_3d(&clipped, &cam, &view, to_f32(o), to_f32(ox), center, h, Stroke::new(2.0, cx));
                    draw_segment_3d(&clipped, &cam, &view, to_f32(o), to_f32(oy), center, h, Stroke::new(2.0, cy));
                    draw_segment_3d(&clipped, &cam, &view, to_f32(o), to_f32(oz), center, h, Stroke::new(2.0, cz));
                }
            }
        }

        // 4. Пирамиды камер и оптические оси.
        let pairs = compute_rig_pair_geometries(export);
        let base_scale = pairs
            .first()
            .map(|g| g.baseline_mm as f32)
            .filter(|&b| b > 1.0)
            .unwrap_or(scene_radius * 0.5);
        let frustum_depth = (base_scale * 0.28).clamp(scene_radius * 0.08, scene_radius * 0.35);

        let mut cam_centers: Vec<Point3<f32>> = Vec::with_capacity(export.cam_se3_rig.len());

        for (i, cam_se3_rig) in export.cam_se3_rig.iter().enumerate() {
            let rig_se3_cam: Iso3 = cam_se3_rig.inverse();
            let c_world = rig_se3_cam * Point3::origin();
            let c32 = Point3::new(c_world.x as f32, c_world.y as f32, c_world.z as f32);
            cam_centers.push(c32);
            let color = p.camera_color(i);

            let (w_px, h_px, fx, fy, cx, cy) = camera_frustum_params(bundle, i);
            let d = frustum_depth as f64;
            let img_corners_cam = [
                Point3::new((0.0 - cx) / fx * d, (0.0 - cy) / fy * d, d),
                Point3::new((w_px - cx) / fx * d, (0.0 - cy) / fy * d, d),
                Point3::new((w_px - cx) / fx * d, (h_px - cy) / fy * d, d),
                Point3::new((0.0 - cx) / fx * d, (h_px - cy) / fy * d, d),
            ];
            let corners_w: [Point3<f32>; 4] = img_corners_cam.map(|pt| {
                let w = rig_se3_cam * pt;
                Point3::new(w.x as f32, w.y as f32, w.z as f32)
            });

            // Лёгкая полупрозрачная заливка передней грани пирамиды.
            let proj_face: Option<Vec<Pos2>> = corners_w
                .iter()
                .map(|pt| cam.project(&view, pt, center, h).map(|(pos, _)| pos))
                .collect();
            if let Some(poly) = proj_face {
                let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 30);
                clipped.add(Shape::convex_polygon(poly, fill, Stroke::NONE));
            }

            let frustum_stroke = Stroke::new(1.7, color);
            for k in 0..4 {
                draw_segment_3d(&clipped, &cam, &view, c32, corners_w[k], center, h, frustum_stroke);
                draw_segment_3d(
                    &clipped,
                    &cam,
                    &view,
                    corners_w[k],
                    corners_w[(k + 1) % 4],
                    center,
                    h,
                    frustum_stroke,
                );
            }

            // Флажок «верх кадра» на верхней грани пирамиды (чтобы сразу видеть крен/переворот).
            let top_mid = Point3::from((corners_w[0].coords + corners_w[1].coords) * 0.5);
            let up_dir_world = rig_se3_cam.rotation * Vector3::new(0.0, -1.0, 0.0);
            let flag_tip = top_mid
                + Vector3::new(
                    up_dir_world.x as f32,
                    up_dir_world.y as f32,
                    up_dir_world.z as f32,
                ) * (frustum_depth * 0.25);
            let t0 = Point3::from(corners_w[0].coords * 0.65 + corners_w[1].coords * 0.35);
            let t1 = Point3::from(corners_w[0].coords * 0.35 + corners_w[1].coords * 0.65);
            draw_segment_3d(&clipped, &cam, &view, t0, flag_tip, center, h, frustum_stroke);
            draw_segment_3d(&clipped, &cam, &view, t1, flag_tip, center, h, frustum_stroke);

            // Оптический луч до средней глубины доски.
            if self.show_rays {
                let ray_len = mean_board_z.max(frustum_depth * 2.5) as f64;
                let ray_end = rig_se3_cam * Point3::new(0.0, 0.0, ray_len);
                let ray_end32 = Point3::new(ray_end.x as f32, ray_end.y as f32, ray_end.z as f32);
                draw_segment_3d(
                    &clipped,
                    &cam,
                    &view,
                    c32,
                    ray_end32,
                    center,
                    h,
                    Stroke::new(1.0, color.gamma_multiply(0.45)),
                );
            }

            // Центр оптики и подпись камеры.
            if let Some((pos, _)) = cam.project(&view, &c32, center, h) {
                clipped.circle_filled(pos, 4.0, color);
                clipped.text(
                    pos + vec2(6.0, -8.0),
                    Align2::LEFT_BOTTOM,
                    format!("Камера {i}"),
                    font_semibold(12.0),
                    color,
                );
            }
        }

        // 5. Линии базовых расстояний и подписи (мм и градусы схождения).
        if self.show_baselines {
            for pair in &pairs {
                let (Some(&pa), Some(&pb)) =
                    (cam_centers.get(pair.cam_a), cam_centers.get(pair.cam_b))
                else {
                    continue;
                };
                draw_segment_3d(
                    &clipped,
                    &cam,
                    &view,
                    pa,
                    pb,
                    center,
                    h,
                    Stroke::new(1.1, p.warn.gamma_multiply(0.8)),
                );
                let mid = Point3::from((pa.coords + pb.coords) * 0.5);
                if let Some((pos, _)) = cam.project(&view, &mid, center, h) {
                    let text = format!("{:.1} мм · {:.1}°", pair.baseline_mm, pair.vergence_deg);
                    let galley = clipped.layout_no_wrap(text, font_mono(10.5), p.text_primary);
                    let bg_rect = Rect::from_center_size(
                        pos + vec2(0.0, -10.0),
                        galley.size() + vec2(8.0, 4.0),
                    );
                    clipped.rect_filled(bg_rect, CornerRadius::ZERO, p.bg_panel.gamma_multiply(0.9));
                    clipped.rect_stroke(
                        bg_rect,
                        CornerRadius::ZERO,
                        Stroke::new(1.0, p.border_subtle),
                        egui::StrokeKind::Inside,
                    );
                    clipped.galley(bg_rect.min + vec2(4.0, 2.0), galley, p.text_primary);
                }
            }
        }

        // 6. Триада ориентации и HUD-легенда.
        draw_orientation_gizmo(&clipped, &cam, rect, p);

        let hud_pos = rect.left_top() + vec2(10.0, 8.0);
        let mut hud_lines = vec![format!(
            "Камер: {} · Видов доски: {} · Сетка: {:.0} мм",
            export.cam_se3_rig.len(),
            export.rig_se3_target.len(),
            grid_step
        )];
        if behind_camera_count > 0 {
            hud_lines.push(format!(
                "Внимание: {behind_camera_count} поз доски позади одной из камер (Z <= 0)"
            ));
        }
        let hud_color = if behind_camera_count > 0 {
            p.err
        } else {
            p.text_secondary
        };
        clipped.text(
            hud_pos,
            Align2::LEFT_TOP,
            hud_lines.join("\n"),
            font_mono(11.0),
            hud_color,
        );

        clipped.text(
            rect.left_bottom() + vec2(10.0, -8.0),
            Align2::LEFT_BOTTOM,
            "ЛКМ — вращение · ПКМ/СКМ — сдвиг · Колесо — масштаб",
            font_mono(10.5),
            p.text_muted,
        );
    }
}

fn camera_frustum_params(bundle: &CalibrationBundle, cam_idx: usize) -> (f64, f64, f64, f64, f64, f64) {
    let intr = bundle
        .export
        .cameras
        .get(cam_idx)
        .map(|c| &c.intrinsics);
    let fx = intr.map(|i| i.fx.abs().max(100.0)).unwrap_or(1000.0);
    let fy = intr.map(|i| i.fy.abs().max(100.0)).unwrap_or(1000.0);
    let (w, h) = bundle
        .metadata
        .as_ref()
        .and_then(|m| m.cameras.get(cam_idx))
        .map(|c| (c.width.max(1) as f64, c.height.max(1) as f64))
        .unwrap_or_else(|| {
            let cx = intr.map(|i| i.cx.abs()).unwrap_or(640.0);
            let cy = intr.map(|i| i.cy.abs()).unwrap_or(400.0);
            ((cx * 2.0).max(640.0), (cy * 2.0).max(480.0))
        });
    let cx = intr.map(|i| i.cx).unwrap_or(w * 0.5).clamp(0.0, w);
    let cy = intr.map(|i| i.cy).unwrap_or(h * 0.5).clamp(0.0, h);
    (w, h, fx, fy, cx, cy)
}

/// Компактная плашка с легендой-колорбаром поверх 3D-сцены (используется в Просмотрщике).
pub fn draw_colorbar_hud(
    painter: &egui::Painter,
    rect: Rect,
    p: &Palette,
    title: &str,
    lo_label: &str,
    hi_label: &str,
    sample_color: impl Fn(f32) -> Color32,
) {
    let bar_w = 140.0;
    let bar_h = 10.0;
    let box_rect = Rect::from_min_size(
        rect.left_bottom() + vec2(10.0, -56.0),
        vec2(bar_w + 18.0, 44.0),
    );
    painter.rect_filled(box_rect, CornerRadius::ZERO, p.bg_panel.gamma_multiply(0.92));
    painter.rect_stroke(
        box_rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );
    painter.text(
        box_rect.left_top() + vec2(9.0, 5.0),
        Align2::LEFT_TOP,
        title,
        font_semibold(10.5),
        p.text_secondary,
    );
    let bar_rect = Rect::from_min_size(box_rect.left_top() + vec2(9.0, 20.0), vec2(bar_w, bar_h));
    let steps = 28usize;
    let step_w = bar_w / steps as f32;
    for i in 0..steps {
        let t = i as f32 / (steps - 1) as f32;
        let seg = Rect::from_min_size(
            pos2(bar_rect.left() + i as f32 * step_w, bar_rect.top()),
            vec2(step_w + 0.5, bar_h),
        );
        painter.rect_filled(seg, 0.0, sample_color(t));
    }
    painter.rect_stroke(
        bar_rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Outside,
    );
    painter.text(
        pos2(bar_rect.left(), bar_rect.bottom() + 2.0),
        Align2::LEFT_TOP,
        lo_label,
        font_mono(9.5),
        p.text_muted,
    );
    painter.text(
        pos2(bar_rect.right(), bar_rect.bottom() + 2.0),
        Align2::RIGHT_TOP,
        hi_label,
        font_mono(9.5),
        p.text_muted,
    );
}

/// Палитра Viridis по пяти опорным цветам (`t in 0.0..=1.0`).
pub fn viridis(t: f32) -> Color32 {
    const STOPS: [[f32; 3]; 5] = [
        [68.0, 1.0, 84.0],
        [59.0, 82.0, 139.0],
        [33.0, 145.0, 140.0],
        [94.0, 201.0, 98.0],
        [253.0, 231.0, 37.0],
    ];
    sample_ramp(&STOPS, t)
}

/// Палитра Turbo/Plasma (от синего через бирюзовый и жёлтый к кораллово-красному)
/// — хороша для отображения погрешности `sigma_3d_mm` и смещения `|ΔX|`.
pub fn inferno_like(t: f32) -> Color32 {
    const STOPS: [[f32; 3]; 5] = [
        [45.0, 95.0, 210.0],
        [40.0, 185.0, 175.0],
        [235.0, 200.0, 65.0],
        [242.0, 120.0, 48.0],
        [220.0, 46.0, 68.0],
    ];
    sample_ramp(&STOPS, t)
}

fn sample_ramp(stops: &[[f32; 3]; 5], t: f32) -> Color32 {
    let u = t.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
    let i = (u.floor() as usize).min(stops.len() - 2);
    let f = u - i as f32;
    let mix = |k: usize| (stops[i][k] * (1.0 - f) + stops[i + 1][k] * f) as u8;
    Color32::from_rgb(mix(0), mix(1), mix(2))
}

/// Обёртка `Frame` для компактного тулбара внутри 3D-панели.
pub fn scene_toolbar_frame(p: &Palette) -> Frame {
    Frame::new()
        .fill(p.bg_card)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 4))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CENTER: Pos2 = pos2(400.0, 300.0);

    #[test]
    fn camera_zero_view_matches_the_image() {
        let cam = OrbitCamera::looking_from(Point3::origin(), Point3::new(0.0, 0.0, 500.0), 30.0);
        let view = cam.view();
        let (c, depth) = cam
            .project(&view, &Point3::new(0.0, 0.0, 500.0), CENTER, 600.0)
            .unwrap();
        assert!((c - CENTER).length() < 1e-3);
        assert!((depth - 500.0).abs() < 1e-3);
        // x кадра вправо, y кадра вниз.
        let (right, _) = cam
            .project(&view, &Point3::new(10.0, 0.0, 500.0), CENTER, 600.0)
            .unwrap();
        let (down, _) = cam
            .project(&view, &Point3::new(0.0, 10.0, 500.0), CENTER, 600.0)
            .unwrap();
        assert!(right.x > CENTER.x && (right.y - CENTER.y).abs() < 1e-3);
        assert!(down.y > CENTER.y && (down.x - CENTER.x).abs() < 1e-3);
        // Точка позади камеры не рисуется.
        assert!(
            cam.project(&view, &Point3::new(0.0, 0.0, -5.0), CENTER, 600.0)
                .is_none()
        );
    }

    #[test]
    fn looking_from_restores_the_eye() {
        let eye = Point3::new(30.0, -40.0, 10.0);
        let cam = OrbitCamera::looking_from(eye, Point3::new(5.0, 20.0, 400.0), 40.0);
        assert!((cam.eye() - eye).norm() < 1e-2);
    }

    #[test]
    fn target_stays_in_the_center_while_orbiting() {
        let mut cam =
            OrbitCamera::looking_from(Point3::origin(), Point3::new(20.0, 10.0, 450.0), 40.0);
        for _ in 0..7 {
            cam.rotate(37.0, -21.0);
            let (c, _) = cam.project(&cam.view(), &cam.target, CENTER, 600.0).unwrap();
            assert!((c - CENTER).length() < 1e-2, "{c:?}");
        }
    }

    #[test]
    fn pan_moves_the_scene_with_the_cursor() {
        let mut cam = OrbitCamera::looking_from(Point3::origin(), Point3::new(0.0, 0.0, 500.0), 30.0);
        let p = Point3::new(0.0, 0.0, 500.0);
        cam.pan(50.0, 20.0, 600.0);
        let (c, _) = cam.project(&cam.view(), &p, CENTER, 600.0).unwrap();
        assert!(
            (c.x - (CENTER.x + 50.0)).abs() < 0.5 && (c.y - (CENTER.y + 20.0)).abs() < 0.5,
            "{c:?}"
        );
    }
}
