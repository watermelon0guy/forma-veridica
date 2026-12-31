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
const DEFAULT_SCENE_FOV_DEG: f32 = 40.0;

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
                // Камера 0 стоит в начале координат и смотрит вдоль +Z на глубину сцены.
                let depth = if center.z > 1e-2 { center.z } else { dist };
                Self::looking_from(Point3::origin(), Point3::new(0.0, 0.0, depth), fov_deg)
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
    /// Индекс камеры рига, из которой смотрит ракурс «Из камеры».
    pub selected_camera: usize,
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
            selected_camera: 0,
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

    /// Ракурс «Из камеры `cam_idx`»: оптический центр и ось `+Z` камеры,
    /// цель на средней глубине досок и `fov_deg` по её реальным интринсикам.
    fn camera_view(
        bundle: &CalibrationBundle,
        cam_idx: usize,
        mean_board_z: f32,
        board_size: [f32; 2],
        canvas_aspect: f32,
    ) -> OrbitCamera {
        let cam_se3_rig = bundle
            .export
            .cam_se3_rig
            .get(cam_idx)
            .copied()
            .unwrap_or_else(Iso3::identity);
        let rig_se3_cam = cam_se3_rig.inverse();
        let eye64 = rig_se3_cam * Point3::origin();
        let eye = Point3::new(eye64.x as f32, eye64.y as f32, eye64.z as f32);

        // Средняя положительная глубина центров досок в СК выбранной камеры
        // (для удобного вращения вокруг мишени).
        let origin_shift = Self::board_origin_shift(bundle);
        let mut z_sum = 0.0f64;
        let mut z_cnt = 0usize;
        for pose in &bundle.export.rig_se3_target {
            let c_rig = *pose
                * Point3::new(
                    origin_shift + board_size[0] as f64 * 0.5,
                    origin_shift + board_size[1] as f64 * 0.5,
                    0.0,
                );
            let c_cam = cam_se3_rig * c_rig;
            if c_cam.z.is_finite() && c_cam.z > 0.0 {
                z_sum += c_cam.z;
                z_cnt += 1;
            }
        }
        let depth = if z_cnt > 0 {
            (z_sum / z_cnt as f64).max(20.0)
        } else {
            (mean_board_z as f64).max(20.0)
        };

        let target64 = rig_se3_cam * Point3::new(0.0, 0.0, depth);
        let target = Point3::new(target64.x as f32, target64.y as f32, target64.z as f32);

        // Базовая камера вдоль оптической оси; углы кадра камеры переводим в её
        // view-координаты, чтобы учесть крен (`roll`) относительно мирового UP.
        let mut cam = OrbitCamera::looking_from(eye, target, DEFAULT_SCENE_FOV_DEG);
        let view = cam.view();
        let (w_px, h_px, fx, fy, cx, cy) = camera_frustum_params(bundle, cam_idx);
        let corners_cam = [
            Point3::new((0.0 - cx) / fx, (0.0 - cy) / fy, 1.0),
            Point3::new((w_px - cx) / fx, (0.0 - cy) / fy, 1.0),
            Point3::new((w_px - cx) / fx, (h_px - cy) / fy, 1.0),
            Point3::new((0.0 - cx) / fx, (h_px - cy) / fy, 1.0),
        ];
        let mut tan_v = 0.0f64;
        let mut tan_h = 0.0f64;
        for corner_cam in corners_cam {
            let corner64 = rig_se3_cam * corner_cam;
            let corner_world = Point3::new(
                corner64.x as f32,
                corner64.y as f32,
                corner64.z as f32,
            );
            let c = view * corner_world;
            let depth = -(c.z as f64);
            if depth > 1e-4 {
                tan_v = tan_v.max((c.y as f64 / depth).abs());
                tan_h = tan_h.max((c.x as f64 / depth).abs());
            }
        }
        let aspect = (canvas_aspect as f64).max(0.25);
        let tan_half = tan_v.max(tan_h / aspect) * 1.15;
        cam.fov_deg = (2.0 * tan_half.atan().to_degrees() as f32).clamp(10.0, 110.0);

        cam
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
                DEFAULT_SCENE_FOV_DEG,
            ));
            self.last_signature = sig;
            self.selected_board = None;
            self.selected_camera = 0;
        }

        let num_cams = bundle.export.cam_se3_rig.len().max(1);
        if self.selected_camera >= num_cams {
            self.selected_camera = 0;
        }

        // Верхняя полоса управления 3D-сценой.
        let mut clicked_preset: Option<ViewPreset> = None;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let cam_label = format!("Из камеры {}", self.selected_camera);
            segmented_track(ui, p, |ui| {
                for (label, preset) in [
                    ("Изометрия", ViewPreset::Iso),
                    ("Сверху", ViewPreset::Top),
                    ("Спереди", ViewPreset::Front),
                    ("Сбоку", ViewPreset::Side),
                    (cam_label.as_str(), ViewPreset::Cam0),
                ] {
                    if segment_button(ui, p, false, label).clicked() {
                        clicked_preset = Some(preset);
                    }
                }
            });

            if num_cams > 1 {
                let cam_before = self.selected_camera;
                egui::ComboBox::from_id_salt("calib_scene_cam_select")
                    .width(96.0)
                    .selected_text(format!("Камера {}", self.selected_camera))
                    .show_ui(ui, |ui| {
                        for idx in 0..num_cams {
                            ui.selectable_value(
                                &mut self.selected_camera,
                                idx,
                                format!("Камера {idx}"),
                            );
                        }
                    });
                if clicked_preset.is_none() && self.selected_camera != cam_before {
                    // Смена камеры сразу переключает 3D-вид на выбранную камеру.
                    clicked_preset = Some(ViewPreset::Cam0);
                }
            }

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
        if let Some(preset) = clicked_preset {
            self.camera = Some(match preset {
                ViewPreset::Cam0 => {
                    let aspect = rect.width() / rect.height().max(1.0);
                    Self::camera_view(
                        bundle,
                        self.selected_camera,
                        mean_board_z,
                        board_size,
                        aspect,
                    )
                }
                _ => OrbitCamera::preset(preset, scene_center, scene_radius, DEFAULT_SCENE_FOV_DEG),
            });
        }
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
        // Когда смотрим прямо из начала координат, оси вырождаются и подпись «Z»
        // повисает в центре кадра поверх досок (ориентацию показывает триада в углу).
        let axis_len = (scene_radius * 0.22).clamp(15.0, 120.0);
        if (cam.eye() - Point3::origin()).norm() >= axis_len * 0.1 {
            draw_world_axes(&clipped, &cam, &view, rect, p, Point3::origin(), axis_len);
        }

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

            let at_cam_eye = (cam.eye() - c32).norm() < frustum_depth * 0.25;

            if at_cam_eye {
                // Смотрим прямо из этой камеры: рисуем только тонкую рамку её кадра
                // без затуманивающей заливки, флажка и луча из точки наблюдения.
                let frame_stroke = Stroke::new(1.2, color.gamma_multiply(0.75));
                for k in 0..4 {
                    draw_segment_3d(
                        &clipped,
                        &cam,
                        &view,
                        corners_w[k],
                        corners_w[(k + 1) % 4],
                        center,
                        h,
                        frame_stroke,
                    );
                }
                continue;
            }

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
    // Ширину плашки подбираем под заголовок и подписи шкалы, но не шире холста.
    let title_galley =
        painter.layout_no_wrap(title.to_owned(), font_semibold(10.5), p.text_secondary);
    let lo_galley = painter.layout_no_wrap(lo_label.to_owned(), font_mono(9.5), p.text_muted);
    let hi_galley = painter.layout_no_wrap(hi_label.to_owned(), font_mono(9.5), p.text_muted);
    let labels_w = lo_galley.size().x + hi_galley.size().x + 20.0;
    let needed_w = title_galley.size().x.max(labels_w) + 18.0;
    let max_w = (rect.width() - 20.0).max(80.0);
    let box_w = needed_w.max(168.0).min(max_w);
    let bar_w = box_w - 18.0;
    let bar_h = 10.0;
    let box_rect = Rect::from_min_size(
        rect.left_bottom() + vec2(10.0, -56.0),
        vec2(box_w, 44.0),
    );
    painter.rect_filled(box_rect, CornerRadius::ZERO, p.bg_panel.gamma_multiply(0.92));
    painter.rect_stroke(
        box_rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );
    painter.galley(
        box_rect.left_top() + vec2(9.0, 5.0),
        title_galley,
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
    painter.galley(
        pos2(bar_rect.left(), bar_rect.bottom() + 2.0),
        lo_galley,
        p.text_muted,
    );
    let hi_x = bar_rect.right() - hi_galley.size().x;
    painter.galley(
        pos2(hi_x, bar_rect.bottom() + 2.0),
        hi_galley,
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

    fn load_scene_test_bundle(
        tag: &str,
        f: f64,
        cam1_rotation: [f64; 4],
        cam1_translation: [f64; 3],
    ) -> CalibrationBundle {
        use lib_cv::calibration::load_calibration_bundle;

        let [rx, ry, rz, rw] = cam1_rotation;
        let [tx, ty, tz] = cam1_translation;
        // Камера 0 в начале координат, камера 1 — с заданной позой (высоко/повёрнута)
        // и собственными интринсиками/разрешением. Доска на глубине 160 мм.
        let yaml = format!(
            r#"export:
  kind: rig_extrinsics
  schema_version: 1
  cameras:
    - projection: {{type: pinhole}}
      distortion: {{type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}}
      sensor: {{type: identity}}
      intrinsics: {{fx: {f}, fy: {f}, cx: 640.0, cy: 430.0}}
    - projection: {{type: pinhole}}
      distortion: {{type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}}
      sensor: {{type: identity}}
      intrinsics: {{fx: 1400.0, fy: 1400.0, cx: 740.0, cy: 410.0}}
  cam_se3_rig:
    - rotation: [0.0, 0.0, 0.0, 1.0]
      translation: [0.0, 0.0, 0.0]
    - rotation: [{rx}, {ry}, {rz}, {rw}]
      translation: [{tx}, {ty}, {tz}]
  rig_se3_target:
    - rotation: [0.0, 0.0, 0.0, 1.0]
      translation: [-9.0, -6.0, 160.0]
  mean_reproj_error: 0.5
  per_cam_reproj_errors: [0.5, 0.5]
metadata:
  created_unix_sec: 0
  target_summary: "Chessboard 11x8"
  square_size_mm: 1.5
  board_size_mm: [18.0, 13.5]
  frame_step: 5
  cameras:
    - index: 0
      video_name: cam0.avi
      width: 1280
      height: 860
      fps: 30.0
      start_time_in_seconds: 0.0
    - index: 1
      video_name: cam1.avi
      width: 1400
      height: 900
      fps: 30.0
      start_time_in_seconds: 0.0
"#
        );
        let path = std::env::temp_dir().join(format!(
            "forma_veridica_scene3d_{tag}_test_{}_{}.yaml",
            std::process::id(),
            f as u32
        ));
        std::fs::write(&path, yaml).expect("запись временного YAML");
        let bundle = load_calibration_bundle(&path).expect("загрузка CalibrationBundle");
        let _ = std::fs::remove_file(&path);
        bundle
    }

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

    #[test]
    fn cam0_preset_looks_along_positive_z_even_with_off_axis_scene_center() {
        // Центр AABB сцены утянут вверх второй камерой, но «Из камеры 0» должен смотреть вдоль +Z.
        let cam = OrbitCamera::preset(
            ViewPreset::Cam0,
            Point3::new(15.0, -45.0, 90.0),
            120.0,
            DEFAULT_SCENE_FOV_DEG,
        );
        assert!((cam.eye() - Point3::origin()).norm() < 1e-3);
        let view = cam.view();
        let (board_pos, depth) = cam
            .project(&view, &Point3::new(0.0, 0.0, 160.0), CENTER, 600.0)
            .expect("точка на оптической оси должна быть перед камерой");
        assert!((board_pos - CENTER).length() < 1e-2, "{board_pos:?}");
        assert!((depth - 160.0).abs() < 1e-2);
    }

    #[test]
    fn calibration_cam0_camera_frames_boards_despite_elevated_second_camera() {
        let make_bundle = |f: f64| {
            load_scene_test_bundle("cam0", f, [0.0, 0.0, 0.0, 1.0], [0.0, 105.0, -45.0])
        };

        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let aspect = rect.width() / rect.height();

        // Проверяем как телеобъектив (fx=3500), так и широкоугольный объектив (fx=600).
        for f in [3500.0, 600.0] {
            let bundle = make_bundle(f);
            let (_, _, mean_board_z, board_size) =
                CalibrationSceneState::compute_scene_bounds(&bundle);
            let cam = CalibrationSceneState::camera_view(
                &bundle,
                0,
                mean_board_z,
                board_size,
                aspect,
            );
            assert!((cam.eye() - Point3::origin()).norm() < 1e-3);

            let view = cam.view();
            // Центр доски (в районе оси +Z на глубине 160 мм) виден по центру кадра.
            let (board_pos, depth) = cam
                .project(&view, &Point3::new(0.0, 0.0, 160.0), rect.center(), rect.height())
                .expect("доска должна проецироваться в кадр");
            assert!(rect.contains(board_pos), "f={f}: {board_pos:?}");
            assert!((board_pos - rect.center()).length() < 1e-2, "f={f}: {board_pos:?}");
            assert!((depth - 160.0).abs() < 1e-2);

            // Все 4 угла реального поля зрения камеры 0 помещаются в холст.
            let (w_px, h_px, fx, fy, cx, cy) = camera_frustum_params(&bundle, 0);
            let d = 30.0f64;
            for (u, v) in [(0.0, 0.0), (w_px, 0.0), (w_px, h_px), (0.0, h_px)] {
                let corner = Point3::new(
                    ((u - cx) / fx * d) as f32,
                    ((v - cy) / fy * d) as f32,
                    d as f32,
                );
                let (pos, _) = cam
                    .project(&view, &corner, rect.center(), rect.height())
                    .expect("угол кадра должен проецироваться");
                assert!(rect.contains(pos), "f={f}, corner=({u},{v}): {pos:?}");
            }
        }
    }

    #[test]
    fn camera_view_from_elevated_rotated_camera_frames_its_frustum() {
        // Камера 1 высоко сверху, повёрнута оптической осью к доске на z = 160 мм
        // и имеет крен 30° вокруг этой оси.
        let eye = Point3::<f64>::new(0.0, -105.0, 45.0);
        let look_at = Point3::<f64>::new(0.0, 0.0, 160.0);
        let z_axis = (look_at - eye).normalize();
        let down = Vector3::new(0.0, 1.0, 0.0);
        let x_axis = down.cross(&z_axis).normalize();
        let y_axis = z_axis.cross(&x_axis);
        let rotation_matrix = nalgebra::Matrix3::from_rows(&[
            x_axis.transpose(),
            y_axis.transpose(),
            z_axis.transpose(),
        ]);
        let base_rotation = nalgebra::UnitQuaternion::from_rotation_matrix(
            &nalgebra::Rotation3::from_matrix_unchecked(rotation_matrix),
        );
        let roll = nalgebra::UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 0.0, 1.0)),
            30.0_f64.to_radians(),
        );
        let rotation = roll * base_rotation;
        let translation = -(rotation.to_rotation_matrix() * eye.coords);
        let q = rotation.quaternion();
        let bundle = load_scene_test_bundle(
            "cam1_rotated",
            1000.0,
            [q.i, q.j, q.k, q.w],
            [translation.x, translation.y, translation.z],
        );

        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let aspect = rect.width() / rect.height();
        let (_, _, mean_board_z, board_size) =
            CalibrationSceneState::compute_scene_bounds(&bundle);
        let cam = CalibrationSceneState::camera_view(&bundle, 1, mean_board_z, board_size, aspect);

        let rig_se3_cam = bundle.export.cam_se3_rig[1].inverse();
        let expected_eye = Point3::new(0.0, -105.0, 45.0);
        assert!((cam.eye() - expected_eye).norm() < 1e-2, "{:?}", cam.eye());

        let view = cam.view();
        // Точка на оптической оси камеры 1 проецируется в центр холста.
        let axis64 = rig_se3_cam * Point3::new(0.0, 0.0, 160.0);
        let axis_pt = Point3::new(axis64.x as f32, axis64.y as f32, axis64.z as f32);
        let (axis_pos, axis_depth) = cam
            .project(&view, &axis_pt, rect.center(), rect.height())
            .expect("осевая точка должна быть перед камерой");
        assert!((axis_pos - rect.center()).length() < 1e-2, "{axis_pos:?}");
        assert!((axis_depth - 160.0).abs() < 1e-2, "{axis_depth}");

        // Все 4 угла кадра камеры 1 помещаются в холст.
        let (w_px, h_px, fx, fy, cx, cy) = camera_frustum_params(&bundle, 1);
        let d = 30.0f64;
        for (u, v) in [(0.0, 0.0), (w_px, 0.0), (w_px, h_px), (0.0, h_px)] {
            let corner_cam = Point3::new((u - cx) / fx * d, (v - cy) / fy * d, d);
            let corner64 = rig_se3_cam * corner_cam;
            let corner = Point3::new(corner64.x as f32, corner64.y as f32, corner64.z as f32);
            let (pos, _) = cam
                .project(&view, &corner, rect.center(), rect.height())
                .expect("угол кадра должен проецироваться");
            assert!(rect.contains(pos), "corner=({u},{v}): {pos:?}");
        }
    }

    #[test]
    fn camera_view_falls_back_to_identity_for_out_of_range_camera() {
        let bundle = load_scene_test_bundle(
            "fallback",
            1000.0,
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 105.0, -45.0],
        );
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let aspect = rect.width() / rect.height();
        let (_, _, mean_board_z, board_size) =
            CalibrationSceneState::compute_scene_bounds(&bundle);
        let cam = CalibrationSceneState::camera_view(&bundle, 99, mean_board_z, board_size, aspect);

        // За пределами массива берётся тождественная камера в начале координат,
        // смотрящая вдоль +Z на среднюю глубину досок.
        assert!((cam.eye() - Point3::origin()).norm() < 1e-3);
        assert!(
            (cam.target - Point3::new(0.0, 0.0, 160.0)).norm() < 1e-2,
            "{:?}",
            cam.target
        );
        assert!(cam.fov_deg.is_finite());
        assert!((10.0..=110.0).contains(&cam.fov_deg));

        let view = cam.view();
        let (pos, depth) = cam
            .project(
                &view,
                &Point3::new(0.0, 0.0, 160.0),
                rect.center(),
                rect.height(),
            )
            .expect("осевая точка должна быть перед камерой");
        assert!((pos - rect.center()).length() < 1e-2, "{pos:?}");
        assert!((depth - 160.0).abs() < 1e-2);
    }

    #[test]
    fn camera_view_uses_mean_board_depth_when_all_boards_are_behind_camera() {
        // Камера 1 развёрнута на 180° вокруг Y: центры досок имеют z < 0
        // в её СК, поэтому средняя глубина должна взяться из mean_board_z.
        let bundle = load_scene_test_bundle(
            "behind",
            1000.0,
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        );
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let aspect = rect.width() / rect.height();
        let (_, _, mean_board_z, board_size) =
            CalibrationSceneState::compute_scene_bounds(&bundle);
        assert!((mean_board_z - 160.0).abs() < 1e-3);

        // Убеждаемся, что доски действительно позади выбранной камеры.
        let board_center = Point3::new(0.0, 0.0, 160.0);
        assert!((bundle.export.cam_se3_rig[1] * board_center).z < 0.0);

        let cam = CalibrationSceneState::camera_view(&bundle, 1, mean_board_z, board_size, aspect);
        assert!((cam.eye() - Point3::origin()).norm() < 1e-3);
        // Цель на оптической оси на глубине fallback mean_board_z (160), а не 20.
        let rig_se3_cam = bundle.export.cam_se3_rig[1].inverse();
        let target64 = rig_se3_cam * Point3::new(0.0, 0.0, mean_board_z as f64);
        let expected_target = Point3::new(target64.x as f32, target64.y as f32, target64.z as f32);
        assert!(
            (cam.target - expected_target).norm() < 1e-2,
            "{:?}",
            cam.target
        );
        assert!((cam.target.z + 160.0).abs() < 1e-2, "{:?}", cam.target);
        assert!((10.0..=110.0).contains(&cam.fov_deg));
    }
}
