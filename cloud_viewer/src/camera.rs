//! Орбитальная камера в системе координат камеры 0 пайплайна: x вправо, y вниз,
//! z вперёд. «Вверх» на экране — это -y, поэтому вид из камеры 0 совпадает с кадром.

use eframe::egui::{Pos2, pos2};
use nalgebra::{Isometry3, Point3, Vector3};

const UP: Vector3<f32> = Vector3::new(0.0, -1.0, 0.0);
const MAX_PITCH: f32 = 1.55;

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

    pub fn eye(&self) -> Point3<f32> {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + self.distance * Vector3::new(cp * sy, -sp, -cp * cy)
    }

    /// Мир → камера (камера смотрит вдоль -z, y камеры — экранный «вверх»).
    pub fn view(&self) -> Isometry3<f32> {
        Isometry3::look_at_rh(&self.eye(), &self.target, &UP)
    }

    /// Пиксели на единицу расстояния при глубине 1 для окна высотой `height` px.
    fn focal_px(&self, height: f32) -> f32 {
        0.5 * height / (0.5 * self.fov_deg.to_radians()).tan()
    }

    /// Экранная позиция и глубина точки; `None` — за камерой.
    pub fn project(&self, view: &Isometry3<f32>, p: &Point3<f32>, center: Pos2, height: f32) -> Option<(Pos2, f32)> {
        let c = view * p;
        let depth = -c.z;
        if depth <= 1e-3 * self.distance {
            return None;
        }
        let f = self.focal_px(height) / depth;
        Some((pos2(center.x + c.x * f, center.y - c.y * f), depth))
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * 0.005;
        self.pitch = (self.pitch + dy * 0.005).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Сдвиг цели так, чтобы сцена ехала за курсором.
    pub fn pan(&mut self, dx: f32, dy: f32, height: f32) {
        let rot = self.view().rotation.inverse();
        let right = rot * Vector3::x();
        let up = rot * Vector3::y();
        let scale = self.distance / self.focal_px(height);
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).max(1e-3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CENTER: Pos2 = pos2(400.0, 300.0);

    #[test]
    fn camera_zero_view_matches_the_image() {
        let cam = OrbitCamera::looking_from(Point3::origin(), Point3::new(0.0, 0.0, 500.0), 30.0);
        let view = cam.view();
        let (c, depth) = cam.project(&view, &Point3::new(0.0, 0.0, 500.0), CENTER, 600.0).unwrap();
        assert!((c - CENTER).length() < 1e-3);
        assert!((depth - 500.0).abs() < 1e-3);
        // x кадра вправо, y кадра вниз.
        let (right, _) = cam.project(&view, &Point3::new(10.0, 0.0, 500.0), CENTER, 600.0).unwrap();
        let (down, _) = cam.project(&view, &Point3::new(0.0, 10.0, 500.0), CENTER, 600.0).unwrap();
        assert!(right.x > CENTER.x && (right.y - CENTER.y).abs() < 1e-3);
        assert!(down.y > CENTER.y && (down.x - CENTER.x).abs() < 1e-3);
        // Точка позади камеры не рисуется.
        assert!(cam.project(&view, &Point3::new(0.0, 0.0, -5.0), CENTER, 600.0).is_none());
    }

    #[test]
    fn looking_from_restores_the_eye() {
        let eye = Point3::new(30.0, -40.0, 10.0);
        let cam = OrbitCamera::looking_from(eye, Point3::new(5.0, 20.0, 400.0), 40.0);
        assert!((cam.eye() - eye).norm() < 1e-2);
    }

    #[test]
    fn target_stays_in_the_center_while_orbiting() {
        let mut cam = OrbitCamera::looking_from(Point3::origin(), Point3::new(20.0, 10.0, 450.0), 40.0);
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
        assert!((c.x - (CENTER.x + 50.0)).abs() < 0.5 && (c.y - (CENTER.y + 20.0)).abs() < 0.5, "{c:?}");
    }
}
