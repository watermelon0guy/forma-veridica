//! Сопоставление окна по образцу DIC: IC-GN с аффинной моделью окна и ZNSSD.
//!
//! В отличие от LK, окно может не только сдвигаться, но и поворачиваться,
//! растягиваться и скашиваться (6 параметров), поэтому шаблон можно держать
//! дольше одного шага: поворот объекта не ломает сравнение.
//!
//! Схема — inverse compositional Gauss–Newton (Pan и др.): градиенты и гессиан
//! считаются один раз по опорному окну, на каждой итерации пересчитывается только
//! целевое окно, а приращение применяется обратно: `W <- W * W(dp)^-1`.
//! Критерий — ZNSSD, то есть нормированная разность: линейная смена яркости и
//! контраста не мешает.

use image::GrayImage;
use nalgebra::{Matrix3, Matrix6, Vector6};

/// Яркость кадра в `f32` вместе с градиентами (центральные разности).
pub struct DicImage {
    width: usize,
    height: usize,
    data: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
}

impl DicImage {
    pub fn from_gray(img: &GrayImage) -> Self {
        let (w, h) = (img.width() as usize, img.height() as usize);
        Self::from_fn(w, h, |x, y| img.get_pixel(x as u32, y as u32)[0] as f32)
    }

    pub fn from_fn(width: usize, height: usize, f: impl Fn(usize, usize) -> f32) -> Self {
        let mut data = vec![0.0f32; width * height];
        for y in 0..height {
            for x in 0..width {
                data[y * width + x] = f(x, y);
            }
        }
        let mut gx = vec![0.0f32; width * height];
        let mut gy = vec![0.0f32; width * height];
        for y in 1..height.saturating_sub(1) {
            for x in 1..width.saturating_sub(1) {
                let i = y * width + x;
                gx[i] = 0.5 * (data[i + 1] - data[i - 1]);
                gy[i] = 0.5 * (data[i + width] - data[i - width]);
            }
        }
        Self {
            width,
            height,
            data,
            gx,
            gy,
        }
    }

    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Бикубическая интерполяция (Keys, a = -0.5); `None` у края кадра.
    fn bicubic(&self, buf: &[f32], x: f64, y: f64) -> Option<f64> {
        let (ix, iy) = (x.floor(), y.floor());
        if ix < 1.0 || iy < 1.0 || ix + 2.0 >= self.width as f64 || iy + 2.0 >= self.height as f64 {
            return None;
        }
        let (wx, wy) = (keys_weights(x - ix), keys_weights(y - iy));
        let (ix, iy) = (ix as usize, iy as usize);
        let mut acc = 0.0;
        for (j, wyj) in wy.iter().enumerate() {
            let row = (iy + j - 1) * self.width;
            let mut line = 0.0;
            for (i, wxi) in wx.iter().enumerate() {
                line += wxi * buf[row + ix + i - 1] as f64;
            }
            acc += wyj * line;
        }
        Some(acc)
    }

    /// Билинейная интерполяция — для грубого перебора сдвигов, где важна скорость.
    fn bilinear(&self, x: f64, y: f64) -> Option<f64> {
        let (ix, iy) = (x.floor(), y.floor());
        if ix < 0.0 || iy < 0.0 || ix + 1.0 >= self.width as f64 || iy + 1.0 >= self.height as f64 {
            return None;
        }
        let (fx, fy) = (x - ix, y - iy);
        let i = iy as usize * self.width + ix as usize;
        let d = &self.data;
        let top = d[i] as f64 * (1.0 - fx) + d[i + 1] as f64 * fx;
        let bottom = d[i + self.width] as f64 * (1.0 - fx) + d[i + self.width + 1] as f64 * fx;
        Some(top * (1.0 - fy) + bottom * fy)
    }
}

fn keys_weights(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

/// Аффинная модель окна как матрица 3×3 в координатах относительно центра
/// опорного окна: `x_target = center + M · (dx, dy, 1)`.
pub type Warp = Matrix3<f64>;

/// Параметры `(u, ux, uy, v, vx, vy)` → матрица модели окна.
fn warp_from(p: &Vector6<f64>) -> Warp {
    Matrix3::new(1.0 + p[1], p[2], p[0], p[4], 1.0 + p[5], p[3], 0.0, 0.0, 1.0)
}

/// Чистый сдвиг на `(u, v)` без деформации.
pub fn translation(u: f64, v: f64) -> Warp {
    Matrix3::new(1.0, 0.0, u, 0.0, 1.0, v, 0.0, 0.0, 1.0)
}

/// Опорное окно: всё, что IC-GN считает один раз.
pub struct Subset {
    pub center: [f64; 2],
    radius: i32,
    offsets: Vec<[f64; 2]>,
    /// `f - mean(f)` в опорном окне.
    centered: Vec<f64>,
    /// Корень из суммы квадратов `centered`.
    norm: f64,
    /// Строки якобиана: градиент, умноженный на производную модели окна.
    jacobian: Vec<[f64; 6]>,
    hessian_inv: Matrix6<f64>,
}

impl Subset {
    /// `None`, если окно выходит за кадр или в нём нет текстуры (гессиан вырожден).
    pub fn new(img: &DicImage, center: [f64; 2], radius: i32) -> Option<Self> {
        let n = ((2 * radius + 1) * (2 * radius + 1)) as usize;
        let mut offsets = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        let mut jacobian = Vec::with_capacity(n);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let (x, y) = (center[0] + dx as f64, center[1] + dy as f64);
                let f = img.bicubic(&img.data, x, y)?;
                let gx = img.bicubic(&img.gx, x, y)?;
                let gy = img.bicubic(&img.gy, x, y)?;
                let (dx, dy) = (dx as f64, dy as f64);
                offsets.push([dx, dy]);
                values.push(f);
                jacobian.push([gx, gx * dx, gx * dy, gy, gy * dx, gy * dy]);
            }
        }
        let mean = values.iter().sum::<f64>() / n as f64;
        let centered: Vec<f64> = values.iter().map(|v| v - mean).collect();
        let norm = centered.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm < 1e-6 {
            return None;
        }
        let mut hessian = Matrix6::zeros();
        for j in &jacobian {
            let j = Vector6::from_column_slice(j);
            hessian += j * j.transpose();
        }
        let hessian_inv = hessian.try_inverse()?;
        Some(Self {
            center,
            radius,
            offsets,
            centered,
            norm,
            jacobian,
            hessian_inv,
        })
    }

    /// Позиция центра окна в целевом кадре для модели `m`.
    pub fn position(&self, m: &Warp) -> [f64; 2] {
        [self.center[0] + m[(0, 2)], self.center[1] + m[(1, 2)]]
    }

    /// Целевое окно `g - mean(g)` и его норма; `None` у края кадра.
    fn sample(&self, img: &DicImage, m: &Warp) -> Option<(Vec<f64>, f64)> {
        let mut g = Vec::with_capacity(self.offsets.len());
        for o in &self.offsets {
            let x = self.center[0] + m[(0, 0)] * o[0] + m[(0, 1)] * o[1] + m[(0, 2)];
            let y = self.center[1] + m[(1, 0)] * o[0] + m[(1, 1)] * o[1] + m[(1, 2)];
            g.push(img.bicubic(&img.data, x, y)?);
        }
        let mean = g.iter().sum::<f64>() / g.len() as f64;
        for v in &mut g {
            *v -= mean;
        }
        let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        Some((g, norm))
    }

    fn zncc(&self, g: &[f64], g_norm: f64) -> f64 {
        let dot: f64 = self.centered.iter().zip(g).map(|(f, g)| f * g).sum();
        dot / (self.norm * g_norm)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DicFailure {
    /// Окно вышло за кадр.
    OutOfBounds,
    /// Целевое окно без контраста.
    Flat,
    /// Итерации не сошлись за отведённое число шагов.
    NoConvergence,
}

#[derive(Debug, Clone, Copy)]
pub struct DicFit {
    pub warp: Warp,
    /// Нормированная корреляция окна: 1 — совпадение, 0 — нет связи.
    pub zncc: f64,
    pub iterations: usize,
}

/// IC-GN от начального приближения `init`.
pub fn solve(sub: &Subset, img: &DicImage, init: &Warp, max_iterations: usize) -> Result<DicFit, DicFailure> {
    let mut m = *init;
    let r = sub.radius as f64;
    for it in 1..=max_iterations {
        let (g, g_norm) = sub.sample(img, &m).ok_or(DicFailure::OutOfBounds)?;
        if g_norm < 1e-6 {
            return Err(DicFailure::Flat);
        }
        let scale = sub.norm / g_norm;
        let mut b = Vector6::zeros();
        for ((j, f), g) in sub.jacobian.iter().zip(&sub.centered).zip(&g) {
            let residual = f - scale * g;
            b += Vector6::from_column_slice(j) * residual;
        }
        let dp = -(sub.hessian_inv * b);
        let step = warp_from(&dp).try_inverse().ok_or(DicFailure::NoConvergence)?;
        m *= step;
        // Сдвиг и деформация в одной шкале: деформацию оцениваем смещением края окна.
        let change = (dp[0] * dp[0]
            + dp[3] * dp[3]
            + r * r * (dp[1] * dp[1] + dp[2] * dp[2] + dp[4] * dp[4] + dp[5] * dp[5]))
            .sqrt();
        if change < 1e-3 {
            let (g, g_norm) = sub.sample(img, &m).ok_or(DicFailure::OutOfBounds)?;
            if g_norm < 1e-6 {
                return Err(DicFailure::Flat);
            }
            return Ok(DicFit {
                warp: m,
                zncc: sub.zncc(&g, g_norm),
                iterations: it,
            });
        }
    }
    Err(DicFailure::NoConvergence)
}

/// Грубый перебор целых сдвигов вокруг `prior` (деформация берётся из него же).
/// Нужен там, где смещение больше радиуса сходимости IC-GN.
pub fn integer_search(sub: &Subset, img: &DicImage, prior: &Warp, radius: i32) -> Option<Warp> {
    let mut best: Option<(f64, Warp)> = None;
    let mut g = Vec::with_capacity(sub.offsets.len());
    for ty in -radius..=radius {
        'shift: for tx in -radius..=radius {
            let mut m = *prior;
            m[(0, 2)] += tx as f64;
            m[(1, 2)] += ty as f64;
            g.clear();
            for o in &sub.offsets {
                let x = sub.center[0] + m[(0, 0)] * o[0] + m[(0, 1)] * o[1] + m[(0, 2)];
                let y = sub.center[1] + m[(1, 0)] * o[0] + m[(1, 1)] * o[1] + m[(1, 2)];
                match img.bilinear(x, y) {
                    Some(v) => g.push(v),
                    None => continue 'shift,
                }
            }
            let mean = g.iter().sum::<f64>() / g.len() as f64;
            let norm = g.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>().sqrt();
            if norm < 1e-6 {
                continue;
            }
            let dot: f64 = sub.centered.iter().zip(&g).map(|(f, g)| f * (g - mean)).sum();
            let score = dot / (sub.norm * norm);
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((score, m));
            }
        }
    }
    best.map(|(_, m)| m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Крапинка: сумма гауссовых пятен с детерминированным разбросом.
    fn speckle(n: usize, size: f64, seed: u64) -> Vec<(f64, f64, f64)> {
        let mut s = seed;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 1_000_000) as f64 / 1_000_000.0
        };
        (0..n)
            .map(|_| (next() * size, next() * size, 60.0 + 140.0 * next()))
            .collect()
    }

    fn render(spots: &[(f64, f64, f64)], x: f64, y: f64) -> f32 {
        let sigma2 = 2.0 * 2.0f64.powi(2);
        let v: f64 = spots
            .iter()
            .map(|(sx, sy, a)| a * (-((x - sx).powi(2) + (y - sy).powi(2)) / sigma2).exp())
            .sum();
        (20.0 + v) as f32
    }

    #[test]
    fn recovers_known_affine_motion() {
        let size = 160usize;
        let spots = speckle(700, size as f64, 0x9E37_79B9_7F4A_7C15);
        let reference = DicImage::from_fn(size, size, |x, y| render(&spots, x as f64, y as f64));
        // Цель: поворот на 3°, растяжение 2% и сдвиг; координаты целевого
        // кадра отображаются обратно в опорный, чтобы картинка была точной.
        let c = 80.0;
        let (a, s) = (3.0f64.to_radians(), 1.02);
        let lin = Matrix3::new(s * a.cos(), -s * a.sin(), 0.0, s * a.sin(), s * a.cos(), 0.0, 0.0, 0.0, 1.0);
        let shift = (2.3, -1.7);
        let inv = lin.try_inverse().unwrap();
        let target = DicImage::from_fn(size, size, |x, y| {
            let (dx, dy) = (x as f64 - c - shift.0, y as f64 - c - shift.1);
            let rx = c + inv[(0, 0)] * dx + inv[(0, 1)] * dy;
            let ry = c + inv[(1, 0)] * dx + inv[(1, 1)] * dy;
            render(&spots, rx, ry)
        });

        let x0 = [74.4, 86.7];
        let sub = Subset::new(&reference, x0, 12).expect("окно с текстурой");
        // Истинная позиция центра окна в цели.
        let (dx, dy) = (x0[0] - c, x0[1] - c);
        let truth = [
            c + lin[(0, 0)] * dx + lin[(0, 1)] * dy + shift.0,
            c + lin[(1, 0)] * dx + lin[(1, 1)] * dy + shift.1,
        ];
        let fit = solve(&sub, &target, &translation(2.0, -2.0), 50).expect("сходимость");
        let pos = sub.position(&fit.warp);
        let err = ((pos[0] - truth[0]).powi(2) + (pos[1] - truth[1]).powi(2)).sqrt();
        assert!(err < 0.05, "ошибка позиции {err} px");
        assert!(fit.zncc > 0.99, "zncc {}", fit.zncc);
        // Линейная часть модели — тот же поворот и растяжение.
        assert!((fit.warp[(0, 0)] - lin[(0, 0)]).abs() < 0.01);
        assert!((fit.warp[(1, 0)] - lin[(1, 0)]).abs() < 0.01);
    }

    #[test]
    fn integer_search_brings_far_shift_into_reach() {
        let size = 120usize;
        let spots = speckle(400, size as f64, 7);
        let reference = DicImage::from_fn(size, size, |x, y| render(&spots, x as f64, y as f64));
        let target = DicImage::from_fn(size, size, |x, y| render(&spots, x as f64 - 7.4, y as f64 + 5.2));
        let sub = Subset::new(&reference, [60.0, 60.0], 10).unwrap();
        let coarse = integer_search(&sub, &target, &Matrix3::identity(), 10).unwrap();
        let fit = solve(&sub, &target, &coarse, 50).unwrap();
        let pos = sub.position(&fit.warp);
        assert!((pos[0] - 67.4).abs() < 0.05 && (pos[1] - 54.8).abs() < 0.05, "{pos:?}");
    }

    #[test]
    fn flat_window_is_rejected() {
        let img = DicImage::from_fn(50, 50, |_, _| 100.0);
        assert!(Subset::new(&img, [25.0, 25.0], 8).is_none());
    }
}
