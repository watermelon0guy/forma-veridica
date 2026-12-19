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

use std::fmt::Write as _;

use image::GrayImage;
use nalgebra::{Matrix3, Matrix6, Point2, Vector6};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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
        let data: Vec<f32> = img.as_raw().iter().map(|&v| v as f32).collect();
        Self::from_data(w, h, data)
    }

    pub fn from_fn(width: usize, height: usize, f: impl Fn(usize, usize) -> f32) -> Self {
        let mut data = vec![0.0f32; width * height];
        for y in 0..height {
            for x in 0..width {
                data[y * width + x] = f(x, y);
            }
        }
        Self::from_data(width, height, data)
    }

    fn from_data(width: usize, height: usize, data: Vec<f32>) -> Self {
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
    /// `f - mean(f)` в опорном окне.
    centered: Vec<f32>,
    /// Корень из суммы квадратов `centered`.
    norm: f64,
    /// Строки якобиана: градиент, умноженный на производную модели окна.
    jacobian: Vec<[f32; 6]>,
    hessian_inv: Matrix6<f64>,
}

impl Subset {
    /// `None`, если окно выходит за кадр или в нём нет текстуры (гессиан вырожден).
    pub fn new(img: &DicImage, center: [f64; 2], radius: i32) -> Option<Self> {
        if radius < 0 {
            return None;
        }
        let side = (2 * radius + 1) as usize;
        let n = side * side;
        let mut values = Vec::with_capacity(n);
        let mut jacobian: Vec<[f32; 6]> = Vec::with_capacity(n);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let (x, y) = (center[0] + dx as f64, center[1] + dy as f64);
                let f = img.bicubic(&img.data, x, y)?;
                let gx = img.bicubic(&img.gx, x, y)?;
                let gy = img.bicubic(&img.gy, x, y)?;
                let (dx, dy) = (dx as f64, dy as f64);
                values.push(f);
                jacobian.push([
                    gx as f32,
                    (gx * dx) as f32,
                    (gx * dy) as f32,
                    gy as f32,
                    (gy * dx) as f32,
                    (gy * dy) as f32,
                ]);
            }
        }
        let mean = values.iter().sum::<f64>() / n as f64;
        let centered: Vec<f32> = values.iter().map(|v| (v - mean) as f32).collect();
        let norm = centered
            .iter()
            .map(|&v| {
                let v = v as f64;
                v * v
            })
            .sum::<f64>()
            .sqrt();
        if norm < 1e-6 {
            return None;
        }
        let mut hessian = Matrix6::zeros();
        for j in &jacobian {
            let j = Vector6::new(
                j[0] as f64,
                j[1] as f64,
                j[2] as f64,
                j[3] as f64,
                j[4] as f64,
                j[5] as f64,
            );
            hessian += j * j.transpose();
        }
        let hessian_inv = hessian.try_inverse()?;
        Some(Self {
            center,
            radius,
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

    /// Целевое окно `g - mean(g)` в переиспользуемом буфере `g`; возвращает
    /// его норму. `None` у края кадра.
    fn sample_into(&self, img: &DicImage, m: &Warp, g: &mut Vec<f64>) -> Option<f64> {
        let side = (2 * self.radius + 1) as usize;
        let n = side * side;
        g.clear();
        if g.capacity() < n {
            g.reserve(n);
        }
        for dy in -self.radius..=self.radius {
            let dyf = dy as f64;
            for dx in -self.radius..=self.radius {
                let dxf = dx as f64;
                let x = self.center[0] + m[(0, 0)] * dxf + m[(0, 1)] * dyf + m[(0, 2)];
                let y = self.center[1] + m[(1, 0)] * dxf + m[(1, 1)] * dyf + m[(1, 2)];
                g.push(img.bicubic(&img.data, x, y)?);
            }
        }
        let mean = g.iter().sum::<f64>() / n as f64;
        for v in g.iter_mut() {
            *v -= mean;
        }
        let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        Some(norm)
    }

    fn zncc(&self, g: &[f64], g_norm: f64) -> f64 {
        let dot: f64 = self
            .centered
            .iter()
            .zip(g)
            .map(|(&f, g)| f as f64 * g)
            .sum();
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
    let side = (2 * sub.radius + 1) as usize;
    let mut scratch = Vec::with_capacity(side * side);
    solve_with_scratch(sub, img, init, max_iterations, &mut scratch)
}

/// IC-GN с переиспользуемым буфером целевого окна — без аллокаций в горячем цикле.
pub fn solve_with_scratch(
    sub: &Subset,
    img: &DicImage,
    init: &Warp,
    max_iterations: usize,
    scratch: &mut Vec<f64>,
) -> Result<DicFit, DicFailure> {
    let mut m = *init;
    let r = sub.radius as f64;
    for it in 1..=max_iterations {
        let g_norm = sub
            .sample_into(img, &m, scratch)
            .ok_or(DicFailure::OutOfBounds)?;
        if g_norm < 1e-6 {
            return Err(DicFailure::Flat);
        }
        let scale = sub.norm / g_norm;
        let mut b = Vector6::zeros();
        for ((j, f), g) in sub
            .jacobian
            .iter()
            .zip(&sub.centered)
            .zip(scratch.iter())
        {
            let residual = *f as f64 - scale * *g;
            let j = Vector6::new(
                j[0] as f64,
                j[1] as f64,
                j[2] as f64,
                j[3] as f64,
                j[4] as f64,
                j[5] as f64,
            );
            b += j * residual;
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
            let g_norm = sub
                .sample_into(img, &m, scratch)
                .ok_or(DicFailure::OutOfBounds)?;
            if g_norm < 1e-6 {
                return Err(DicFailure::Flat);
            }
            return Ok(DicFit {
                warp: m,
                zncc: sub.zncc(scratch, g_norm),
                iterations: it,
            });
        }
    }
    Err(DicFailure::NoConvergence)
}

/// Причина отказа трекера IC-GN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcgnFailure {
    NoSubset,
    OutOfBounds,
    Flat,
    NoConvergence,
    LowCorrelation,
    AmbiguousPeak,
}

impl From<DicFailure> for IcgnFailure {
    fn from(failure: DicFailure) -> Self {
        match failure {
            DicFailure::OutOfBounds => Self::OutOfBounds,
            DicFailure::Flat => Self::Flat,
            DicFailure::NoConvergence => Self::NoConvergence,
        }
    }
}

/// Режим опорного окна трекера.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum IcgnMode {
    /// Опора — кадр, где окно взято; меняется на прошлый кадр при ZNCC < `z_update`.
    #[default]
    Reference,
    /// Опора — всегда прошлый кадр, как у LK.
    Chain,
}

/// Параметры трекера IC-GN.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct IcgnParams {
    pub mode: IcgnMode,
    pub window_radius: i32,
    pub search_radius: i32,
    pub z_fail: f64,
    pub z_update: f64,
    pub max_iterations: usize,
    pub min_peak_margin: f64,
}

impl Default for IcgnParams {
    fn default() -> Self {
        Self {
            mode: IcgnMode::Reference,
            window_radius: 12,
            search_radius: 12,
            z_fail: 0.8,
            z_update: 0.95,
            max_iterations: 30,
            min_peak_margin: 0.05,
        }
    }
}

/// Счётчики отказов IC-GN за прогон.
#[derive(Debug, Clone, Default)]
pub struct IcgnLosses {
    /// Сколько измерений сделано (трек × камера).
    pub measurements: usize,
    /// Не удалось построить опорное окно.
    pub no_subset: usize,
    /// Окно вышло за кадр.
    pub out_of_bounds: usize,
    /// Целевое окно без контраста.
    pub flat: usize,
    /// Итерации не сошлись.
    pub no_convergence: usize,
    /// Сошлось, но ZNCC ниже `z_fail`.
    pub low_correlation: usize,
    /// Грубый перебор нашёл неоднозначный пик.
    pub ambiguous_peak: usize,
    /// Трек погиб из-за требования «измерен во всех камерах».
    pub partial_cameras: usize,
    /// Сколько раз опора менялась на прошлый кадр.
    pub reference_updates: usize,
    /// (измерений, провалов) по камерам — динамической длины `num_cameras`.
    pub by_camera: Vec<(usize, usize)>,
}

impl IcgnLosses {
    /// Сложить счётчики (для накопления по сэмплам).
    pub fn merge(&mut self, other: &Self) {
        self.measurements += other.measurements;
        self.no_subset += other.no_subset;
        self.out_of_bounds += other.out_of_bounds;
        self.flat += other.flat;
        self.no_convergence += other.no_convergence;
        self.low_correlation += other.low_correlation;
        self.ambiguous_peak += other.ambiguous_peak;
        self.partial_cameras += other.partial_cameras;
        self.reference_updates += other.reference_updates;
        if self.by_camera.len() < other.by_camera.len() {
            self.by_camera.resize(other.by_camera.len(), (0, 0));
        }
        for (dst, src) in self.by_camera.iter_mut().zip(other.by_camera.iter()) {
            dst.0 += src.0;
            dst.1 += src.1;
        }
    }

    fn fail(&mut self, camera: usize, failure: IcgnFailure) {
        match failure {
            IcgnFailure::NoSubset => self.no_subset += 1,
            IcgnFailure::OutOfBounds => self.out_of_bounds += 1,
            IcgnFailure::Flat => self.flat += 1,
            IcgnFailure::NoConvergence => self.no_convergence += 1,
            IcgnFailure::LowCorrelation => self.low_correlation += 1,
            IcgnFailure::AmbiguousPeak => self.ambiguous_peak += 1,
        }
        if let Some(entry) = self.by_camera.get_mut(camera) {
            entry.1 += 1;
        }
    }

    fn cameras_line(by_camera: &[(usize, usize)]) -> String {
        let mut line = String::new();
        for (cam, &(measured, failed)) in by_camera.iter().enumerate() {
            if measured == 0 {
                continue;
            }
            let share = 100.0 * failed as f64 / measured as f64;
            let _ = write!(line, " кам{cam}: {failed}/{measured} ({share:.1}%)");
        }
        line
    }

    /// Однострочная сводка для лога.
    pub fn summary(&self) -> String {
        format!(
            "измерений {}, провал: нет окна {}, за кадром {}, без текстуры {}, \
             не сошлось {}, низкая корреляция {}, неоднозначный пик {}, \
             частично по камерам {}, смена опоры {}; провалы по камерам:{}",
            self.measurements,
            self.no_subset,
            self.out_of_bounds,
            self.flat,
            self.no_convergence,
            self.low_correlation,
            self.ambiguous_peak,
            self.partial_cameras,
            self.reference_updates,
            Self::cameras_line(&self.by_camera),
        )
    }
}

/// Результат измерения трека на сэмпле.
#[derive(Debug, Clone)]
pub struct IcgnOutcome {
    pub pos: Vec<Option<Point2<f64>>>,
    pub zncc: Vec<Option<f32>>,
    pub ok: bool,
}

struct IcgnCam {
    sub: Subset,
    frame: usize,
    warp: Warp,
    pos: [f64; 2],
}

enum Slot {
    Dead,
    /// Для каждой камеры: `None` — камеры не было в сиде, `Some(true)` — окно
    /// построилось, `Some(false)` — отказ `Subset::new`.
    InitFailed(Vec<Option<bool>>),
    Active(Vec<Option<IcgnCam>>),
}

/// IC-GN от приближения; при неудаче — перебор целых сдвигов и повтор.
fn measure_with_scratch(
    sub: &Subset,
    img: &DicImage,
    init: &Warp,
    params: &IcgnParams,
    scratch: &mut Vec<f64>,
) -> Result<DicFit, IcgnFailure> {
    let first = solve_with_scratch(sub, img, init, params.max_iterations, scratch);
    match first {
        Ok(fit) if fit.zncc >= params.z_fail => return Ok(fit),
        _ => {}
    }
    if params.search_radius > 0 {
        let coarse = integer_search_checked(
            sub,
            img,
            init,
            params.search_radius,
            params.min_peak_margin,
            scratch,
        )?;
        return match solve_with_scratch(sub, img, &coarse, params.max_iterations, scratch) {
            Ok(fit) if fit.zncc >= params.z_fail => Ok(fit),
            Ok(_) => Err(IcgnFailure::LowCorrelation),
            Err(failure) => Err(failure.into()),
        };
    }
    match first {
        Ok(_) => Err(IcgnFailure::LowCorrelation),
        Err(failure) => Err(failure.into()),
    }
}

impl IcgnCam {
    fn start(sub: Subset, pos: [f64; 2]) -> Self {
        Self {
            sub,
            frame: 0,
            warp: Matrix3::identity(),
            pos,
        }
    }

    fn measure_step(
        &mut self,
        sample_idx: usize,
        prev: &DicImage,
        cur: &DicImage,
        params: &IcgnParams,
        scratch: &mut Vec<f64>,
    ) -> (Result<DicFit, IcgnFailure>, bool) {
        let mut updated = false;
        let first = measure_with_scratch(&self.sub, cur, &self.warp, params, scratch);
        let needs_update = match &first {
            Ok(fit) => fit.zncc < params.z_update,
            Err(_) => true,
        };
        let fit = if params.mode == IcgnMode::Reference
            && sample_idx > 0
            && self.frame != sample_idx - 1
            && needs_update
        {
            match Subset::new(prev, self.pos, params.window_radius) {
                Some(sub) => {
                    match measure_with_scratch(
                        &sub,
                        cur,
                        &Matrix3::identity(),
                        params,
                        scratch,
                    ) {
                        Ok(fit) => {
                            self.sub = sub;
                            self.frame = sample_idx - 1;
                            updated = true;
                            Ok(fit)
                        }
                        Err(failure) => match first {
                            Ok(fit) => Ok(fit),
                            Err(_) => Err(failure),
                        },
                    }
                }
                None => match first {
                    Ok(fit) => Ok(fit),
                    Err(_) => Err(IcgnFailure::NoSubset),
                },
            }
        } else {
            first
        };
        let fit = match fit {
            Ok(fit) => fit,
            Err(failure) => return (Err(failure), updated),
        };
        self.warp = fit.warp;
        self.pos = self.sub.position(&fit.warp);
        if params.mode == IcgnMode::Chain {
            // Следующий шаг сравнивает с этим кадром.
            match Subset::new(cur, self.pos, params.window_radius) {
                Some(sub) => {
                    self.sub = sub;
                    self.frame = sample_idx;
                    self.warp = Matrix3::identity();
                }
                None => return (Err(IcgnFailure::NoSubset), updated),
            }
        }
        (Ok(fit), updated)
    }
}

/// Трекер IC-GN по всем сидам: по одному окну на камеру для каждого трека.
pub struct IcgnTracker {
    slots: Vec<Slot>,
}


impl IcgnTracker {
    /// Окна на кадре 0 строятся параллельно по всем сидам. Для каждой
    /// камеры с `Some`-сидом строится `Subset`; трек активен, если окон
    /// построено минимум два, иначе слот сразу `InitFailed`.
    pub fn new(
        first_frames: &[&DicImage],
        seeds: &[Vec<Option<Point2<f64>>>],
        params: &IcgnParams,
    ) -> Self {
        let radius = params.window_radius;
        let num_cameras = first_frames
            .len()
            .max(seeds.iter().map(Vec::len).max().unwrap_or(0));
        let built: Vec<(Vec<Option<IcgnCam>>, Vec<Option<bool>>)> = seeds
            .par_iter()
            .map(|seed| {
                let mut cams: Vec<Option<IcgnCam>> = Vec::with_capacity(num_cameras);
                let mut init_status = vec![None; num_cameras];
                for camera in 0..num_cameras {
                    let Some(pos) = seed.get(camera).and_then(|p| *p) else {
                        cams.push(None);
                        continue;
                    };
                    let sub = first_frames
                        .get(camera)
                        .and_then(|img| Subset::new(img, [pos.x, pos.y], radius));
                    match sub {
                        Some(sub) => {
                            init_status[camera] = Some(true);
                            cams.push(Some(IcgnCam::start(sub, [pos.x, pos.y])));
                        }
                        None => {
                            init_status[camera] = Some(false);
                            cams.push(None);
                        }
                    }
                }
                (cams, init_status)
            })
            .collect();
        let slots = built
            .into_iter()
            .map(|(cams, init_status)| {
                let built_count = cams.iter().filter(|cam| cam.is_some()).count();
                if built_count >= 2 {
                    Slot::Active(cams)
                } else {
                    Slot::InitFailed(init_status)
                }
            })
            .collect();
        Self { slots }
    }

    /// Провести все живые треки через кадр `sample_idx`.
    pub fn step(
        &mut self,
        sample_idx: u64,
        prev_imgs: &[&DicImage],
        curr_imgs: &[&DicImage],
        params: &IcgnParams,
    ) -> (Vec<Option<IcgnOutcome>>, IcgnLosses) {
        let side = (2 * params.window_radius + 1).max(1) as usize;
        let capacity = side * side;
        let results: Vec<(Option<IcgnOutcome>, IcgnLosses)> = self
            .slots
            .par_iter_mut()
            .map_init(
                || Vec::<f64>::with_capacity(capacity),
                |scratch, slot| {
                    step_slot(slot, sample_idx, prev_imgs, curr_imgs, params, scratch)
                },
            )
            .collect();
        let mut outcomes = Vec::with_capacity(results.len());
        let mut total = IcgnLosses::default();
        for (outcome, losses) in results {
            outcomes.push(outcome);
            total.merge(&losses);
        }
        (outcomes, total)
    }

    /// Навсегда закрыть слот трека: 3D-гейт отсеял его, и 2D-измерение
    /// больше не должно возвращать позицию (12.6).
    pub fn kill(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            *slot = Slot::Dead;
        }
    }
}

fn step_slot(
    slot: &mut Slot,
    sample_idx: u64,
    prev_imgs: &[&DicImage],
    curr_imgs: &[&DicImage],
    params: &IcgnParams,
    scratch: &mut Vec<f64>,
) -> (Option<IcgnOutcome>, IcgnLosses) {
    let mut losses = IcgnLosses::default();
    match slot {
        Slot::Dead => (None, losses),
        Slot::InitFailed(init_status) => {
            let num_cameras = init_status.len();
            losses.by_camera = vec![(0, 0); num_cameras];
            let mut successes = 0usize;
            let mut failures = 0usize;
            for (camera, status) in init_status.iter().enumerate() {
                let Some(built) = *status else {
                    continue;
                };
                losses.measurements += 1;
                losses.by_camera[camera].0 += 1;
                if built {
                    successes += 1;
                } else {
                    losses.fail(camera, IcgnFailure::NoSubset);
                    failures += 1;
                }
            }
            if failures > 0 && successes > 0 {
                losses.partial_cameras += 1;
            }
            *slot = Slot::Dead;
            (
                Some(IcgnOutcome {
                    pos: vec![None; num_cameras],
                    zncc: vec![None; num_cameras],
                    ok: false,
                }),
                losses,
            )
        }
        Slot::Active(cams) => {
            let num_cameras = cams.len();
            losses.by_camera = vec![(0, 0); num_cameras];
            let mut positions: Vec<Option<Point2<f64>>> = vec![None; num_cameras];
            let mut zncc: Vec<Option<f32>> = vec![None; num_cameras];
            let mut failed_cameras = 0usize;
            for camera in 0..num_cameras {
                if cams[camera].is_none() {
                    // Камера закрыта навсегда — не воскрешаем.
                    continue;
                }
                losses.measurements += 1;
                losses.by_camera[camera].0 += 1;
                let mut failed_here = false;
                if let Some(cam_state) = cams[camera].as_mut() {
                    if let (Some(prev), Some(cur)) =
                        (prev_imgs.get(camera), curr_imgs.get(camera))
                    {
                        let (result, updated) = cam_state.measure_step(
                            sample_idx as usize,
                            prev,
                            cur,
                            params,
                            scratch,
                        );
                        if updated {
                            losses.reference_updates += 1;
                        }
                        match result {
                            Ok(fit) => {
                                positions[camera] =
                                    Some(Point2::new(cam_state.pos[0], cam_state.pos[1]));
                                zncc[camera] = Some(fit.zncc as f32);
                            }
                            Err(failure) => {
                                losses.fail(camera, failure);
                                failed_here = true;
                            }
                        }
                    } else {
                        losses.fail(camera, IcgnFailure::NoSubset);
                        failed_here = true;
                    }
                }
                if failed_here {
                    cams[camera] = None;
                    failed_cameras += 1;
                }
            }
            let surviving = cams.iter().filter(|cam| cam.is_some()).count();
            if failed_cameras > 0 && surviving > 0 {
                losses.partial_cameras += 1;
            }
            let ok = surviving >= 2;
            if !ok {
                *slot = Slot::Dead;
            }
            (
                Some(IcgnOutcome {
                    pos: positions,
                    zncc,
                    ok,
                }),
                losses,
            )
        }
    }
}

/// Грубый перебор целых сдвигов вокруг `prior` с защитой от неоднозначного пика.
///
/// Нужен там, где смещение больше радиуса сходимости IC-GN. На периодической
/// текстуре у корреляции несколько почти равных пиков; без `min_peak_margin`
/// перебор молча перескакивает на соседний период.
pub fn integer_search_checked(
    sub: &Subset,
    img: &DicImage,
    prior: &Warp,
    radius: i32,
    min_peak_margin: f64,
    scratch: &mut Vec<f64>,
) -> Result<Warp, IcgnFailure> {
    if radius <= 0 {
        return Err(IcgnFailure::NoConvergence);
    }
    let side = (2 * sub.radius + 1) as usize;
    let n = side * side;
    if scratch.capacity() < n {
        scratch.reserve(n);
    }
    let cap = ((2 * radius + 1) * (2 * radius + 1)) as usize;
    let mut candidates: Vec<(i32, i32, f64)> = Vec::with_capacity(cap);
    for ty in -radius..=radius {
        'shift: for tx in -radius..=radius {
            let mut m = *prior;
            m[(0, 2)] += tx as f64;
            m[(1, 2)] += ty as f64;
            scratch.clear();
            for dy in -sub.radius..=sub.radius {
                let dyf = dy as f64;
                for dx in -sub.radius..=sub.radius {
                    let dxf = dx as f64;
                    let x = sub.center[0] + m[(0, 0)] * dxf + m[(0, 1)] * dyf + m[(0, 2)];
                    let y = sub.center[1] + m[(1, 0)] * dxf + m[(1, 1)] * dyf + m[(1, 2)];
                    match img.bilinear(x, y) {
                        Some(v) => scratch.push(v),
                        None => continue 'shift,
                    }
                }
            }
            let mean = scratch.iter().sum::<f64>() / n as f64;
            let norm = scratch
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f64>()
                .sqrt();
            if norm < 1e-6 {
                continue;
            }
            let dot: f64 = sub
                .centered
                .iter()
                .zip(scratch.iter())
                .map(|(&f, &g)| f as f64 * (g - mean))
                .sum();
            let score = dot / (sub.norm * norm);
            candidates.push((tx, ty, score));
        }
    }
    if candidates.is_empty() {
        return Err(IcgnFailure::OutOfBounds);
    }
    let &(best_tx, best_ty, best_score) = candidates
        .iter()
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .expect("список кандидатов проверен на пустоту");
    if min_peak_margin > 0.0 {
        let second_score = candidates
            .iter()
            .filter(|&&(tx, ty, _)| {
                (tx - best_tx).abs() > 2 || (ty - best_ty).abs() > 2
            })
            .map(|&(_, _, score)| score)
            .fold(f64::NEG_INFINITY, f64::max);
        if second_score.is_finite() && best_score - second_score < min_peak_margin {
            return Err(IcgnFailure::AmbiguousPeak);
        }
    }
    let mut m = *prior;
    m[(0, 2)] += best_tx as f64;
    m[(1, 2)] += best_ty as f64;
    Ok(m)
}

/// Грубый перебор целых сдвигов вокруг `prior` (деформация берётся из него же).
/// Нужен там, где смещение больше радиуса сходимости IC-GN.
pub fn integer_search(sub: &Subset, img: &DicImage, prior: &Warp, radius: i32) -> Option<Warp> {
    let side = (2 * sub.radius + 1) as usize;
    let mut scratch = Vec::with_capacity(side * side);
    integer_search_checked(sub, img, prior, radius, 0.0, &mut scratch).ok()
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

    #[test]
    fn integer_search_checked_rejects_periodic_ambiguous_texture() {
        // Периодическая решётка с периодом 6 px по обеим осям: у корреляции
        // несколько равных пиков, и перебор обязан отказаться выбирать один.
        let table = [
            [0, 7, 3, 9, 1, 5],
            [4, 2, 8, 0, 6, 10],
            [9, 5, 1, 7, 3, 0],
            [2, 8, 4, 10, 5, 1],
            [6, 0, 9, 3, 8, 4],
            [1, 10, 5, 2, 7, 9],
        ];
        let pattern = |x: usize, y: usize| -> f32 {
            30.0 + table[y % 6][x % 6] as f32 * 18.0
        };
        let size = 120usize;
        let periodic = DicImage::from_fn(size, size, pattern);
        let sub = Subset::new(&periodic, [60.0, 60.0], 10)
            .expect("периодическое окно с текстурой");
        let mut scratch = Vec::new();
        let err = integer_search_checked(
            &sub,
            &periodic,
            &Matrix3::identity(),
            10,
            0.05,
            &mut scratch,
        )
        .expect_err("периодическая текстура неоднозначна");
        assert_eq!(err, IcgnFailure::AmbiguousPeak);

        // На уникальной крапинке пик один: перебор находит сдвиг (7.4, -5.2).
        let spots = speckle(400, size as f64, 7);
        let reference =
            DicImage::from_fn(size, size, |x, y| render(&spots, x as f64, y as f64));
        let target = DicImage::from_fn(size, size, |x, y| {
            render(&spots, x as f64 - 7.4, y as f64 + 5.2)
        });
        let sub = Subset::new(&reference, [60.0, 60.0], 10).expect("окно с текстурой");
        let coarse = integer_search_checked(
            &sub,
            &target,
            &Matrix3::identity(),
            10,
            0.05,
            &mut scratch,
        )
        .expect("уникальный пик");
        let fit = solve(&sub, &target, &coarse, 50).expect("сходимость");
        let pos = sub.position(&fit.warp);
        assert!(
            (pos[0] - 67.4).abs() < 0.05 && (pos[1] - 54.8).abs() < 0.05,
            "{pos:?}"
        );
    }

    #[test]
    fn icgn_tracker_tracks_affine_pair_and_kills_on_single_camera_failure() {
        let size = 200usize;
        let c = 100.0;
        let (angle, scale) = (2.5f64.to_radians(), 1.015);
        let lin = Matrix3::new(
            scale * angle.cos(),
            -scale * angle.sin(),
            0.0,
            scale * angle.sin(),
            scale * angle.cos(),
            0.0,
            0.0,
            0.0,
            1.0,
        );
        let shift = (1.2, -0.8);
        let inv = lin.try_inverse().unwrap();
        let spots0 = speckle(1100, size as f64, 11);
        let spots1 = speckle(1100, size as f64, 23);
        let flat_center = (150.0, 150.0);
        let is_flat = |x: f64, y: f64| -> bool {
            (x - flat_center.0).abs() < 16.0 && (y - flat_center.1).abs() < 16.0
        };
        let affine = |spots: &[(f64, f64, f64)], x: usize, y: usize| -> f32 {
            let (dx, dy) = (x as f64 - c - shift.0, y as f64 - c - shift.1);
            let rx = c + inv[(0, 0)] * dx + inv[(0, 1)] * dy;
            let ry = c + inv[(1, 0)] * dx + inv[(1, 1)] * dy;
            render(spots, rx, ry)
        };
        // Камера 0 видит обе точки; в камере 1 у второй точки плоское пятно
        // (окклюзия), поэтому её опорное окно построить нельзя.
        let cam0_ref =
            DicImage::from_fn(size, size, |x, y| render(&spots0, x as f64, y as f64));
        let cam1_ref = DicImage::from_fn(size, size, |x, y| {
            if is_flat(x as f64, y as f64) {
                100.0
            } else {
                render(&spots1, x as f64, y as f64)
            }
        });
        let cam0_cur = DicImage::from_fn(size, size, |x, y| affine(&spots0, x, y));
        let cam1_cur = DicImage::from_fn(size, size, |x, y| {
            if is_flat(x as f64, y as f64) {
                100.0
            } else {
                affine(&spots1, x, y)
            }
        });
        let first = [cam0_ref, cam1_ref];
        let second = [cam0_cur, cam1_cur];
        let first_refs: [&DicImage; 2] = [&first[0], &first[1]];
        let second_refs: [&DicImage; 2] = [&second[0], &second[1]];
        let valid_pos = Some(Point2::new(c, c));
        let dead_pos = Some(Point2::new(flat_center.0, flat_center.1));
        let seeds = vec![
            vec![valid_pos, valid_pos],
            vec![dead_pos, dead_pos],
        ];
        let params = IcgnParams::default();
        let mut tracker = IcgnTracker::new(&first_refs, &seeds, &params);

        let (outcomes, losses) =
            tracker.step(1, &first_refs, &second_refs, &params);
        let valid = outcomes[0].as_ref().expect("валидный трек измерен");
        assert!(valid.ok, "валидный трек должен выжить");
        let truth = [c + shift.0, c + shift.1];
        for camera in 0..2 {
            let p = valid.pos[camera].expect("камера измерена");
            let err = ((p.x - truth[0]).powi(2) + (p.y - truth[1]).powi(2)).sqrt();
            assert!(err < 0.05, "камера {camera}: ошибка позиции {err} px");
            let zncc = valid.zncc[camera].expect("zncc измерен");
            assert!(
                zncc > 0.95,
                "камера {camera}: zncc {}",
                zncc
            );
        }
        let failed = outcomes[1].as_ref().expect("отказ второго трека зафиксирован");
        assert!(!failed.ok, "второй трек должен закрыться");
        assert_eq!(losses.partial_cameras, 1);
        assert_eq!(losses.no_subset, 1);
        assert_eq!(losses.by_camera[1].1, 1);
        assert_eq!(losses.measurements, 4);

        // Слот закрыт навсегда: следующий шаг его уже не считает и не воскрешает.
        let (next_outcomes, next_losses) =
            tracker.step(2, &second_refs, &second_refs, &params);
        assert!(
            next_outcomes[1].is_none(),
            "мёртвый слот не должен пересчитываться"
        );
        assert_eq!(next_losses.measurements, 2);
        assert_eq!(next_losses.no_subset, 0);
        assert_eq!(next_losses.partial_cameras, 0);
        let valid_next = next_outcomes[0].as_ref().expect("валидный трек измерен и на втором шаге");
        assert!(valid_next.ok);

        // kill закрывает слот навсегда: следующий шаг его уже не измеряет.
        tracker.kill(0);
        let (after_kill, after_kill_losses) =
            tracker.step(3, &second_refs, &second_refs, &params);
        assert!(
            after_kill[0].is_none(),
            "убитый слот не должен измеряться"
        );
        assert_eq!(after_kill_losses.measurements, 0);
    }

    #[test]
    fn three_camera_icgn_closes_lost_camera_forever_and_dies_below_two() {
        let size = 200usize;
        let c = 100.0;
        let (angle, scale) = (2.5f64.to_radians(), 1.015);
        let lin = Matrix3::new(
            scale * angle.cos(),
            -scale * angle.sin(),
            0.0,
            scale * angle.sin(),
            scale * angle.cos(),
            0.0,
            0.0,
            0.0,
            1.0,
        );
        let shift = (1.2, -0.8);
        let inv = lin.try_inverse().unwrap();
        let spots = [
            speckle(1100, size as f64, 11),
            speckle(1100, size as f64, 23),
            speckle(1100, size as f64, 37),
        ];
        let affine = |spots: &[(f64, f64, f64)], x: usize, y: usize| -> f32 {
            let (dx, dy) = (x as f64 - c - shift.0, y as f64 - c - shift.1);
            let rx = c + inv[(0, 0)] * dx + inv[(0, 1)] * dy;
            let ry = c + inv[(1, 0)] * dx + inv[(1, 1)] * dy;
            render(spots, rx, ry)
        };
        let refs: Vec<DicImage> = spots
            .iter()
            .map(|s| DicImage::from_fn(size, size, |x, y| render(s, x as f64, y as f64)))
            .collect();
        let cur: Vec<DicImage> = spots
            .iter()
            .map(|s| DicImage::from_fn(size, size, |x, y| affine(s, x, y)))
            .collect();
        let flat = DicImage::from_fn(size, size, |_, _| 100.0);
        let first_refs: Vec<&DicImage> = refs.iter().collect();
        let cur_refs: Vec<&DicImage> = cur.iter().collect();
        let seeds = vec![vec![Some(Point2::new(c, c)); 3]];
        let params = IcgnParams::default();
        let mut tracker = IcgnTracker::new(&first_refs, &seeds, &params);

        // Шаг 1: все три камеры видят точку.
        let (outcomes, _) = tracker.step(1, &first_refs, &cur_refs, &params);
        let first = outcomes[0].as_ref().expect("трек измерен");
        assert!(first.ok);
        for camera in 0..3 {
            assert!(first.pos[camera].is_some(), "камера {camera}");
            assert!(first.zncc[camera].is_some(), "zncc камеры {camera}");
        }

        // Шаг 2: камера 2 проваливается (плоский кадр), трек жив на (0, 1).
        let step2_curr: Vec<&DicImage> = vec![&cur[0], &cur[1], &flat];
        let (outcomes, losses2) = tracker.step(2, &cur_refs, &step2_curr, &params);
        let second = outcomes[0].as_ref().expect("трек измерен");
        assert!(second.ok, "трек должен выжить на двух камерах");
        assert!(second.pos[0].is_some());
        assert!(second.pos[1].is_some());
        assert_eq!(second.pos[2], None);
        assert_eq!(second.zncc[2], None);
        assert_eq!(losses2.by_camera.len(), 3);
        assert_eq!(losses2.by_camera[2].1, 1);
        assert_eq!(losses2.partial_cameras, 1);

        // Шаг 3: изображение камеры 2 восстановлено, но она не воскресает.
        let (outcomes, losses3) = tracker.step(3, &step2_curr, &cur_refs, &params);
        let third = outcomes[0].as_ref().expect("трек измерен");
        assert!(third.ok);
        assert_eq!(third.pos[2], None);
        assert_eq!(third.zncc[2], None);
        assert_eq!(losses3.measurements, 2, "камера 2 больше не измеряется");
        assert_eq!(losses3.by_camera[2].0, 0);
        assert_eq!(losses3.partial_cameras, 0);

        // Шаг 4: провал камеры 1 — остаётся одна камера, трек мёртв.
        let step4_curr: Vec<&DicImage> = vec![&cur[0], &flat, &cur[2]];
        let (outcomes, losses4) = tracker.step(4, &cur_refs, &step4_curr, &params);
        let fourth = outcomes[0].as_ref().expect("отказ трека зафиксирован");
        assert!(!fourth.ok);
        assert!(fourth.pos[0].is_some());
        assert_eq!(fourth.pos[1], None);
        assert_eq!(fourth.pos[2], None);
        assert_eq!(losses4.partial_cameras, 1);

        // Мёртвый слот на следующем шаге не измеряется.
        let (next_outcomes, next_losses) = tracker.step(5, &cur_refs, &cur_refs, &params);
        assert!(next_outcomes[0].is_none());
        assert_eq!(next_losses.measurements, 0);
    }
}
