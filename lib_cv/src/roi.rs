//! Область интереса (ROI) для реконструкции: полигональное представление,
//! растровый холст для рисования кистью и конвертация между ними.
//!
//! Пользователь рисует кистью/ластиком на растровом холсте в координатах
//! камеры 0, прокручивая видео и накапливая область, где находится объект.
//! В YAML-конфиг сохраняется компактное полигональное представление
//! (`RoiRegion`), полученное трассировкой границ маски и упрощением
//! Дугласа-Пекера; при повторном открытии оно растеризуется обратно на холст.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

fn default_simplify_epsilon_px() -> f32 {
    3.0
}

/// Один полигон области интереса (внешний контур + опциональные вырезы-дырки)
/// в пиксельных координатах камеры 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoiPolygon {
    pub outer: Vec<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub holes: Vec<Vec<[f32; 2]>>,
}

impl RoiPolygon {
    /// Проверяет, попадает ли точка `(x, y)` внутрь полигона (внутри `outer`
    /// и вне всех `holes`).
    pub fn contains(&self, x: f32, y: f32) -> bool {
        if !point_in_ring(x, y, &self.outer) {
            return false;
        }
        !self.holes.iter().any(|hole| point_in_ring(x, y, hole))
    }

    /// Общее число вершин во внешнем контуре и во всех вырезах.
    pub fn vertex_count(&self) -> usize {
        self.outer.len() + self.holes.iter().map(Vec::len).sum::<usize>()
    }
}

/// Область интереса в пиксельных координатах камеры 0.
///
/// Пустой список `polygons` означает, что ROI не задан (разрешён весь кадр).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoiRegion {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub polygons: Vec<RoiPolygon>,
    #[serde(default = "default_simplify_epsilon_px")]
    pub simplify_epsilon_px: f32,
}

impl Default for RoiRegion {
    fn default() -> Self {
        Self {
            polygons: Vec::new(),
            simplify_epsilon_px: default_simplify_epsilon_px(),
        }
    }
}

impl RoiRegion {
    /// Задана ли хоть одна полигональная область.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Попадает ли точка внутрь заданной области (для пустого ROI возвращает `false`).
    pub fn contains(&self, x: f32, y: f32) -> bool {
        self.polygons.iter().any(|poly| poly.contains(x, y))
    }

    /// Разрешена ли точка: если ROI пуст, разрешён весь кадр; иначе `contains`.
    pub fn allows(&self, x: f32, y: f32) -> bool {
        self.is_empty() || self.contains(x, y)
    }

    /// Суммарное число вершин во всех полигонах.
    pub fn total_vertices(&self) -> usize {
        self.polygons.iter().map(RoiPolygon::vertex_count).sum()
    }

    /// Суммарное число вырезов (дырок).
    pub fn total_holes(&self) -> usize {
        self.polygons.iter().map(|p| p.holes.len()).sum()
    }

    /// Ограничивающий прямоугольник `[min_x, min_y, max_x, max_y]`.
    pub fn bbox(&self) -> Option<[f32; 4]> {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for poly in &self.polygons {
            for &[x, y] in &poly.outer {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        if min_x.is_finite() {
            Some([min_x, min_y, max_x, max_y])
        } else {
            None
        }
    }

    /// Проверка корректности структуры ROI перед сохранением или запуском.
    pub fn validate(&self) -> Result<(), String> {
        if !self.simplify_epsilon_px.is_finite() || self.simplify_epsilon_px < 0.0 {
            return Err("roi.simplify_epsilon_px должен быть неотрицательным числом".to_owned());
        }
        for (i, poly) in self.polygons.iter().enumerate() {
            if poly.outer.len() < 3 {
                return Err(format!(
                    "ROI полигон {i}: внешний контур должен содержать минимум 3 вершины"
                ));
            }
            for &[x, y] in &poly.outer {
                if !x.is_finite() || !y.is_finite() {
                    return Err(format!("ROI полигон {i}: некорректная координата вершины"));
                }
            }
            for (j, hole) in poly.holes.iter().enumerate() {
                if hole.len() < 3 {
                    return Err(format!(
                        "ROI полигон {i}, вырез {j}: контур должен содержать минимум 3 вершины"
                    ));
                }
                for &[x, y] in hole {
                    if !x.is_finite() || !y.is_finite() {
                        return Err(format!(
                            "ROI полигон {i}, вырез {j}: некорректная координата вершины"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Растровый холст бинарной маски (`0` или `1`) для интерактивного рисования кистью.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoiCanvas {
    width: u32,
    height: u32,
    mask: Vec<u8>,
}

impl RoiCanvas {
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            mask: vec![0u8; len],
        }
    }

    /// Создаёт холст из готового буфера маски (нормализуя значения к `0` / `1`).
    pub fn from_mask_bytes(width: u32, height: u32, raw: &[u8]) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        let mut mask = vec![0u8; len];
        for (dst, &src) in mask.iter_mut().zip(raw.iter()) {
            *dst = u8::from(src != 0);
        }
        Self {
            width,
            height,
            mask,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn mask(&self) -> &[u8] {
        &self.mask
    }

    pub fn clear(&mut self) {
        self.mask.fill(0);
    }

    pub fn fill_all(&mut self) {
        self.mask.fill(1);
    }

    pub fn is_empty(&self) -> bool {
        !self.mask.iter().any(|&v| v != 0)
    }

    pub fn filled_pixels(&self) -> usize {
        self.mask.iter().filter(|&&v| v != 0).count()
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        self.mask[y as usize * self.width as usize + x as usize] != 0
    }

    /// Закрасить (`add = true`) или стереть (`add = false`) круг радиусом `radius` px.
    pub fn paint_circle(&mut self, cx: f32, cy: f32, radius: f32, add: bool) {
        if self.width == 0 || self.height == 0 || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let val = u8::from(add);
        let r2 = radius * radius;
        let x0 = ((cx - radius).floor().max(0.0) as u32).min(self.width);
        let x1 = ((cx + radius).ceil().max(0.0) as u32).min(self.width);
        let y0 = ((cy - radius).floor().max(0.0) as u32).min(self.height);
        let y1 = ((cy + radius).ceil().max(0.0) as u32).min(self.height);
        let w = self.width as usize;

        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let dy = py - cy;
            let dy2 = dy * dy;
            if dy2 > r2 {
                continue;
            }
            let row = y as usize * w;
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let dx = px - cx;
                if dx * dx + dy2 <= r2 {
                    self.mask[row + x as usize] = val;
                }
            }
        }
    }

    /// Плавный штрих-капсула между двумя точками `(x0, y0)` и `(x1, y1)`.
    pub fn paint_stroke(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, radius: f32, add: bool) {
        if self.width == 0 || self.height == 0 || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let vx = x1 - x0;
        let vy = y1 - y0;
        let seg_len2 = vx * vx + vy * vy;
        if seg_len2 < 1e-6 {
            self.paint_circle(x0, y0, radius, add);
            return;
        }
        let val = u8::from(add);
        let r2 = radius * radius;
        let min_x = (x0.min(x1) - radius).floor().max(0.0) as u32;
        let max_x = ((x0.max(x1) + radius).ceil().max(0.0) as u32).min(self.width);
        let min_y = (y0.min(y1) - radius).floor().max(0.0) as u32;
        let max_y = ((y0.max(y1) + radius).ceil().max(0.0) as u32).min(self.height);
        let w = self.width as usize;

        for y in min_y..max_y {
            let py = y as f32 + 0.5;
            let row = y as usize * w;
            for x in min_x..max_x {
                let px = x as f32 + 0.5;
                let t = (((px - x0) * vx + (py - y0) * vy) / seg_len2).clamp(0.0, 1.0);
                let proj_x = x0 + t * vx;
                let proj_y = y0 + t * vy;
                let dx = px - proj_x;
                let dy = py - proj_y;
                if dx * dx + dy * dy <= r2 {
                    self.mask[row + x as usize] = val;
                }
            }
        }
    }

    /// Растеризовать полигональную область обратно на растровый холст `width x height`.
    pub fn from_region(width: u32, height: u32, region: &RoiRegion) -> Self {
        let mut canvas = Self::new(width, height);
        if width == 0 || height == 0 || region.is_empty() {
            return canvas;
        }
        let w = width as usize;
        let mut xs_outer: Vec<f32> = Vec::new();
        let mut xs_hole: Vec<f32> = Vec::new();
        let mut row_poly = vec![0u8; w];

        for poly in &region.polygons {
            if poly.outer.len() < 3 {
                continue;
            }
            let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
            for &[_, y] in &poly.outer {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            let y0 = (min_y.floor().max(0.0) as u32).min(height);
            let y1 = (max_y.ceil().max(0.0) as u32).min(height);

            for y in y0..y1 {
                let scan_y = y as f32 + 0.5;
                xs_outer.clear();
                collect_scanline_intersections(&poly.outer, scan_y, &mut xs_outer);
                if xs_outer.len() < 2 {
                    continue;
                }
                xs_outer.sort_by(f32::total_cmp);
                row_poly.fill(0);

                // Сначала строим строку текущего полигона с учётом его дырок,
                // затем объединяем (OR) с общим холстом: так дырка одного полигона
                // не стирает другой перекрывающийся полигон.
                for pair in xs_outer.as_chunks::<2>().0 {
                    let x_start = ((pair[0] - 0.5).ceil().max(0.0) as u32).min(width);
                    let x_end = ((pair[1] - 0.5).ceil().max(0.0) as u32).min(width);
                    for x in x_start..x_end {
                        row_poly[x as usize] = 1;
                    }
                }
                for hole in &poly.holes {
                    if hole.len() < 3 {
                        continue;
                    }
                    xs_hole.clear();
                    collect_scanline_intersections(hole, scan_y, &mut xs_hole);
                    if xs_hole.len() < 2 {
                        continue;
                    }
                    xs_hole.sort_by(f32::total_cmp);
                    for pair in xs_hole.as_chunks::<2>().0 {
                        let x_start = ((pair[0] - 0.5).ceil().max(0.0) as u32).min(width);
                        let x_end = ((pair[1] - 0.5).ceil().max(0.0) as u32).min(width);
                        for x in x_start..x_end {
                            row_poly[x as usize] = 0;
                        }
                    }
                }

                let row = y as usize * w;
                for (x, &cell) in row_poly.iter().enumerate() {
                    if cell != 0 {
                        canvas.mask[row + x] = 1;
                    }
                }
            }
        }
        canvas
    }

    /// Извлечь упрощённые полигоны (внешние контуры + дырки) из растровой маски.
    pub fn to_region(&self, epsilon_px: f32) -> RoiRegion {
        let eps = if epsilon_px.is_finite() && epsilon_px >= 0.0 {
            epsilon_px
        } else {
            default_simplify_epsilon_px()
        };
        if self.width == 0 || self.height == 0 || self.is_empty() {
            return RoiRegion {
                polygons: Vec::new(),
                simplify_epsilon_px: eps,
            };
        }

        let cycles = extract_boundary_cycles(self.width, self.height, &self.mask);

        struct OuterCandidate {
            ring: Vec<[f32; 2]>,
            area: f64,
            holes: Vec<Vec<[f32; 2]>>,
        }
        struct HoleCandidate {
            ring: Vec<[f32; 2]>,
            probe: [f32; 2],
        }

        let mut outers: Vec<OuterCandidate> = Vec::new();
        let mut holes: Vec<HoleCandidate> = Vec::new();

        for raw_cycle in cycles {
            let area_raw = signed_area_2(&raw_cycle);
            if area_raw.abs() < 1e-6 {
                continue;
            }
            // Внутренняя точка пустого пикселя для дырки (по первому исходному ребру
            // на пиксельной сетке: гарантированно лежит внутри родительского контура).
            let hole_probe = if area_raw < 0.0 && raw_cycle.len() >= 2 {
                let a = raw_cycle[0];
                let b = raw_cycle[1];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                [
                    0.5 * (a[0] + b[0]) + 0.5 * dy,
                    0.5 * (a[1] + b[1]) - 0.5 * dx,
                ]
            } else {
                [0.0, 0.0]
            };

            let reduced = remove_collinear_points(&raw_cycle);
            let mut simplified = simplify_closed_ring(&reduced, eps);
            if (simplified.len() < 3 || signed_area_2(&simplified).abs() < 1.0)
                && reduced.len() >= 3
                && signed_area_2(&reduced).abs() >= 1.0
            {
                // Не даём большому epsilon молча схлопнуть валидный внешний контур или дырку.
                simplified = reduced;
            }
            if simplified.len() < 3 {
                continue;
            }
            let area = signed_area_2(&simplified);
            if area.abs() < 1.0 {
                continue;
            }
            if area_raw > 0.0 {
                outers.push(OuterCandidate {
                    ring: simplified,
                    area: area.abs(),
                    holes: Vec::new(),
                });
            } else {
                holes.push(HoleCandidate {
                    ring: simplified,
                    probe: hole_probe,
                });
            }
        }

        // Сортируем внешние контуры по убыванию площади (самый крупный — первым).
        outers.sort_by(|a, b| b.area.total_cmp(&a.area));

        // Каждую дырку привязываем к самому маленькому внешнему контуру, содержащему её.
        for hole in holes {
            let mut best_parent: Option<(usize, f64)> = None;
            for (idx, outer) in outers.iter().enumerate() {
                if point_in_ring(hole.probe[0], hole.probe[1], &outer.ring) {
                    match best_parent {
                        Some((_, best_area)) if outer.area >= best_area => {}
                        _ => best_parent = Some((idx, outer.area)),
                    }
                }
            }
            if let Some((parent_idx, _)) = best_parent {
                outers[parent_idx].holes.push(hole.ring);
            }
        }

        RoiRegion {
            polygons: outers
                .into_iter()
                .map(|c| RoiPolygon {
                    outer: c.ring,
                    holes: c.holes,
                })
                .collect(),
            simplify_epsilon_px: eps,
        }
    }
}

/// Проверка «точка в простом кольце» методом луча (even-odd).
pub fn point_in_ring(x: f32, y: f32, ring: &[[f32; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = ring[i];
        let [xj, yj] = ring[j];
        let intersects = ((yi > y) != (yj > y))
            && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn collect_scanline_intersections(ring: &[[f32; 2]], scan_y: f32, out: &mut Vec<f32>) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = ring[i];
        let [xj, yj] = ring[j];
        if (yi > scan_y) != (yj > scan_y) {
            let x = (xj - xi) * (scan_y - yi) / (yj - yi) + xi;
            out.push(x);
        }
        j = i;
    }
}

/// Извлекает простые несамопересекающиеся циклы границ бинарной маски по рёбрам
/// пиксельной сетки. В экранной СК (`y` вниз) внешние контуры имеют `signed_area_2 > 0`,
/// а внутренние дырки `signed_area_2 < 0`.
fn extract_boundary_cycles(width: u32, height: u32, mask: &[u8]) -> Vec<Vec<[f32; 2]>> {
    #[derive(Clone, Copy)]
    struct OutEdges {
        targets: [(u32, u32); 2],
        used: [bool; 2],
        len: u8,
    }

    impl OutEdges {
        fn push(&mut self, target: (u32, u32)) {
            let idx = self.len as usize;
            debug_assert!(idx < 2, "из узла пиксельной сетки исходит не больше 2 рёбер");
            self.targets[idx] = target;
            self.used[idx] = false;
            self.len += 1;
        }
    }

    let w = width as usize;
    let is_on = |x: u32, y: u32| -> bool { mask[y as usize * w + x as usize] != 0 };

    let mut graph: HashMap<(u32, u32), OutEdges> = HashMap::new();
    let mut add_edge = |from: (u32, u32), to: (u32, u32)| {
        graph
            .entry(from)
            .or_insert(OutEdges {
                targets: [(0, 0); 2],
                used: [false; 2],
                len: 0,
            })
            .push(to);
    };

    for y in 0..height {
        for x in 0..width {
            if !is_on(x, y) {
                continue;
            }
            if y == 0 || !is_on(x, y - 1) {
                add_edge((x, y), (x + 1, y));
            }
            if x + 1 == width || !is_on(x + 1, y) {
                add_edge((x + 1, y), (x + 1, y + 1));
            }
            if y + 1 == height || !is_on(x, y + 1) {
                add_edge((x + 1, y + 1), (x, y + 1));
            }
            if x == 0 || !is_on(x - 1, y) {
                add_edge((x, y + 1), (x, y));
            }
        }
    }

    // Детерминированный порядок: сначала вершины степени 1 (не стыки), чтобы
    // никакой цикл не стартовал в шахматном стыке 2x2.
    let mut nodes: Vec<(u32, u32)> = graph.keys().copied().collect();
    nodes.sort_unstable_by_key(|node| (graph[node].len, *node));

    let mut cycles: Vec<Vec<[f32; 2]>> = Vec::new();

    for start in nodes {
        loop {
            let first_next = {
                let entry = graph.get_mut(&start).expect("узел из ключей графа");
                let mut picked = None;
                for slot in 0..entry.len as usize {
                    if !entry.used[slot] {
                        entry.used[slot] = true;
                        picked = Some(entry.targets[slot]);
                        break;
                    }
                }
                picked
            };
            let Some(first_next) = first_next else {
                break;
            };

            let mut cycle: Vec<[f32; 2]> = Vec::new();
            let mut node_pos: HashMap<(u32, u32), usize> = HashMap::new();
            node_pos.insert(start, 0);
            cycle.push([start.0 as f32, start.1 as f32]);
            let mut prev = start;
            let mut curr = first_next;

            while curr != start {
                // При связном шахматном стыке 2x2 обход может повторно зайти в вершину
                // текущего пути — сразу отрезаем строго простой подцикл без самокасания.
                if let Some(&pos) = node_pos.get(&curr) {
                    let sub: Vec<[f32; 2]> = cycle.drain(pos..).collect();
                    for pt in &sub {
                        node_pos.remove(&(pt[0] as u32, pt[1] as u32));
                    }
                    if sub.len() >= 3 {
                        cycles.push(sub);
                    }
                }
                node_pos.insert(curr, cycle.len());
                cycle.push([curr.0 as f32, curr.1 as f32]);
                let dx = curr.0 as i64 - prev.0 as i64;
                let dy = curr.1 as i64 - prev.1 as i64;
                // В экранных координатах (x вправо, y вниз) поворот направо на 90°: (dx, dy) -> (-dy, dx).
                // При шахматном стыке 2x2 выбор правого поворота гарантирует простые
                // несамопересекающиеся циклы без восьмёрок.
                let right_target = (
                    (curr.0 as i64 - dy) as u32,
                    (curr.1 as i64 + dx) as u32,
                );

                let next = {
                    let Some(entry) = graph.get_mut(&curr) else {
                        break;
                    };
                    let mut chosen: Option<usize> = None;
                    for slot in 0..entry.len as usize {
                        if !entry.used[slot] && entry.targets[slot] == right_target {
                            chosen = Some(slot);
                            break;
                        }
                    }
                    if chosen.is_none() {
                        for slot in 0..entry.len as usize {
                            if !entry.used[slot] {
                                chosen = Some(slot);
                                break;
                            }
                        }
                    }
                    match chosen {
                        Some(slot) => {
                            entry.used[slot] = true;
                            Some(entry.targets[slot])
                        }
                        None => None,
                    }
                };

                let Some(next) = next else {
                    break;
                };
                prev = curr;
                curr = next;
            }

            if cycle.len() >= 3 {
                cycles.push(cycle);
            }
        }
    }

    cycles
}

/// Удвоенная знаковая площадь замкнутого кольца (формула шнурка).
fn signed_area_2(ring: &[[f32; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let [x0, y0] = ring[i];
        let [x1, y1] = ring[(i + 1) % n];
        sum += x0 as f64 * y1 as f64 - x1 as f64 * y0 as f64;
    }
    sum
}

/// Удаляет промежуточные коллинеарные вершины замкнутого кольца.
fn remove_collinear_points(ring: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let n = ring.len();
    if n <= 3 {
        return ring.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = ring[(i + n - 1) % n];
        let curr = ring[i];
        let next = ring[(i + 1) % n];
        let cross = (curr[0] - prev[0]) * (next[1] - curr[1])
            - (curr[1] - prev[1]) * (next[0] - curr[0]);
        if cross.abs() > 1e-5 {
            out.push(curr);
        }
    }
    out
}

/// Упрощение замкнутого полигона алгоритмом Дугласа-Пекера.
fn simplify_closed_ring(ring: &[[f32; 2]], epsilon: f32) -> Vec<[f32; 2]> {
    let n = ring.len();
    if n <= 3 || epsilon <= 0.0 {
        return ring.to_vec();
    }

    // Разрезаем кольцо по двум максимально удалённым вершинам: крайняя левая
    // и самая дальняя от неё — так упрощение не зависит от произвольной точки старта.
    let mut idx_a = 0usize;
    for i in 1..n {
        if ring[i][0] < ring[idx_a][0]
            || (ring[i][0] == ring[idx_a][0] && ring[i][1] < ring[idx_a][1])
        {
            idx_a = i;
        }
    }
    let mut idx_b = idx_a;
    let mut max_d2 = -1.0f32;
    for i in 0..n {
        let dx = ring[i][0] - ring[idx_a][0];
        let dy = ring[i][1] - ring[idx_a][1];
        let d2 = dx * dx + dy * dy;
        if d2 > max_d2 {
            max_d2 = d2;
            idx_b = i;
        }
    }
    if idx_a == idx_b {
        return ring.to_vec();
    }

    // Две открытые дуги: idx_a -> ... -> idx_b и idx_b -> ... -> idx_a.
    let mut arc1 = Vec::new();
    let mut k = idx_a;
    loop {
        arc1.push(ring[k]);
        if k == idx_b {
            break;
        }
        k = (k + 1) % n;
    }
    let mut arc2 = Vec::new();
    k = idx_b;
    loop {
        arc2.push(ring[k]);
        if k == idx_a {
            break;
        }
        k = (k + 1) % n;
    }

    let s1 = douglas_peucker_open(&arc1, epsilon);
    let s2 = douglas_peucker_open(&arc2, epsilon);

    let mut combined = Vec::with_capacity(s1.len() + s2.len());
    // s1: [a, ..., b], s2: [b, ..., a] -> склеиваем без повторения концов.
    if s1.len() > 1 {
        combined.extend_from_slice(&s1[..s1.len() - 1]);
    }
    if s2.len() > 1 {
        combined.extend_from_slice(&s2[..s2.len() - 1]);
    }

    // Проверяем, не оказались ли опорные точки разреза избыточными на стыке.
    if combined.len() > 3 {
        let mut pruned = Vec::with_capacity(combined.len());
        let m = combined.len();
        for i in 0..m {
            let prev = combined[(i + m - 1) % m];
            let curr = combined[i];
            let next = combined[(i + 1) % m];
            if point_to_segment_dist(curr, prev, next) > epsilon * 0.5 || m <= 3 {
                pruned.push(curr);
            }
        }
        if pruned.len() >= 3 {
            return pruned;
        }
    }

    combined
}

fn douglas_peucker_open(points: &[[f32; 2]], epsilon: f32) -> Vec<[f32; 2]> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let first = points[0];
    let last = points[points.len() - 1];
    let mut max_dist = -1.0f32;
    let mut max_idx = 0usize;
    for (i, &p) in points.iter().enumerate().skip(1).take(points.len() - 2) {
        let d = point_to_segment_dist(p, first, last);
        if d > max_dist {
            max_dist = d;
            max_idx = i;
        }
    }
    if max_dist > epsilon {
        let mut left = douglas_peucker_open(&points[..=max_idx], epsilon);
        let right = douglas_peucker_open(&points[max_idx..], epsilon);
        left.pop();
        left.extend_from_slice(&right);
        left
    } else {
        vec![first, last]
    }
}

fn point_to_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 < 1e-12 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0);
    let proj_x = a[0] + t * vx;
    let proj_y = a[1] + t * vy;
    (p[0] - proj_x).hypot(p[1] - proj_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_roi_allows_everything() {
        let roi = RoiRegion::default();
        assert!(roi.is_empty());
        assert!(!roi.contains(10.0, 10.0));
        assert!(roi.allows(10.0, 10.0));
        assert!(roi.validate().is_ok());
    }

    #[test]
    fn rectangle_mask_extracts_exact_4_vertex_polygon() {
        let mut canvas = RoiCanvas::new(100, 80);
        for y in 15..55 {
            for x in 20..70 {
                canvas.mask[y * 100 + x] = 1;
            }
        }
        let region = canvas.to_region(2.0);
        assert_eq!(region.polygons.len(), 1);
        assert_eq!(region.polygons[0].outer.len(), 4);
        assert!(region.polygons[0].holes.is_empty());
        assert!(region.contains(45.0, 35.0));
        assert!(!region.contains(10.0, 35.0));
        assert!(!region.contains(75.0, 35.0));

        // Обратная растеризация восстанавливает то же число пикселей.
        let restored = RoiCanvas::from_region(100, 80, &region);
        assert_eq!(restored.filled_pixels(), canvas.filled_pixels());
    }

    #[test]
    fn brush_circle_with_erased_hole_roundtrips() {
        let mut canvas = RoiCanvas::new(200, 200);
        canvas.paint_circle(100.0, 100.0, 60.0, true);
        canvas.paint_circle(100.0, 100.0, 20.0, false);

        let region = canvas.to_region(2.0);
        assert_eq!(region.polygons.len(), 1);
        assert_eq!(region.polygons[0].holes.len(), 1);
        // Центр вырезан ластиком, кольцо внутри закрашено, внешний фон пуст.
        assert!(!region.contains(100.0, 100.0));
        assert!(region.contains(140.0, 100.0));
        assert!(!region.contains(180.0, 100.0));
        // Упрощение заметно компактнее сырого периметра.
        assert!(region.total_vertices() < 80);

        let restored = RoiCanvas::from_region(200, 200, &region);
        assert!(!restored.get(100, 100));
        assert!(restored.get(140, 100));
        assert!(!restored.get(180, 100));
    }

    #[test]
    fn two_disconnected_strokes_produce_two_polygons() {
        let mut canvas = RoiCanvas::new(300, 200);
        canvas.paint_stroke(30.0, 40.0, 90.0, 120.0, 15.0, true);
        canvas.paint_stroke(200.0, 50.0, 250.0, 150.0, 18.0, true);

        let region = canvas.to_region(2.5);
        assert_eq!(region.polygons.len(), 2);
        assert!(region.contains(60.0, 80.0));
        assert!(region.contains(225.0, 100.0));
        assert!(!region.contains(145.0, 90.0));
    }

    #[test]
    fn checkerboard_touching_pixels_produce_two_simple_polygons() {
        let mut canvas = RoiCanvas::new(10, 10);
        canvas.mask[2 * 10 + 2] = 1;
        canvas.mask[3 * 10 + 3] = 1;
        let region = canvas.to_region(0.0);
        assert_eq!(region.polygons.len(), 2);
        assert!(region.contains(2.5, 2.5));
        assert!(region.contains(3.5, 3.5));
        assert!(!region.contains(2.5, 3.5));
        assert!(!region.contains(3.5, 2.5));
    }

    #[test]
    fn yaml_roundtrip_preserves_region() {
        let mut canvas = RoiCanvas::new(120, 100);
        canvas.paint_stroke(20.0, 20.0, 90.0, 70.0, 14.0, true);
        let region = canvas.to_region(3.0);
        let yaml = serde_yml::to_string(&region).expect("serialize roi");
        let parsed: RoiRegion = serde_yml::from_str(&yaml).expect("deserialize roi");
        assert_eq!(parsed, region);
        assert!(parsed.validate().is_ok());
    }

    #[test]
    fn connected_checkerboard_pinch_splits_into_simple_cycles() {
        // Маска 3x3 без (1,1) и (2,2): связный шахматный стык в узле (2,2).
        let mut canvas = RoiCanvas::new(3, 3);
        canvas.fill_all();
        canvas.mask[1 * 3 + 1] = 0;
        canvas.mask[2 * 3 + 2] = 0;

        let region = canvas.to_region(0.0);
        assert!(!region.is_empty());
        // Ни одно кольцо не должно содержать повторяющихся вершин.
        for poly in &region.polygons {
            for i in 0..poly.outer.len() {
                for j in (i + 1)..poly.outer.len() {
                    assert_ne!(poly.outer[i], poly.outer[j], "повтор вершины в outer");
                }
            }
        }
        assert!(!region.contains(1.5, 1.5));
        assert!(!region.contains(2.5, 2.5));
        assert!(region.contains(0.5, 0.5));
        assert!(region.contains(2.5, 0.5));
        assert!(region.contains(0.5, 2.5));
    }

    #[test]
    fn small_mask_does_not_collapse_into_empty_roi_on_large_epsilon() {
        let mut canvas = RoiCanvas::new(32, 32);
        for y in 10..14 {
            for x in 10..14 {
                canvas.mask[y * 32 + x] = 1;
            }
        }
        let region = canvas.to_region(10.0);
        assert!(!region.is_empty(), "непустая маска не должна схлопываться в пустой ROI");
        assert!(region.contains(12.0, 12.0));
        assert!(!region.contains(2.0, 2.0));
    }

    #[test]
    fn small_hole_does_not_vanish_on_large_epsilon() {
        let mut canvas = RoiCanvas::new(64, 64);
        canvas.fill_all();
        // Вырезаем квадратную дырку 4x4 внутри маски.
        for y in 28..32 {
            for x in 28..32 {
                canvas.mask[y * 64 + x] = 0;
            }
        }
        let region = canvas.to_region(3.0);
        assert_eq!(region.polygons.len(), 1);
        assert_eq!(
            region.polygons[0].holes.len(),
            1,
            "дырка не должна пропадать при большом epsilon"
        );
        assert!(!region.contains(30.0, 30.0));
        assert!(region.contains(10.0, 10.0));
    }
}
