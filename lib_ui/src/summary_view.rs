//! Дашборд сводки реконструкции (`summary.yaml`) с KPI-плитками,
//! спарклайнами по сэмплам и статистикой потерь трекера.

use eframe::egui::{
    Align2, Color32, CornerRadius, Pos2, Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use lib_pipeline::summary::{Quantiles, ReconstructionSummary};

use crate::theme::{
    MetricCell, Palette, card, card_title, draw_dashed_hline, draw_dashed_vline, draw_dot_grid,
    font_mono, kv_row, metric_strip, muted,
};

fn fmt_q(q: &Option<Quantiles>, pick: impl Fn(&Quantiles) -> f64, suffix: &str) -> String {
    q.as_ref()
        .map(|q| format!("{:.3}{suffix}", pick(q)))
        .unwrap_or_else(|| "—".to_owned())
}

/// Полная карточка сводки прогона реконструкции.
pub fn show_reconstruction_summary(ui: &mut Ui, p: &Palette, s: &ReconstructionSummary) {
    // --- Верхняя монолитная метрическая лента ---
    let survival_pct = if s.initial_seeds > 0 {
        100.0 * s.final_live_tracks as f64 / s.initial_seeds as f64
    } else {
        0.0
    };
    let surv_color = if survival_pct >= 60.0 {
        Some(p.ok)
    } else if survival_pct >= 25.0 {
        Some(p.warn)
    } else {
        Some(p.err)
    };
    let tracks_val = format!("{} → {}", s.initial_seeds, s.final_live_tracks);
    let tracks_sub = format!("выжило {survival_pct:.1}% ({})", s.tracker.to_uppercase());
    let ply_p50 = s
        .ply_points_per_sample
        .as_ref()
        .map(|q| format!("{:.0}", q.median))
        .unwrap_or_else(|| "—".to_owned());
    let ratio_sub = s
        .ply_to_live_ratio
        .as_ref()
        .map(|q| format!("PLY/live p50 = {:.3}", q.median));
    let dx_val = fmt_q(&s.step_displacement_mm, |q| q.median, " мм");
    let dx_sub = s
        .step_displacement_mm
        .as_ref()
        .map(|q| format!("p90 {:.3} мм", q.p90));
    let epi_val = fmt_q(&s.raw_epipolar_px, |q| q.median, " px");
    let epi_sub = s
        .raw_epipolar_px
        .as_ref()
        .map(|q| format!("p95 {:.3} px", q.p95));
    let samples_val = format!("{}", s.samples_processed);
    let dur_str = s
        .duration_sec
        .map(|d| format!("{d:.2} с"))
        .unwrap_or_else(|| "—".to_owned());
    let samples_sub = format!("{dur_str}, гэпов {}", s.samples_skipped_gap);

    let cells = [
        MetricCell {
            label: "Треки: старт / финал",
            value: &tracks_val,
            sub: Some(&tracks_sub),
            accent: surv_color,
        },
        MetricCell {
            label: "Точек в PLY (p50)",
            value: &ply_p50,
            sub: ratio_sub.as_deref(),
            accent: None,
        },
        MetricCell {
            label: "Шаг |ΔX| (p50)",
            value: &dx_val,
            sub: dx_sub.as_deref(),
            accent: None,
        },
        MetricCell {
            label: "Эпиполярка (p50)",
            value: &epi_val,
            sub: epi_sub.as_deref(),
            accent: None,
        },
        MetricCell {
            label: "Сэмплов / Время",
            value: &samples_val,
            sub: Some(&samples_sub),
            accent: None,
        },
    ];
    metric_strip(ui, p, &cells);

    ui.add_space(10.0);

    // --- Спарклайны динамики по сэмплам ---
    if s.per_sample.len() >= 2 {
        ui.columns(2, |cols| {
            card(&mut cols[0], p, |ui| {
                let vals: Vec<f32> = s.per_sample.iter().map(|x| x.ply_points as f32).collect();
                ui.label(card_title("Точек в облаке по сэмплам", p));
                ui.add_space(4.0);
                draw_sparkline(ui, p, &vals, None, p.accent, "точек");
            });
            card(&mut cols[1], p, |ui| {
                let vals: Vec<Option<f32>> = s
                    .per_sample
                    .iter()
                    .map(|x| x.raw_epipolar_p95_px.map(|v| v as f32))
                    .collect();
                ui.label(card_title("Сырая эпиполярка p95 (px)", p));
                ui.add_space(4.0);
                draw_sparkline_opt(ui, p, &vals, None, None, p.warn, "px");
            });
        });
        ui.add_space(10.0);
    }

    // --- Подробные метрики и причины потерь ---
    ui.columns(2, |cols| {
        card(&mut cols[0], p, |ui| {
            ui.label(card_title("Гейты и длительность", p));
            ui.add_space(4.0);
            kv_row(
                ui,
                p,
                "Длина треков (p50 / p90)",
                &format!(
                    "{} / {} сэмпл.",
                    fmt_q(&s.track_length_samples, |q| q.median, ""),
                    fmt_q(&s.track_length_samples, |q| q.p90, "")
                ),
            );
            kv_row(
                ui,
                p,
                "Длина треков в сек (p50 / p90)",
                &format!(
                    "{} / {}",
                    fmt_q(&s.track_length_sec, |q| q.median, " с"),
                    fmt_q(&s.track_length_sec, |q| q.p90, " с")
                ),
            );
            kv_row(
                ui,
                p,
                "Закрыто 3D-гейтом",
                &format!("{}", s.total_rejected_3d_gate),
            );
            kv_row(
                ui,
                p,
                "Отсечено ROI",
                &format!("{}", s.total_rejected_roi),
            );
            kv_row(ui, p, "Пустых облаков", &format!("{}", s.empty_clouds));
            if !s.dropped_tail_seconds.is_empty() {
                let tails: Vec<String> = s
                    .dropped_tail_seconds
                    .iter()
                    .map(|v| format!("{v:.2} с"))
                    .collect();
                kv_row(ui, p, "Отброшенные хвосты", &tails.join(", "));
            }
        });

        card(&mut cols[1], p, |ui| {
            ui.label(card_title("Причины потерь трекера", p));
            ui.add_space(4.0);
            if let Some(icgn) = &s.icgn_losses_total {
                kv_row(ui, p, "Измерений всего", &format!("{}", icgn.measurements));
                kv_row(ui, p, "Низкая корреляция (ZNCC)", &format!("{}", icgn.low_correlation));
                kv_row(ui, p, "Нет сходимости", &format!("{}", icgn.no_convergence));
                kv_row(ui, p, "Неоднозначный пик", &format!("{}", icgn.ambiguous_peak));
                kv_row(ui, p, "За границей кадра", &format!("{}", icgn.out_of_bounds));
                kv_row(ui, p, "Плоский патч", &format!("{}", icgn.flat));
                kv_row(ui, p, "Обновлений опоры", &format!("{}", icgn.reference_updates));
                for c in &icgn.by_camera {
                    kv_row(
                        ui,
                        p,
                        &format!("Камера {} (отказов / всего)", c.camera),
                        &format!("{} / {}", c.failed, c.measurements),
                    );
                }
            } else if let Some(lk) = &s.losses_total {
                kv_row(ui, p, "Измерений всего", &format!("{}", lk.measurements));
                kv_row(ui, p, "Прямой проход потерян", &format!("{}", lk.forward_lost));
                kv_row(ui, p, "Обратный проход потерян", &format!("{}", lk.backward_lost));
                kv_row(ui, p, "Превышен FB-порог", &format!("{}", lk.fb_over));
                kv_row(ui, p, "Превышен фотометр. остаток", &format!("{}", lk.error_over));
                for c in &lk.by_camera {
                    kv_row(
                        ui,
                        p,
                        &format!("Камера {} (отказов / всего)", c.camera),
                        &format!("{} / {}", c.failed, c.measurements),
                    );
                }
            } else {
                ui.label(muted("Нет статистики потерь", p));
            }
        });
    });
}

/// Рисует компактный спарклайн по ряду значений с опциональным курсором текущего кадра.
pub fn draw_sparkline(
    ui: &mut Ui,
    p: &Palette,
    values: &[f32],
    cursor_idx: Option<usize>,
    color: Color32,
    unit: &str,
) -> Option<usize> {
    let opt: Vec<Option<f32>> = values.iter().map(|&v| v.is_finite().then_some(v)).collect();
    draw_sparkline_opt(ui, p, &opt, None, cursor_idx, color, unit)
}

/// Спарклайн с поддержкой пропусков (`None` рисуется разрывом, а не ложным нулём)
/// и опциональных подписей номеров сэмплов `sample_ids`.
pub fn draw_sparkline_opt(
    ui: &mut Ui,
    p: &Palette,
    values: &[Option<f32>],
    sample_ids: Option<&[u64]>,
    cursor_idx: Option<usize>,
    color: Color32,
    unit: &str,
) -> Option<usize> {
    let height = 56.0;
    let width = ui.available_width().max(120.0);
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click_and_drag());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::ZERO, p.bg_canvas);
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, p.border_subtle),
        StrokeKind::Inside,
    );

    // Инженерная точечная матрица и пунктирная срединная риска (в духе vals.ai).
    draw_dot_grid(painter, rect.shrink(2.0), 10.0, 1.2, p.grid_minor);
    draw_dashed_hline(
        painter,
        rect.left() + 4.0,
        rect.right() - 4.0,
        rect.center().y,
        Stroke::new(1.0, p.border_subtle),
        3.0,
        3.0,
    );

    if values.len() < 2 {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "мало данных",
            font_mono(10.5),
            p.text_muted,
        );
        return None;
    }

    let max_v = values
        .iter()
        .copied()
        .flatten()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let inner = rect.shrink2(vec2(6.0, 8.0));
    let n = values.len();

    let mut pts: Vec<Option<Pos2>> = Vec::with_capacity(n);
    for (i, &v) in values.iter().enumerate() {
        let x = inner.left() + (i as f32 / (n - 1) as f32) * inner.width();
        let pt = v
            .filter(|v| v.is_finite())
            .map(|v| pos2(x, inner.bottom() - (v.max(0.0) / max_v).clamp(0.0, 1.0) * inner.height()));
        pts.push(pt);
    }

    for seg in pts.windows(2) {
        if let (Some(a), Some(b)) = (seg[0], seg[1]) {
            painter.line_segment([a, b], Stroke::new(1.5, color));
        }
    }

    if let Some(ci) = cursor_idx
        && ci < n
    {
        let x = inner.left() + (ci as f32 / (n - 1) as f32) * inner.width();
        draw_dashed_vline(
            painter,
            x,
            rect.top() + 2.0,
            rect.bottom() - 2.0,
            Stroke::new(1.2, p.text_primary.gamma_multiply(0.75)),
            3.0,
            2.0,
        );
        if let Some(pt) = pts[ci] {
            painter.rect_filled(
                eframe::egui::Rect::from_center_size(pt, vec2(5.0, 5.0)),
                CornerRadius::ZERO,
                color,
            );
        }
    }

    painter.text(
        rect.right_top() + vec2(-6.0, 3.0),
        Align2::RIGHT_TOP,
        format!("max {max_v:.1} {unit}"),
        font_mono(9.5),
        p.text_muted,
    );

    if let Some(hp) = response.hover_pos()
        && rect.contains(hp)
    {
        let t = ((hp.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
        let idx = (t * (n - 1) as f32).round() as usize;
        let x = inner.left() + (idx as f32 / (n - 1) as f32) * inner.width();
        draw_dashed_vline(
            painter,
            x,
            rect.top() + 2.0,
            rect.bottom() - 2.0,
            Stroke::new(1.0, p.text_muted),
            2.0,
            2.0,
        );
        let sample_label = sample_ids
            .and_then(|ids| ids.get(idx).copied())
            .unwrap_or(idx as u64);
        let val_str = match values[idx] {
            Some(v) if v.is_finite() => format!("{v:.2} {unit}"),
            _ => "—".to_owned(),
        };
        response
            .clone()
            .on_hover_text(format!("Сэмпл {sample_label}: {val_str}"));
        if response.clicked() || response.dragged() {
            return Some(idx);
        }
    }
    None
}
