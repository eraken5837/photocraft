//! The size dialogs `ImageSize` and `CanvasSize`: the rows, the readouts and the dialog around them that the two share,
//! and the `Resample` and `CanvasExtension` choices.

use super::size_model::{LinkedSize, MAX_DOCUMENT_SIDE};
use super::{FormDialog, ResetFooter, ResetPick};
use crate::contract::{Bind, Entry, NoValue, Outcome, Props as _, Show as _, ShowContainer as _};
use crate::dialog::{DialogResult, FieldRefusal};
use crate::display::Text;
use crate::form::{Field, FieldGroup};
use crate::layout_components::{Row, Stack};
use crate::notices::{Notice, NoticeLayout};
use crate::pickers::UnitSelect;
use crate::runtime::env::{Env, Label, UnitKind, Units};
use crate::runtime::overlay::CloseReason;
use crate::text::{LinkMode, LinkedWords, link_toggle};
use craft_behavior::PixelSize;
use craft_keymap::Key;
use craft_theme::variant::Tone;
use egui::{Response, Ui};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

mod canvas;
mod image;
#[cfg(feature = "testing")]
mod stories;

pub use canvas::{CanvasSize, CanvasSizeOutput, CanvasSizeResult, CanvasSizeValues, HostedCanvasSize};
pub use image::{HostedImageSize, ImageSize, ImageSizeOutput, ImageSizeResult, ImageSizeValues, Upscaler};

craft_ui::words! {
    /// The words of the size dialogs beside the common OK and Cancel.
    pub struct SizingWords {
        image_size_title: "sizing.imageSizeTitle" = "Image Size";
        canvas_size_title: "sizing.canvasSizeTitle" = "Canvas Size";
        image_size: "sizing.imageSize" = "Image Size";
        /// `{size}` is the new file size, `{old}` the one the dialog opened with.
        size_was: template "sizing.sizeWas" = "{size} (was {old})";
        dimensions: "sizing.dimensions" = "Dimensions";
        /// `{width}` and `{height}` are the sides with their unit.
        dimensions_value: template "sizing.dimensionsValue" = "{width} × {height}";
        current_size: "sizing.currentSize" = "Current Size";
        new_size: "sizing.newSize" = "New Size";
        width: "sizing.width" = "Width";
        height: "sizing.height" = "Height";
        resolution: "sizing.resolution" = "Resolution";
        width_unit: "sizing.widthUnit" = "Width unit";
        height_unit: "sizing.heightUnit" = "Height unit";
        resolution_unit: "sizing.resolutionUnit" = "Resolution unit";
        resample: "sizing.resample" = "Resample";
        resample_method: "sizing.resampleMethod" = "Resample method";
        scale_styles: "sizing.scaleStyles" = "縮放樣式";
        relative: "sizing.relative" = "Relative";
        anchor: "sizing.anchor" = "Anchor";
        extension: "sizing.extension" = "Canvas extension color";
        /// Why a number of pixels cannot be typed while Resample is off.
        resample_off: "sizing.resampleOff" = "Turn on Resample to change the number of pixels.";
        /// `{max}` is the greatest side in pixels.
        too_large: template "sizing.tooLarge" = "Each side must be 1 to {max} pixels.";
        automatic: "sizing.automatic" = "Automatic";
        preserve_details: "sizing.preserveDetails" = "Preserve Details";
        bicubic_smoother: "sizing.bicubicSmoother" = "Bicubic Smoother (enlargement)";
        bicubic_sharper: "sizing.bicubicSharper" = "Bicubic Sharper (reduction)";
        bicubic: "sizing.bicubic" = "Bicubic (smooth gradients)";
        nearest_neighbor: "sizing.nearestNeighbor" = "Nearest Neighbor (hard edges)";
        bilinear: "sizing.bilinear" = "Bilinear";
        lanczos: "sizing.lanczos" = "Lanczos (sharp)";
        foreground: "sizing.foreground" = "Foreground";
        background: "sizing.background" = "Background";
        white: "sizing.white" = "White";
        black: "sizing.black" = "Black";
        gray: "sizing.gray" = "Gray";
        other: "sizing.other" = "Other";
        transparent: "sizing.transparent" = "Transparent";
        /// The Fit To list of Image Size and its entries.
        fit_to: "sizing.fitTo" = "調整至";
        original_size: "sizing.originalSize" = "原始大小";
        custom: "sizing.custom" = "自訂";
        /// `{width}` and `{height}` are numbers, `{ppi}` the resolution.
        fit_pixels: template "sizing.fitPixels" = "{width} × {height} px {ppi} ppi";
        fit_millimetres: template "sizing.fitMillimetres" = "{width} × {height} mm {ppi} ppi";
        fit_inches: template "sizing.fitInches" = "{width} × {height} in {ppi} ppi";
        /// `{name}` is a paper size (A4), `{size}` its fit line.
        fit_named: template "sizing.fitNamed" = "{name} {size}";
        /// The unit the Dimensions readout shows its sides in.
        dimensions_unit: "sizing.dimensionsUnit" = "尺寸單位";
        /// The settings menu of Image Size (Scale Styles).
        settings: "sizing.settings" = "設定";
        /// Preserve Details' noise reduction.
        reduce_noise: "sizing.reduceNoise" = "減少雜訊";
        /// The group of AI models in the Resample list, and why one cannot answer.
        ai_upscale: "sizing.aiUpscale" = "AI 超解析度放大";
        ai_enlarges_only: "sizing.aiEnlargesOnly" = "AI 超解析度僅支援放大：請調大尺寸，或改選其他重新取樣方式。";
        ai_not_ready: "sizing.aiNotReady" = "此 AI 模型尚未安裝。";
        /// The preview of the image beside the fields.
        preview: "sizing.preview" = "預覽";
    }
}

/// How the pixels are made when the size changes: Photoshop's Resample list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum Resample {
    /// The method suited to the change.
    Automatic,
    /// Enlarges and keeps the detail.
    PreserveDetails,
    /// Smooth gradients for an enlargement.
    BicubicSmoother,
    /// Sharp edges for a reduction.
    BicubicSharper,
    /// Smooth gradients.
    Bicubic,
    /// Hard edges.
    NearestNeighbor,
    /// The average of the four nearest pixels.
    Bilinear,
    /// Sharp results.
    Lanczos,
    /// The app's AI super-resolution model at this index of the list it gave the dialog
    /// ([`ImageSize::upscalers`](super::ImageSize::upscalers)).
    Upscaler(u8),
}

impl Resample {
    /// Every method, in the order of the list.
    pub const ALL: [Resample; 8] = [
        Resample::Automatic,
        Resample::PreserveDetails,
        Resample::BicubicSmoother,
        Resample::BicubicSharper,
        Resample::Bicubic,
        Resample::NearestNeighbor,
        Resample::Bilinear,
        Resample::Lanczos,
    ];

    /// The Alt+digit keys that pick a method, Photoshop's: Alt+3 (Preserve Details 2.0 there) picks nothing and
    /// Lanczos has no key. The dialog takes every one of them, also when it picks nothing, so no digit reaches a
    /// focused field.
    pub const KEYS: [(Key, Option<Resample>); 8] = [
        (Key::Num1, Some(Resample::Automatic)),
        (Key::Num2, Some(Resample::PreserveDetails)),
        (Key::Num3, None),
        (Key::Num4, Some(Resample::BicubicSmoother)),
        (Key::Num5, Some(Resample::BicubicSharper)),
        (Key::Num6, Some(Resample::Bicubic)),
        (Key::Num7, Some(Resample::NearestNeighbor)),
        (Key::Num8, Some(Resample::Bilinear)),
    ];

    /// The method's name in the list.
    pub fn label(self, words: &SizingWords) -> Label {
        match self {
            Resample::Automatic => words.automatic.clone(),
            Resample::PreserveDetails => words.preserve_details.clone(),
            Resample::BicubicSmoother => words.bicubic_smoother.clone(),
            Resample::BicubicSharper => words.bicubic_sharper.clone(),
            Resample::Bicubic => words.bicubic.clone(),
            Resample::NearestNeighbor => words.nearest_neighbor.clone(),
            Resample::Bilinear => words.bilinear.clone(),
            Resample::Lanczos => words.lanczos.clone(),
            Resample::Upscaler(_) => words.ai_upscale.clone(),
        }
    }

    /// The list entries of the methods in `allowed`, in the order of [`Resample::ALL`]; all of them when `allowed` names
    /// none.
    pub fn entries(words: &SizingWords, allowed: &[Resample]) -> Vec<Entry<Resample>> {
        let listed = |method: &Resample| allowed.is_empty() || allowed.contains(method);
        Resample::ALL.iter().copied().filter(listed).map(|method| Entry::new(method, method.label(words))).collect()
    }
}

/// What fills the area a larger canvas adds. Serialised camelCase (`"background"`, `{"other": [r, g, b]}`), the
/// form automation reads and writes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum CanvasExtension {
    /// The foreground colour.
    Foreground,
    /// The background colour.
    Background,
    /// White.
    White,
    /// Black.
    Black,
    /// Mid gray.
    Gray,
    /// A colour the app chose, as red, green and blue between 0 and 1.
    Other([f32; 3]),
    /// Nothing: the added area is transparent (a document with no background).
    Transparent,
}

impl CanvasExtension {
    /// The extension's name in the list.
    pub fn label(&self, words: &SizingWords) -> Label {
        match self {
            CanvasExtension::Foreground => words.foreground.clone(),
            CanvasExtension::Background => words.background.clone(),
            CanvasExtension::White => words.white.clone(),
            CanvasExtension::Black => words.black.clone(),
            CanvasExtension::Gray => words.gray.clone(),
            CanvasExtension::Other(_) => words.other.clone(),
            CanvasExtension::Transparent => words.transparent.clone(),
        }
    }

    /// The list entries for a canvas whose current extension is `current`: the five named colours, `Other` while it is
    /// the current one, and Transparent for a document with no background (`has_background` false).
    pub fn entries(words: &SizingWords, current: &CanvasExtension, has_background: bool) -> Vec<Entry<CanvasExtension>> {
        Self::offered(current, has_background).into_iter().map(|extension| Entry::new(extension.clone(), extension.label(words))).collect()
    }

    /// The extensions the list offers, in its order: what [`entries`](Self::entries) shows and automation may pick.
    fn offered(current: &CanvasExtension, has_background: bool) -> Vec<CanvasExtension> {
        let mut list =
            vec![CanvasExtension::Foreground, CanvasExtension::Background, CanvasExtension::White, CanvasExtension::Black, CanvasExtension::Gray];
        if matches!(current, CanvasExtension::Other(_)) {
            list.push(current.clone());
        }
        if !has_background {
            list.push(CanvasExtension::Transparent);
        }
        list
    }
}

/// What a size dialog reports.
#[derive(Debug)]
#[non_exhaustive]
pub struct SizingOutput<R> {
    /// The dialog's response.
    pub response: Response,
    /// How the dialog closed in this pass; `None` while it stays open.
    pub closed: Option<CloseReason>,
    /// The answer, the pass the dialog closed as OK.
    pub result: Option<R>,
    /// The answer OK filed in this pass for the host to judge, from a dialog that holds its OK.
    pub held: Option<R>,
}

impl<R> SizingOutput<R> {
    /// The answer for a [`DialogHost`](crate::dialog::DialogHost) entry: `Ok` with the result the pass the dialog closed
    /// as OK, `Cancel` the pass it closed any other way, `None` while it is open.
    pub(crate) fn hosted(self) -> Option<DialogResult<R>> {
        match (self.result, self.closed) {
            (Some(result), _) => Some(DialogResult::Ok(result)),
            (None, Some(_)) => Some(DialogResult::Cancel),
            (None, None) => None,
        }
    }
}

impl<R> Outcome for SizingOutput<R> {
    type Value = NoValue;

    fn response(&self) -> &Response {
        &self.response
    }
}

/// The state a size dialog edits.
pub(super) trait SizeForm: Clone + PartialEq + Send + Sync + 'static {
    /// The pixel size the dialog would answer with.
    fn pixels(&self) -> PixelSize;
}

/// Whether both sides are 1 to `MAX_DOCUMENT_SIDE` pixels.
fn size_valid(size: PixelSize) -> bool {
    let side = |pixels: u32| (1.0..=MAX_DOCUMENT_SIDE).contains(&f64::from(pixels));
    side(size.width) && side(size.height)
}

/// The automation fields of the width and height rows both dialogs share: `width` and `height` in the unit their
/// field shows, as typing in the field is; `unit`, the shared unit; and `widthUnit`, the unit the width shows.
fn size_json(size: &LinkedSize) -> serde_json::Map<String, serde_json::Value> {
    let mut fields = serde_json::Map::new();
    fields.insert("width".into(), serde_json::json!(size.width()));
    fields.insert("height".into(), serde_json::json!(size.height()));
    fields.insert("unit".into(), serde_json::json!(size.unit()));
    fields.insert("widthUnit".into(), serde_json::json!(size.width_unit()));
    fields
}

/// Sets one of [`size_json`]'s fields through the setter its row calls; `None` when `field` is not one of them. A
/// side whose row is disabled (pixels with Resample off) refuses as inactive.
fn set_size_json(size: &mut LinkedSize, field: &str, value: &serde_json::Value) -> Option<Result<(), String>> {
    let rejects = || FieldRefusal::Rejects(value).message(field);
    let kind = || serde_json::from_value::<UnitKind>(value.clone()).map_err(|_| rejects());
    Some(match field {
        "width" | "height" => {
            let editable = if field == "width" { size.is_width_editable() } else { size.is_editable() };
            if !editable {
                return Some(Err(FieldRefusal::Inactive.message(field)));
            }
            let Some(number) = value.as_f64() else { return Some(Err(rejects())) };
            if field == "width" {
                size.set_width(number);
            } else {
                size.set_height(number);
            }
            Ok(())
        }
        "unit" => kind().and_then(|kind| if size.set_unit(kind) { Ok(()) } else { Err(rejects()) }),
        "widthUnit" => kind().and_then(|kind| if size.set_width_unit(kind) { Ok(()) } else { Err(rejects()) }),
        _ => return None,
    })
}

/// The held OK of a hosted size dialog, as `ParamDialog` holds its own: with `on`, OK files its answer for the host
/// instead of closing; `waiting` keeps OK disabled until the host answers; `finish` closes the dialog with the answer
/// the host accepted; `refusal` is the host's reason, shown under the rows until a value changes.
pub(super) struct Hold<S> {
    pub(super) on: bool,
    pub(super) finish: bool,
    pub(super) waiting: bool,
    pub(super) refusal: Option<(Label, S)>,
}

impl<S> Default for Hold<S> {
    fn default() -> Self {
        Hold { on: false, finish: false, waiting: false, refusal: None }
    }
}

/// A size dialog on `FormDialog`: `rows` edits the values and `answer` makes the result from them at OK. OK, Cancel
/// and Alt-for-Reset follow `ParamDialog`; OK is refused while the pixel size is empty or over the limit.
pub(super) fn show_form<'a, S: SizeForm + Default, R>(
    ui: &mut Ui,
    title: Label,
    open: Option<Bind<'a, bool>>,
    values: Bind<'a, S>,
    hold: Hold<S>,
    mut rows: impl FnMut(&mut Ui, &mut S),
    answer: impl Fn(&S) -> R,
) -> SizingOutput<R> {
    // The footer `FormDialog` builds for this pass, made the same way, so its `pick` reads `FormOutput::picked`.
    let footer = ResetFooter::new(ui, None, true);
    let mut dialog = FormDialog::new(title.clone(), values).outer_gesture(true).accept_stays_open(hold.on);
    if hold.waiting {
        dialog = dialog.ok_enabled(false);
    }
    if let Some(open) = open {
        dialog = dialog.opened(open);
    }
    let mut latest: Option<S> = None;
    let shown = dialog.show(ui, |ui, form, state| {
        // A measuring run closes nothing: the real run of the pass makes the close.
        if hold.finish && !crate::runtime::measure::active(ui.ctx()) {
            form.request_close_as(CloseReason::Activated);
        }
        FieldGroup::new(title.clone()).show(ui, |ui, _| rows(ui, state));
        if let Some((reason, _)) = hold.refusal.as_ref().filter(|(_, refused)| *refused == *state) {
            Notice::new(Tone::Bad, reason.clone()).layout(NoticeLayout::Inline).show(ui);
        }
        latest = Some(state.clone());
        size_valid(state.pixels())
    });
    let held = match (footer.pick(shown.picked), latest) {
        (Some(ResetPick::Accept), Some(state)) if hold.on && size_valid(state.pixels()) => Some(answer(&state)),
        _ => None,
    };
    SizingOutput { response: shown.response, closed: shown.closed, result: shown.accepted.map(|state| answer(&state)), held }
}

/// The width of the label column both dialogs line their rows up on, Photoshop's.
pub(super) const LABEL_WIDTH: f32 = 124.0;

/// Minimum height of each form row so labels and inputs align cleanly without crowding.
pub(super) const ROW_HEIGHT: f32 = 26.0;

/// `label` with its colon, and the access key Windows shows after a label in Chinese, Japanese and Korean
/// ("寬度(D):"); other languages show the label alone ("Width:").
pub(super) fn label_text(label: &Label, key: Option<char>) -> String {
    let text = label.as_str();
    let cjk = text.chars().any(|c| ('\u{2E80}'..='\u{9FFF}').contains(&c) || ('\u{AC00}'..='\u{D7AF}').contains(&c));
    match key.filter(|_| cjk) {
        Some(key) => format!("{text}({key}):"),
        None => format!("{text}:"),
    }
}

/// One row of a size dialog: `label` right-aligned in the label column, then `body`.
pub(super) fn labeled<R>(ui: &mut Ui, label: &Label, key: Option<char>, body: impl FnOnce(&mut Ui) -> R) -> R {
    ui.horizontal(|ui| {
        let height = ui.spacing().interact_size.y.max(ROW_HEIGHT);
        ui.set_min_height(height);
        ui.allocate_ui_with_layout(egui::vec2(LABEL_WIDTH, height), egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.set_min_width(LABEL_WIDTH);
            if !label.as_str().is_empty() {
                ui.label(label_text(label, key));
            }
        });
        body(ui)
    })
    .inner
}

/// The rows both dialogs show, with the words and units they need.
pub(super) struct Kit {
    words: Arc<SizingWords>,
    units: Units,
    link: Label,
    pub(super) lengths: Vec<Entry<UnitKind>>,
    /// `lengths` and Columns: what the width offers when the values carry a column size.
    widths: Vec<Entry<UnitKind>>,
    resolutions: Vec<Entry<UnitKind>>,
}

/// The units the width and height are shown in.
const LENGTH_UNITS: [UnitKind; 7] =
    [UnitKind::Pixels, UnitKind::Percent, UnitKind::Inches, UnitKind::Centimetres, UnitKind::Millimetres, UnitKind::Points, UnitKind::Picas];

/// The units the resolution is shown in.
const RESOLUTION_UNITS: [UnitKind; 2] = [UnitKind::PixelsPerInch, UnitKind::PixelsPerCentimetre];

/// Which of the width, height and resolution a row edits.
#[derive(Clone, Copy)]
pub(super) enum Dimension {
    Width,
    Height,
    Resolution,
}

impl Kit {
    pub(super) fn new(ui: &Ui) -> Self {
        let env = Env::of(ui);
        let units = env.units();
        let entries = |kinds: &[UnitKind]| -> Vec<Entry<UnitKind>> { kinds.iter().map(|kind| Entry::new(*kind, units.name(*kind))).collect() };
        let lengths = entries(&LENGTH_UNITS);
        let mut widths = lengths.clone();
        widths.extend(entries(&[UnitKind::Columns]));
        Kit {
            words: env.words::<SizingWords>(),
            link: LinkMode::Ratio.label(&env.words::<LinkedWords>()),
            lengths,
            widths,
            resolutions: entries(&RESOLUTION_UNITS),
            units,
        }
    }

    pub(super) fn words(&self) -> &SizingWords {
        &self.words
    }

    /// A line of text named `label`.
    pub(super) fn readout(&self, ui: &mut Ui, label: &Label, text: String, tone: Option<Tone>) {
        Field::new(label.clone()).show(ui, |ui, _| {
            let text = Text::new(text.clone());
            match tone {
                Some(tone) => text.tone(tone).show(ui),
                None => text.show(ui),
            };
        });
    }

    /// The size of a flat picture of `size` pixels at `bytes_per_pixel`, as a file size. A row takes whole bytes, so a
    /// Bitmap row of `w` pixels at 1/8 byte each takes `ceil(w / 8)` bytes.
    pub(super) fn file_size(&self, size: PixelSize, bytes_per_pixel: f64) -> String {
        let bytes = (f64::from(size.width) * bytes_per_pixel).ceil() * f64::from(size.height);
        self.units.file_size(bytes.max(0.0).round() as u64)
    }

    /// `size` as "width × height" with the pixel unit.
    pub(super) fn dimensions(&self, size: PixelSize) -> String {
        let (width, height) = (self.units.pixels(f64::from(size.width)), self.units.pixels(f64::from(size.height)));
        self.words.dimensions_value.fill(&[("width", width.as_str()), ("height", height.as_str())])
    }

    /// `size` as "width × height" in `unit` at `pixels_per_inch` (a physical unit converts through it; percent is of
    /// itself, 100 %).
    pub(super) fn dimensions_in(&self, size: PixelSize, unit: UnitKind, pixels_per_inch: f64) -> String {
        let ppi = pixels_per_inch;
        let (w, h) = (self.side_in(size.width, unit, ppi), self.side_in(size.height, unit, ppi));
        self.words.dimensions_value.fill(&[("width", w.as_str()), ("height", h.as_str())])
    }

    /// One side of `pixels` in `unit` at `pixels_per_inch`, with the unit's name ("40.36 cm").
    pub(super) fn side_in(&self, pixels: u32, unit: UnitKind, pixels_per_inch: f64) -> String {
        let ppi = if pixels_per_inch.is_finite() && pixels_per_inch > 0.0 { pixels_per_inch } else { 72.0 };
        let px = f64::from(pixels);
        let (value, decimals) = match unit {
            UnitKind::Percent => (100.0, 0),
            UnitKind::Inches => (px / ppi, 2),
            UnitKind::Centimetres => (px / ppi * 2.54, 2),
            UnitKind::Millimetres => (px / ppi * 25.4, 1),
            UnitKind::Points => (px / ppi * 72.0, 1),
            UnitKind::Picas => (px / ppi * 6.0, 2),
            _ => return self.units.pixels(px),
        };
        format!("{} {}", self.units.number(value, decimals..=decimals), self.units.name(unit).as_str())
    }

    /// `pixels` in the pixel unit.
    pub(super) fn pixels(&self, pixels: u32) -> String {
        self.units.pixels(f64::from(pixels))
    }

    /// The readout of a new size: its text, in the tone of an error while the size cannot be answered.
    pub(super) fn tone_of(&self, size: PixelSize) -> Option<Tone> {
        (!size_valid(size)).then_some(Tone::Bad)
    }

    /// The line that says why OK is refused, when it is.
    pub(super) fn refusal(&self, ui: &mut Ui, size: PixelSize) {
        if !size_valid(size) {
            let max = self.units.number(MAX_DOCUMENT_SIDE, 0..=0);
            Text::new(self.words.too_large.fill(&[("max", max.as_str())])).tone(Tone::Bad).show(ui);
        }
    }

    /// The width and height rows, with the chain beside them when the model draws one.
    pub(super) fn sides(&self, ui: &mut Ui, size: &mut LinkedSize) {
        let chain = size.has_chain();
        Row::new().show(ui, |ui, _| {
            Stack::new().show(ui, |ui, _| {
                self.row(ui, size, Dimension::Width);
                self.row(ui, size, Dimension::Height);
            });
            if chain {
                let toggle = link_toggle(self.link.clone(), Bind::given(size.is_linked())).enabled(size.is_resampling()).id_salt("link").show(ui);
                if let Some(on) = toggle.value().copied() {
                    size.lock(on);
                }
            }
        });
    }

    /// The resolution row.
    pub(super) fn resolution(&self, ui: &mut Ui, size: &mut LinkedSize) {
        self.row(ui, size, Dimension::Resolution);
    }

    /// One number with its unit in the label-column layout: the label with its access key, then the field.
    pub(super) fn column_row(&self, ui: &mut Ui, size: &mut LinkedSize, which: Dimension, key: char) {
        let name = match which {
            Dimension::Width => &self.words.width,
            Dimension::Height => &self.words.height,
            Dimension::Resolution => &self.words.resolution,
        };
        labeled(ui, name, Some(key), |ui| self.unit_field(ui, size, which));
    }

    /// The width and height in the label-column layout, with the chain on a bracket before them, as Photoshop draws
    /// it.
    pub(super) fn bracketed_sides(&self, ui: &mut Ui, size: &mut LinkedSize) {
        let origin = ui.cursor().min;
        let w_top = ui.cursor().min.y;
        self.column_row(ui, size, Dimension::Width, 'D');
        let w_bottom = ui.cursor().min.y - ui.spacing().item_spacing.y;
        let h_top = ui.cursor().min.y;
        self.column_row(ui, size, Dimension::Height, 'G');
        let h_bottom = ui.cursor().min.y - ui.spacing().item_spacing.y;
        if !size.has_chain() {
            return;
        }
        let x = origin.x + 28.0;
        let y0 = (w_top + w_bottom) * 0.5;
        let y1 = (h_top + h_bottom) * 0.5;
        let mid = (y0 + y1) * 0.5;
        let stroke = egui::Stroke::new(1.0, ui.visuals().weak_text_color());
        let painter = ui.painter().clone();
        // ┌ from the width row and └ to the height row, with the chain between them.
        painter.line_segment([egui::pos2(x, y0), egui::pos2(x + 18.0, y0)], stroke);
        painter.line_segment([egui::pos2(x, y1), egui::pos2(x + 18.0, y1)], stroke);
        if mid - y0 > 12.0 {
            painter.line_segment([egui::pos2(x, y0), egui::pos2(x, mid - 12.0)], stroke);
            painter.line_segment([egui::pos2(x, mid + 12.0), egui::pos2(x, y1)], stroke);
        }
        let rect = egui::Rect::from_center_size(egui::pos2(x, mid), egui::vec2(22.0, 22.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
        let toggle = link_toggle(self.link.clone(), Bind::given(size.is_linked())).enabled(size.is_resampling()).id_salt("link").show(&mut child);
        if let Some(on) = toggle.value().copied() {
            size.lock(on);
        }
    }

    /// One number with its unit, over the model.
    fn row(&self, ui: &mut Ui, size: &mut LinkedSize, which: Dimension) {
        let words = &self.words;
        let (name, salt, editable) = match which {
            Dimension::Width => (&words.width, "width", size.is_width_editable()),
            Dimension::Height => (&words.height, "height", size.is_editable()),
            Dimension::Resolution => (&words.resolution, "resolution", true),
        };
        let mut field = Field::new(name.clone()).id_salt(salt);
        if !editable {
            field = field.tooltip(words.resample_off.clone());
        }
        field.show(ui, |ui, _| self.unit_field(ui, size, which));
    }

    /// The number and the unit of one row, without its label.
    fn unit_field(&self, ui: &mut Ui, size: &mut LinkedSize, which: Dimension) {
        let words = &self.words;
        let widths = if size.columns().is_some() { &self.widths } else { &self.lengths };
        let (name, unit_name, value, range, unit, entries, salt) = match which {
            Dimension::Width => (&words.width, &words.width_unit, size.width(), size.width_range(), size.width_unit(), widths, "width"),
            Dimension::Height => (&words.height, &words.height_unit, size.height(), size.height_range(), size.unit(), &self.lengths, "height"),
            Dimension::Resolution => (
                &words.resolution,
                &words.resolution_unit,
                size.resolution(),
                size.resolution_range(),
                size.resolution_unit(),
                &self.resolutions,
                "resolution",
            ),
        };
        let editable = match which {
            Dimension::Width => size.is_width_editable(),
            Dimension::Height => size.is_editable(),
            Dimension::Resolution => true,
        };
        ui.push_id(salt, |ui| {
            let shown = UnitSelect::new(name.clone(), Bind::given(Some(value)), Bind::given(unit), entries)
                .range(range.clone())
                .unit_label(unit_name.clone())
                .number_enabled(editable)
                .id_salt("field")
                .show(ui);
            if let Some(number) = shown.edit.value().copied().flatten() {
                match which {
                    Dimension::Width => size.set_width(number),
                    Dimension::Height => size.set_height(number),
                    Dimension::Resolution => size.set_resolution(number),
                }
            }
            if let Some(kind) = shown.unit.value().copied() {
                match which {
                    Dimension::Width => size.set_width_unit(kind),
                    Dimension::Height => size.set_unit(kind),
                    Dimension::Resolution => size.set_resolution_unit(kind),
                };
            }
        });
    }
}
