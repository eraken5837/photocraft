//! `ImageSize`: the Image Size dialog.

use super::{
    Dimension, Hold, Kit, LABEL_WIDTH, LinkedSize, ROW_HEIGHT, Resample, SizeForm, SizingOutput, labeled, set_size_json, show_form, size_json, size_valid,
};
use crate::buttons::IconButton;
use crate::contract::{Entry, Trigger};
use crate::primitives::IconSpec;
use craft_behavior::IconId;
use crate::display::Text;
use crate::menu::Menu;
use crate::text::NumberField;
use crate::value_drag::Slider;
use craft_theme::variant::Tone;
use crate::choice::Checkbox;
use crate::contract::{Bind, Props as _, Show as _, ShowContainer as _};
use crate::dialog::{DialogId, DialogResult, DialogStack, FieldRefusal, HeldAnswer, HeldOk, StackDialog, dialog_id};
use crate::pickers::Select;
use crate::runtime::env::{ColumnSize, Label, UnitKind};
use crate::runtime::overlay::CloseReason;
use crate::runtime::{keys, overlay};
use craft_behavior::PixelSize;
use craft_keymap::{Chord, Mods};
use egui::Ui;
use serde_json::json;

/// What Image Size answers with at OK.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ImageSizeResult {
    /// The new size in pixels.
    pub size: PixelSize,
    /// The new resolution, in pixels per inch.
    pub pixels_per_inch: f64,
    /// The unit the width and height showed at OK.
    pub unit: UnitKind,
    /// The unit the resolution showed at OK.
    pub resolution_unit: UnitKind,
    /// The method the pixels are made with; `None` when Resample is off and the pixel count stays.
    pub resample: Option<Resample>,
    /// Whether layer effects scale with the image.
    pub scale_styles: bool,
    /// Whether the resolution differs from the opening one. The opening resolution is held to the dialog's range, so
    /// while this is `false` the app keeps the document's own resolution, which may lie outside it.
    pub resolution_changed: bool,
    /// Preserve Details' Reduce Noise, 0 to 100 percent; 0 for every other method.
    pub noise_reduction: f64,
}

/// One AI super-resolution model the app offers in the Resample list, after the regular methods.
#[derive(Clone, Debug, PartialEq)]
pub struct Upscaler {
    /// The model's name in the list.
    pub name: Label,
    /// The heading of its group (what it suits: "Photos", "Anime").
    pub group: Label,
    /// What the model does well, shown under the list while it is chosen.
    pub description: Label,
    /// Whether its files are in place; a missing model is listed but cannot be picked.
    pub ready: bool,
}

/// A Fit To preset of Image Size: a box the image is fitted into, at a resolution.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FitPreset {
    name: Option<&'static str>,
    width: f64,
    height: f64,
    unit: FitUnit,
    ppi: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum FitUnit {
    Pixels,
    Millimetres,
    Inches,
}

/// Photoshop's Fit To presets: screen sizes at 72 ppi, then print sizes at 300 ppi.
const FIT_PRESETS: [FitPreset; 13] = [
    FitPreset { name: None, width: 640.0, height: 480.0, unit: FitUnit::Pixels, ppi: 72.0 },
    FitPreset { name: None, width: 800.0, height: 600.0, unit: FitUnit::Pixels, ppi: 72.0 },
    FitPreset { name: None, width: 1024.0, height: 768.0, unit: FitUnit::Pixels, ppi: 72.0 },
    FitPreset { name: None, width: 1280.0, height: 800.0, unit: FitUnit::Pixels, ppi: 72.0 },
    FitPreset { name: None, width: 1366.0, height: 768.0, unit: FitUnit::Pixels, ppi: 72.0 },
    FitPreset { name: None, width: 1920.0, height: 1080.0, unit: FitUnit::Pixels, ppi: 72.0 },
    FitPreset { name: None, width: 3840.0, height: 2160.0, unit: FitUnit::Pixels, ppi: 72.0 },
    FitPreset { name: None, width: 152.0, height: 102.0, unit: FitUnit::Millimetres, ppi: 300.0 },
    FitPreset { name: Some("A4"), width: 210.0, height: 297.0, unit: FitUnit::Millimetres, ppi: 300.0 },
    FitPreset { name: None, width: 8.5, height: 11.0, unit: FitUnit::Inches, ppi: 300.0 },
    FitPreset { name: None, width: 4.0, height: 6.0, unit: FitUnit::Inches, ppi: 300.0 },
    FitPreset { name: None, width: 5.0, height: 7.0, unit: FitUnit::Inches, ppi: 300.0 },
    FitPreset { name: None, width: 8.0, height: 10.0, unit: FitUnit::Inches, ppi: 300.0 },
];

impl FitPreset {
    /// The box in pixels at the preset's resolution.
    fn pixels(self) -> (f64, f64) {
        let per = match self.unit {
            FitUnit::Pixels => 1.0,
            FitUnit::Millimetres => self.ppi / 25.4,
            FitUnit::Inches => self.ppi,
        };
        (self.width * per, self.height * per)
    }

    fn label(self, words: &super::SizingWords) -> Label {
        let number = |v: f64| if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v}") };
        let (w, h, ppi) = (number(self.width), number(self.height), number(self.ppi));
        let args = [("width", w.as_str()), ("height", h.as_str()), ("ppi", ppi.as_str())];
        let size = match self.unit {
            FitUnit::Pixels => words.fit_pixels.fill(&args),
            FitUnit::Millimetres => words.fit_millimetres.fill(&args),
            FitUnit::Inches => words.fit_inches.fill(&args),
        };
        Label::from(match self.name {
            Some(name) => words.fit_named.fill(&[("name", name), ("size", size.as_str())]),
            None => size,
        })
    }
}

/// The Fit To list's choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Fit {
    Original,
    Custom,
    Preset(usize),
}

/// What Image Size reports: its response, how it closed and the [`ImageSizeResult`] at OK.
pub type ImageSizeOutput = SizingOutput<ImageSizeResult>;

/// The values Image Size edits: the linked size, the Resample method and Scale Styles. The app builds them when it
/// opens the dialog and keeps them in the binding the dialog edits.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSizeValues {
    size: LinkedSize,
    method: Resample,
    scale_styles: bool,
    /// Preserve Details' Reduce Noise, in percent.
    noise: f64,
    /// The Fit To preset last picked, and the size it gave (an edit after it shows Custom).
    fit: Option<(usize, PixelSize, u64)>,
    /// The unit the Dimensions readout shows its sides in.
    dimensions_unit: UnitKind,
}

impl ImageSizeValues {
    /// The document's column size (the Units preference's column width and gutter): the Width row offers Columns,
    /// converted through it. Without one the row offers no Columns.
    #[must_use]
    pub fn column_size(mut self, size: ColumnSize) -> Self {
        self.size = self.size.column_size(size);
        self
    }

    /// What OK answers with for these values.
    fn result(&self) -> ImageSizeResult {
        ImageSizeResult {
            size: self.size.pixels(),
            pixels_per_inch: self.size.pixels_per_inch(),
            unit: self.size.unit(),
            resolution_unit: self.size.resolution_unit(),
            resample: self.size.is_resampling().then_some(self.method),
            scale_styles: self.scale_styles,
            resolution_changed: self.size.resolution_changed(),
            noise_reduction: if self.size.is_resampling() && self.method == Resample::PreserveDetails { self.noise } else { 0.0 },
        }
    }

    /// The values for a document of `size` pixels, at 72 pixels per inch, in pixels, resampling automatically with
    /// Scale Styles on.
    pub fn new(size: PixelSize) -> Self {
        ImageSizeValues {
            size: LinkedSize::new(size),
            method: Resample::Automatic,
            scale_styles: true,
            noise: 0.0,
            fit: None,
            dimensions_unit: UnitKind::Pixels,
        }
    }

    /// Preserve Details' Reduce Noise the dialog opens with, in percent (0 to 100).
    #[must_use]
    pub fn noise_reduction(mut self, percent: f64) -> Self {
        self.noise = if percent.is_finite() { percent.clamp(0.0, 100.0) } else { 0.0 };
        self
    }

    /// The Fit To choice the size shows: Original Size while nothing changed, the preset last picked while its size
    /// stands, Custom otherwise.
    fn fit(&self) -> Fit {
        let ppi_bits = self.size.pixels_per_inch().to_bits();
        if self.size.pixels() == self.size.original() && !self.size.resolution_changed() {
            return Fit::Original;
        }
        match self.fit {
            Some((index, size, ppi)) if size == self.size.pixels() && ppi == ppi_bits => Fit::Preset(index),
            _ => Fit::Custom,
        }
    }

    /// Fits the image into `preset`'s box at its resolution, keeping the proportions, as Photoshop's Fit To does.
    fn apply_fit(&mut self, index: usize) {
        let Some(preset) = FIT_PRESETS.get(index).copied() else { return };
        let original = self.size.original();
        let (bw, bh) = preset.pixels();
        let (w, h) = (f64::from(original.width.max(1)), f64::from(original.height.max(1)));
        let scale = (bw / w).min(bh / h);
        let unit = self.size.unit();
        self.size.resampling(true);
        self.size.lock(true);
        self.size.set_resolution(preset.ppi);
        self.size.set_unit(UnitKind::Pixels);
        self.size.set_width((w * scale).round().max(1.0));
        self.size.set_unit(unit);
        self.fit = Some((index, self.size.pixels(), self.size.pixels_per_inch().to_bits()));
    }

    /// The resolution the document opens with, in pixels per inch.
    #[must_use]
    pub fn pixels_per_inch(mut self, pixels_per_inch: f64) -> Self {
        self.size = self.size.opening_resolution(pixels_per_inch);
        self
    }

    /// The points in an inch of the Points and Picas units: 72, or 72.27 for traditional points.
    #[must_use]
    pub fn points_per_inch(mut self, points_per_inch: f64) -> Self {
        self.size = self.size.points_per_inch(points_per_inch);
        self
    }

    /// The unit the width and height open in.
    #[must_use]
    pub fn unit(mut self, unit: UnitKind) -> Self {
        self.size.set_unit(unit);
        self
    }

    /// The unit the resolution opens in.
    #[must_use]
    pub fn resolution_unit(mut self, unit: UnitKind) -> Self {
        self.size.set_resolution_unit(unit);
        self
    }

    /// Whether Resample opens on; the default is on.
    #[must_use]
    pub fn resampling(mut self, on: bool) -> Self {
        self.size.resampling(on);
        self
    }

    /// The method Resample opens with, and returns to when it is turned on again.
    #[must_use]
    pub fn method(mut self, method: Resample) -> Self {
        self.method = method;
        self
    }

    /// Whether Scale Styles opens on.
    #[must_use]
    pub fn scale_styles(mut self, on: bool) -> Self {
        self.scale_styles = on;
        self
    }
}

impl Default for ImageSizeValues {
    /// The values of an empty document, which the dialog refuses to answer with.
    fn default() -> Self {
        ImageSizeValues::new(PixelSize::new(0, 0))
    }
}

impl SizeForm for ImageSizeValues {
    fn pixels(&self) -> PixelSize {
        self.size.pixels()
    }
}

/// Image Size: the width, height and resolution with a unit each, the chain that keeps the proportions, Resample with
/// its method list and Scale Styles, over a readout of the file size and the dimensions.
///
/// - Keys: Tab walks the fields, Enter is OK unless a field owns it, Escape cancels. Holding Alt turns Cancel into
///   Reset, which restores the values from when the dialog opened and keeps the dialog open. Ctrl/Cmd+Z steps the
///   dialog's own settings.
/// - With Resample off the pixel count is fixed: the width and height in pixels or percent are disabled, and a
///   physical size changes the resolution.
/// - OK is refused while a side is under 1 or over `MAX_DOCUMENT_SIDE` pixels.
/// - Values: the `values` binding holds them; the app builds them with [`ImageSizeValues::new`] when it opens the
///   dialog.
#[must_use = "show the dialog with `show`"]
#[derive(crate::contract::Pattern, crate::contract::Props)]
pub struct ImageSize<'a> {
    values: Bind<'a, ImageSizeValues>,
    /// Binds the open state to `open`.
    #[prop(name = "opened")]
    open: Option<Bind<'a, bool>>,
    /// The methods the list offers, in the order of [`Resample::ALL`]; all of them when empty.
    #[prop]
    methods: Vec<Resample>,
    /// The bytes one pixel of the flat image takes, for the file size readout: the mode's colour channels at the
    /// document's depth, no alpha (1/8 for Bitmap, 1 for Indexed).
    #[prop(quantity = "bytes per pixel")]
    bytes_per_pixel: f64,
    /// The held OK of a hosted dialog ([`Hold`]).
    #[prop(name = "hold_ok", vis = "pub(crate)")]
    hold: Hold<ImageSizeValues>,
    /// The app's AI super-resolution models: the Resample list offers them after the regular methods, under their
    /// group headings, as [`Resample::Upscaler`] with their index here.
    #[prop]
    upscalers: Vec<Upscaler>,
    /// The picture of the image the dialog shows beside its fields.
    #[prop]
    preview: Option<egui::load::SizedTexture>,
}

/// Fixed width of the Image Size form column so right-aligned widgets (like the gear icon)
/// line up cleanly with the number + unit fields and never stretch across the viewport.
const FORM_WIDTH: f32 = 450.0;

impl<'a> ImageSize<'a> {
    /// The dialog over `values`.
    pub fn new(values: Bind<'a, ImageSizeValues>) -> Self {
        ImageSize { values, open: None, methods: Vec::new(), bytes_per_pixel: 4.0, hold: Hold::default(), upscalers: Vec::new(), preview: None }
    }

    /// Shows the dialog.
    pub fn show(self, ui: &mut Ui) -> ImageSizeOutput {
        let ImageSize { values, open, methods, bytes_per_pixel, hold, upscalers, preview } = self;
        let _ = preview;
        let kit = Kit::new(ui);
        let mut entries = Resample::entries(kit.words(), &methods);
        let first_method = entries.first().and_then(|entry| entry.value().copied());
        // The AI models after the regular methods, under their group headings, when the list offers every method.
        if methods.is_empty() && !upscalers.is_empty() {
            entries.push(Entry::separator());
            entries.push(Entry::heading(kit.words().ai_upscale.clone()));
            let mut group: Option<&Label> = None;
            for (index, upscaler) in upscalers.iter().enumerate().take(usize::from(u8::MAX)) {
                if group != Some(&upscaler.group) {
                    entries.push(Entry::heading(upscaler.group.clone()));
                    group = Some(&upscaler.group);
                }
                let entry = Entry::new(Resample::Upscaler(index as u8), upscaler.name.clone());
                entries.push(if upscaler.ready { entry } else { entry.disabled_reason(kit.words().ai_not_ready.clone()) });
            }
        }
        let fits: Vec<Entry<Fit>> = std::iter::once(Entry::new(Fit::Original, kit.words().original_size.clone()))
            .chain(std::iter::once(Entry::new(Fit::Custom, kit.words().custom.clone()).enabled(false)))
            .chain(std::iter::once(Entry::separator()))
            .chain(FIT_PRESETS.iter().enumerate().map(|(i, preset)| Entry::new(Fit::Preset(i), preset.label(kit.words()))))
            .collect();
        let dimension_units: Vec<Entry<UnitKind>> = kit.lengths.clone();

        let words = kit.words();
        let title = words.image_size_title.clone();
        show_form(
            ui,
            title,
            open,
            values,
            hold,
            |ui, state| {
                if let (false, Some(first)) = (entries.iter().any(|entry| entry.value() == Some(&state.method)), first_method) {
                    state.method = first;
                }
                ui.allocate_ui_with_layout(
                    egui::vec2(FORM_WIDTH, 0.0),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_width(FORM_WIDTH);
                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 10.0);

                        let (now, original) = (state.size.pixels(), state.size.original());
                        let tone = kit.tone_of(now);
                        let size = kit.file_size(now, bytes_per_pixel);
                        // "(was …)" only once the pixel size differs from the document's.
                        let shown = if now == original {
                            size
                        } else {
                            words.size_was.fill(&[("size", size.as_str()), ("old", kit.file_size(original, bytes_per_pixel).as_str())])
                        };
                        // Image Size, with the settings menu (Scale Styles) at the right edge of the form column.
                        labeled(ui, &words.image_size, None, |ui| {
                            let text = Text::new(shown.clone());
                            match tone {
                                Some(tone) => text.tone(tone).show(ui),
                                None => text.show(ui),
                            };
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let gear = IconButton::new(IconSpec::svg(IconId::new("settings")))
                                    .label(words.settings.clone())
                                    .tooltip(words.settings.clone())
                                    .id_salt("settings")
                                    .show(ui);
                                let items = [Entry::new(true, words.scale_styles.clone()).checked(state.scale_styles).enabled(state.size.is_linked())];
                                if let Some(true) = Menu::new(words.settings.clone()).opened_by(&gear, Trigger::Press).pick(ui, &items).picked {
                                    state.scale_styles = !state.scale_styles;
                                }
                            });
                        });
                        // Dimensions: compact unit dropdown button followed by `1144 px × 1375 px` like Photoshop.
                        labeled(ui, &words.dimensions, None, |ui| {
                            let dim_btn = ui
                                .add_sized(egui::vec2(22.0, 22.0), egui::Button::new("▼"))
                                .on_hover_text(words.dimensions_unit.as_str());
                            let unit_items: Vec<Entry<UnitKind>> = dimension_units
                                .iter()
                                .filter_map(|e| {
                                    e.value().copied().map(|k| Entry::new(k, e.label().clone()).checked(k == state.dimensions_unit))
                                })
                                .collect();
                            if let Some(unit) = Menu::new(words.dimensions_unit.clone()).opened_by(&dim_btn, Trigger::Press).pick(ui, &unit_items).picked {
                                state.dimensions_unit = unit;
                            }
                            ui.add_space(4.0);
                            let text = Text::new(kit.dimensions_in(now, state.dimensions_unit, state.size.pixels_per_inch()));
                            match tone {
                                Some(tone) => text.tone(tone).show(ui),
                                None => text.show(ui),
                            };
                        });
                        kit.refusal(ui, now);

                        labeled(ui, &words.fit_to, None, |ui| {
                            let picked = Select::new(words.fit_to.clone(), Bind::given(state.fit()), &fits).id_salt("fit-to").show(ui);
                            match picked.value().copied() {
                                Some(Fit::Original) => {
                                    state.size.reset();
                                    state.fit = None;
                                }
                                Some(Fit::Preset(index)) => state.apply_fit(index),
                                _ => {}
                            }
                        });
                        ui.add_space(8.0);
                        kit.bracketed_sides(ui, &mut state.size);
                        kit.column_row(ui, &mut state.size, Dimension::Resolution, 'R');
                        ui.add_space(6.0);

                        self::resample_row(ui, &kit, state, &entries);
                        if let Resample::Upscaler(index) = state.method
                            && state.size.is_resampling()
                        {
                            if let Some(upscaler) = upscalers.get(usize::from(index)) {
                                labeled(ui, &Label::from(""), None, |ui| {
                                    ui.add(egui::Label::new(egui::RichText::new(upscaler.description.as_str()).small().weak()).wrap());
                                });
                            }
                            if !(now.width >= original.width && now.height >= original.height && now != original) {
                                labeled(ui, &Label::from(""), None, |ui| {
                                    Text::new(words.ai_enlarges_only.clone()).tone(Tone::Warn).show(ui);
                                });
                            }
                        }
                        if state.size.is_resampling() && state.method == Resample::PreserveDetails {
                            labeled(ui, &words.reduce_noise, None, |ui| {
                                ui.spacing_mut().slider_width = 140.0;
                                let mut noise = state.noise;
                                Slider::new(Bind::bound(&mut noise), 0.0..=100.0).step(1.0).id_salt("noise").show(ui);
                                let typed = NumberField::new(words.reduce_noise.clone(), Bind::given(Some(noise)))
                                    .range(0.0..=100.0)
                                    .id_salt("noise-number")
                                    .show(ui);
                                if let Some(value) = typed.value().copied().flatten() {
                                    noise = value;
                                }
                                ui.label("%");
                                state.noise = noise.clamp(0.0, 100.0).round();
                            });
                        }
                    },
                );

                if !ui.is_sizing_pass() && overlay::drawing_top_modal(ui.ctx()) {
                    let owner = ui.scope_id().with("resample-keys");
                    for (key, method) in Resample::KEYS {
                        let chord = Chord::new(Mods::ALT, key);
                        keys::capture(ui.ctx(), owner, chord);
                        while keys::take_claimed(ui.ctx(), owner, chord) {
                            let offered = |method: &Resample| entries.iter().any(|entry| entry.value() == Some(method));
                            if let Some(method) = method.filter(|method| state.size.is_resampling() && offered(method)) {
                                state.method = method;
                            }
                        }
                    }
                }
            },
            ImageSizeValues::result,
        )
    }
}

/// Resample: the box and the method list on one row, as Photoshop has them.
fn resample_row(ui: &mut Ui, kit: &Kit, state: &mut ImageSizeValues, entries: &[Entry<Resample>]) {
    let words = kit.words();
    ui.horizontal(|ui| {
        let height = ui.spacing().interact_size.y.max(ROW_HEIGHT);
        ui.set_min_height(height);
        ui.allocate_ui_with_layout(egui::vec2(LABEL_WIDTH, height), egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.set_min_width(LABEL_WIDTH);
            let on = Checkbox::new(Bind::given(state.size.is_resampling()))
                .label(Label::from(super::label_text(&words.resample, Some('S'))))
                .id_salt("resample")
                .show(ui);
            if let Some(on) = on.value().copied() {
                state.size.resampling(on);
            }
        });
        ui.add_enabled_ui(state.size.is_resampling(), |ui| {
            let picked = Select::new(words.resample_method.clone(), Bind::given(state.method), entries).id_salt("method").show(ui);
            if let Some(method) = picked.value().copied() {
                state.method = method;
            }
        });
    });
}

/// Builds the dialog over the host-owned values of a [`HostedImageSize`] for one pass.
type Build = dyn for<'b> Fn(Bind<'b, ImageSizeValues>) -> ImageSize<'b> + Send;

/// A hosted Image Size: the `DialogHost` owns the values, and `build` makes the dialog over them each pass. The app
/// opens it with the values of its document and takes the [`ImageSizeResult`] from the host.
///
/// ```ignore
/// host.open(HostedImageSize::new(ImageSizeValues::new(document_size), |values| ImageSize::new(values)));
/// if let Some(DialogResult::Ok(result)) = host.take::<HostedImageSize>() {
///     resize(result);
/// }
/// ```
pub struct HostedImageSize {
    id: DialogId,
    open: bool,
    values: ImageSizeValues,
    build: Box<Build>,
    /// Whether OK files its answer for the host instead of closing ([`held_ok`](HostedImageSize::held_ok)).
    hold: bool,
    /// The OK the host holds back until it answers `answer_ok`.
    held: HeldAnswer<ImageSizeResult>,
    /// The values the host refused the held OK for: the refusal shows until they change.
    refused_at: Option<ImageSizeValues>,
    #[cfg(feature = "testing")]
    facts: crate::testing::StoryOutput,
}

impl HostedImageSize {
    /// The dialog's key: its [`DialogId`] is `dialog_id(KEY)`, so an app finds the open dialog by it.
    pub const KEY: &'static str = "sizing.imageSize";

    /// A dialog opening with `values`; `build` makes it over the values (`ImageSize::new` with its settings).
    pub fn new(values: ImageSizeValues, build: impl for<'b> Fn(Bind<'b, ImageSizeValues>) -> ImageSize<'b> + Send + 'static) -> Self {
        HostedImageSize {
            id: dialog_id(Self::KEY),
            open: true,
            values,
            build: Box::new(build),
            hold: false,
            held: HeldAnswer::new(),
            refused_at: None,
            #[cfg(feature = "testing")]
            facts: crate::testing::StoryOutput::default(),
        }
    }

    /// The values the dialog shows.
    pub fn values(&self) -> &ImageSizeValues {
        &self.values
    }

    /// Makes OK file its answer for the host to take instead of closing: the host checks it and answers with
    /// [`answer_ok`](Self::answer_ok). OK stays disabled until then.
    #[must_use]
    pub fn held_ok(mut self) -> Self {
        self.hold = true;
        self
    }

    /// [`held_ok`](Self::held_ok) for a dialog already open.
    pub fn hold_ok(&mut self) {
        self.hold = true;
    }

    /// The OK filed by a held dialog, once.
    pub fn take_ok(&mut self) -> Option<ImageSizeResult> {
        self.held.take()
    }

    /// The host's answer to the held OK: `Ok` closes the dialog with the held answer in the next pass; `Err` enables
    /// OK again and shows the label under the rows until a value changes. Without a held OK it does nothing.
    pub fn answer_ok(&mut self, answer: Result<(), Label>) {
        if answer.is_err() {
            self.refused_at = Some(self.values.clone());
        }
        self.held.answer(answer);
    }
}

impl StackDialog for HostedImageSize {
    type Result = ImageSizeResult;

    /// Answers what OK answers; `None` while OK is refused (a side out of range). A held dialog files the answer for the
    /// host, as its button does, and answers none; once the host accepted the held answer, it answers that.
    fn confirm(&mut self, _ctx: &egui::Context) -> Option<Self::Result> {
        if self.held.is_accepted() {
            return self.held.finish();
        }
        if self.held.is_waiting() {
            return None;
        }
        let result = size_valid(self.values.pixels()).then(|| self.values.result())?;
        if self.hold {
            self.held.file(result);
            return None;
        }
        Some(result)
    }

    fn held_state(&self) -> Option<HeldOk> {
        self.held.state()
    }

    /// `width`, `height`, `unit` and `widthUnit` (as the size rows show them), `resolution`, `resolutionUnit`,
    /// `resample` (the method, `null` while Resample is off), `constrain` and `scaleStyles`.
    fn json_fields(&self) -> Option<serde_json::Value> {
        let values = &self.values;
        let mut fields = size_json(&values.size);
        fields.insert("resolution".into(), json!(values.size.resolution()));
        fields.insert("resolutionUnit".into(), json!(values.size.resolution_unit()));
        fields.insert("resample".into(), json!(values.size.is_resampling().then_some(values.method)));
        fields.insert("constrain".into(), json!(values.size.is_linked()));
        fields.insert("scaleStyles".into(), json!(values.scale_styles));
        fields.insert("noiseReduction".into(), json!(values.noise));
        Some(serde_json::Value::Object(fields))
    }

    /// Sets a field through the setter its row calls. The chain and Scale Styles refuse as inactive while their
    /// rows are disabled; `resample` takes a method the dialog lists or `null` (Resample off).
    fn set_json_field(&mut self, _ctx: &egui::Context, field: &str, value: serde_json::Value) -> Result<(), String> {
        let methods = (self.build)(Bind::bound(&mut self.values)).methods;
        let values = &mut self.values;
        if let Some(done) = set_size_json(&mut values.size, field, &value) {
            return done;
        }
        let rejects = || FieldRefusal::Rejects(&value).message(field);
        match field {
            "resolution" => {
                let number = value.as_f64().ok_or_else(rejects)?;
                values.size.set_resolution(number);
            }
            "resolutionUnit" => {
                let kind = serde_json::from_value::<UnitKind>(value.clone()).map_err(|_| rejects())?;
                if !values.size.set_resolution_unit(kind) {
                    return Err(rejects());
                }
            }
            "resample" if value.is_null() => values.size.resampling(false),
            "resample" => {
                let method = serde_json::from_value::<Resample>(value.clone()).map_err(|_| rejects())?;
                if !methods.is_empty() && !methods.contains(&method) {
                    return Err(rejects());
                }
                values.size.resampling(true);
                values.method = method;
            }
            "constrain" => {
                let on = value.as_bool().ok_or_else(rejects)?;
                if !values.size.is_resampling() {
                    return Err(FieldRefusal::Inactive.message(field));
                }
                values.size.lock(on);
            }
            "noiseReduction" => {
                let number = value.as_f64().filter(|n| n.is_finite() && (0.0..=100.0).contains(n)).ok_or_else(rejects)?;
                values.noise = number;
            }
            "scaleStyles" => {
                let on = value.as_bool().ok_or_else(rejects)?;
                if !values.size.is_linked() {
                    return Err(FieldRefusal::Inactive.message(field));
                }
                values.scale_styles = on;
            }
            _ => return Err(FieldRefusal::Unknown.message(field)),
        }
        Ok(())
    }

    fn id(&self) -> DialogId {
        self.id
    }

    fn show(&mut self, ui: &mut Ui, _: &DialogStack) -> Option<DialogResult<ImageSizeResult>> {
        let finish = self.held.is_accepted();
        let hold = Hold {
            on: self.hold,
            finish,
            waiting: self.held.is_waiting(),
            refusal: self.held.refusal().zip(self.refused_at.as_ref()).map(|((reason, _), at)| (reason.clone(), at.clone())),
        };
        let mut shown = (self.build)(Bind::bound(&mut self.values)).hold_ok(hold).opened(Bind::bound(&mut self.open)).show(ui);
        #[cfg(feature = "testing")]
        {
            self.facts = crate::contract::Outcome::story_facts(&shown);
        }
        if let Some(result) = shown.held.take() {
            self.held.file(result);
        }
        if self.refused_at.as_ref().is_some_and(|at| *at != self.values) {
            self.refused_at = None;
            self.held.clear_refusal();
        }
        // The host accepted the held answer: the pass that closes the dialog answers it.
        if finish && shown.result.is_none() && matches!(shown.closed, Some(CloseReason::Activated)) {
            return Some(self.held.finish().map_or(DialogResult::Cancel, DialogResult::Ok));
        }
        shown.hosted()
    }

    fn key(&self) -> Option<&str> {
        Some(Self::KEY)
    }

    #[cfg(feature = "testing")]
    fn story_facts(&self) -> crate::testing::StoryOutput {
        self.facts.clone()
    }
}
