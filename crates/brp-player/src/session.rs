//! What opening does to a player window: a new video starts without effects and with
//! OpenColorIO off; a project brings its own (DESIGN.md §9b). Questions and warnings are
//! drawn in the player window (`Prompt`): nothing changes until they are answered.

use crate::player::DeintMode;
use crate::project::{self, FileRef, Project};
use crate::ui::Action;
use crate::{settings, Win};
use brp_media::Source;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The project open in the window.
pub struct OpenProject {
    pub path: PathBuf,
    /// As it is on disk.
    pub saved: Project,
    /// Different from `saved` (refreshed each frame).
    pub modified: bool,
}

impl OpenProject {
    pub fn name(&self) -> String {
        self.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    }
}

/// The user's own choices a project stands in for: back with the next video, and what
/// Settings keeps meanwhile.
#[derive(Clone)]
pub struct Base {
    pub deint: (DeintMode, bool),
    pub ocio_custom: Option<String>,
}

/// What is done once an unsaved project was asked about.
pub enum Then {
    Open(String),
    Close,
}

pub enum PromptKind {
    Notice,
    /// Save the project's changes first? (Save, Don't save, Cancel.)
    Unsaved(Then),
    /// The project's video is not where it was (Locate…, Cancel).
    Relink(Box<Project>, PathBuf),
}

/// A question or message over the player window.
pub struct Prompt {
    pub kind: PromptKind,
    pub title: String,
    pub text: String,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Answer {
    Yes,
    No,
    Cancel,
}

/// Opened once the window shows its first picture (a message may be needed).
pub enum Pending {
    Project(String),
    /// State from before a restart (`--restore=`).
    Restore(PathBuf),
}

/// The state a restart (an update) hands to the new player.
fn restart_file() -> PathBuf {
    let base = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    base.join("BRP Player").join(format!("restart.{}", project::EXT))
}

/// A window's settings as they are kept: the user's own where a project stands in.
pub fn kept(s: &mut settings::Settings, base: Option<&Base>) {
    if let Some(b) = base {
        (s.deint_mode, s.field_rate) = b.deint;
        s.ocio_custom = b.ocio_custom.clone();
    }
}

impl Win {
    /// Open a video, a picture or a project, as the user asked.
    pub(crate) fn open_path(&mut self, path: &str) {
        let same = !project::is_project(path) && self.ui.media_path.as_deref().is_some_and(|m| project::same_path(m, path));
        if !same && self.unsaved() {
            self.ask_unsaved(Then::Open(path.to_string()));
        } else {
            self.open_now(path);
        }
        self.window.request_redraw();
    }

    fn open_now(&mut self, path: &str) {
        if project::is_project(path) {
            self.open_project(path);
            return;
        }
        self.player.open(path);
        let Some(now) = self.player.source.as_ref().map(|s| s.info.path.clone()) else { return };
        // The same file again: its effects and colour stay.
        if !self.ui.media_path.as_deref().is_some_and(|m| project::same_path(m, &now)) {
            if self.reset_look() {
                self.ui.toast(self.ui.lang.t("look_reset"));
            }
            self.ui.media_path = Some(now);
        }
    }

    /// No effects, OpenColorIO off, no project. True if something was on.
    fn reset_look(&mut self) -> bool {
        if let Some(b) = self.ui.base.take() {
            (self.player.deint_mode, self.player.field_rate) = b.deint;
            self.set_ocio_config(b.ocio_custom);
        }
        self.ui.project = None;
        self.ui.ocio_check = false;
        let fx = self.player.fx.reset();
        self.ui.ocio.reset(&self.ui.settings) || fx
    }

    fn set_ocio_config(&mut self, config: Option<String>) {
        if self.ui.settings.ocio_custom != config {
            self.ui.ocio.set_custom(config.as_ref().map(PathBuf::from));
            self.ui.settings.ocio_custom = config;
        }
    }

    /// The window as a project (None: no video).
    fn capture(&self) -> Option<Project> {
        let src = self.player.source.as_ref()?;
        let p = &self.player;
        let path = &src.info.path;
        let path = if path.contains("://") { path.clone() } else { std::path::absolute(path).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| path.clone()) };
        Some(Project {
            video: FileRef::new(&path),
            layer: src.info.layers.get(src.info.layer).filter(|_| src.info.layers.len() > 1).map(|(n, _)| n.clone()),
            effects: p.fx.to_json(),
            bypass: p.fx.bypass,
            ocio: self.ui.ocio.state(&self.ui.settings),
            config: None,
            in_point: (p.in_point > 0).then_some(p.in_point),
            out_point: (p.out_point != i64::MAX).then_some(p.out_point),
            position: p.current,
            deint: Some((p.deint_mode, p.field_rate)),
            session: None,
        })
    }

    /// The open project has changes not saved.
    pub(crate) fn unsaved(&self) -> bool {
        self.ui.project.as_ref().is_some_and(|p| self.capture().is_some_and(|now| !now.same_work(&p.saved)))
    }

    pub(crate) fn ask_unsaved(&mut self, then: Then) {
        let l = self.ui.lang;
        let name = self.ui.project.as_ref().map(OpenProject::name).unwrap_or_default();
        self.ui.prompt = Some(Prompt { kind: PromptKind::Unsaved(then), title: format!("{} {name}", l.t("proj_unsaved")), text: l.t("proj_unsaved_text").into() });
        self.window.request_redraw();
    }

    /// A message to be closed. Adds to one already shown.
    fn notice(&mut self, title: &str, text: String) {
        match &mut self.ui.prompt {
            Some(p) if matches!(p.kind, PromptKind::Notice) && p.title == title => p.text += &format!("\n\n{text}"),
            _ => self.ui.prompt = Some(Prompt { kind: PromptKind::Notice, title: title.into(), text }),
        }
        self.window.request_redraw();
    }

    fn open_project(&mut self, path: &str) {
        let l = self.ui.lang;
        let path = std::path::absolute(path).unwrap_or_else(|_| PathBuf::from(path));
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match Project::load(&path) {
            Ok(p) => match p.video.find(&project::folder(&path)) {
                Some(v) => self.show_project(p, Some(path), v, false),
                None => {
                    let text = format!("{}\n{}", l.t("proj_video_missing"), p.video.path);
                    self.ask_relink(p, path, text);
                }
            },
            Err(e) => {
                log::error!("project {}: {e:?}", path.display());
                if !path.exists() {
                    self.ui.settings.remove_recent(&path.to_string_lossy());
                    self.ui.recent_changed = true;
                }
                self.notice(&format!("{}: {name}", l.t("proj_open_failed")), e.text(l));
            }
        }
    }

    fn ask_relink(&mut self, p: Project, path: PathBuf, text: String) {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        log::warn!("project {}: {}", path.display(), text.replace('\n', " "));
        self.ui.prompt = Some(Prompt { kind: PromptKind::Relink(Box::new(p), path), title: name, text });
        self.window.request_redraw();
    }

    /// Show project `p` with the video at `video`. `path`: its file (None: a restart).
    /// Nothing changes if the video cannot be opened (another one can be picked).
    fn show_project(&mut self, p: Project, path: Option<PathBuf>, video: String, relinked: bool) {
        let l = self.ui.lang;
        let t = Instant::now();
        let src = if brp_media::exr_seq::is_exr(&video) { Source::open_exr(&video, p.layer.as_deref()) } else { Source::open(&video) };
        let src = match src {
            Ok(s) => s,
            Err(e) => {
                log::error!("project video {video}: {e:#}");
                if let Some(path) = path {
                    self.ask_relink(p, path, format!("{}\n{video}\n{e:#}", l.t("proj_video_bad")));
                }
                return;
            }
        };
        let layer_gone = p.layer.clone().filter(|n| !src.info.layers.iter().any(|(x, _)| x == n));
        let dir = path.as_deref().map(project::folder).unwrap_or_default();
        self.player.install(src, t);
        self.reset_look();
        self.ui.media_path = self.player.source.as_ref().map(|s| s.info.path.clone());
        self.ui.base = Some(Base { deint: (self.player.deint_mode, self.player.field_rate), ocio_custom: self.ui.settings.ocio_custom.clone() });
        if let Some(d) = p.deint {
            (self.player.deint_mode, self.player.field_rate) = d;
        }
        let mut problems = Vec::new();
        let missing = self.player.fx.load_json(&p.effects);
        self.player.fx.set_bypass(p.bypass);
        if !missing.is_empty() {
            problems.push(format!("{}\n{}", l.t("proj_fx_missing"), missing.join("\n")));
        }
        if let Some(n) = layer_gone {
            problems.push(format!("{}\n{n}", l.t("proj_layer_missing")));
        }
        // A config that is gone is set all the same: the Color panel says so, and
        // saving keeps where it was.
        if let Some(c) = &p.config {
            let found = c.find(&dir);
            if found.is_none() {
                problems.push(format!("{}\n{}", l.t("proj_ocio_config_missing"), c.path));
            }
            self.set_ocio_config(Some(found.unwrap_or_else(|| c.path.clone())));
        }
        self.ui.ocio.restore(&p.ocio);
        // The choices are checked once the configs are loaded (`check_ocio`).
        self.ui.ocio_check = true;
        // In a clip shorter than the project's: its own range.
        let last = self.player.last_frame();
        let start = p.in_point.filter(|f| last == 0 || *f < last).unwrap_or(0);
        self.player.in_point = start;
        self.player.out_point = p.out_point.filter(|f| *f > start).unwrap_or(i64::MAX);
        let playing = p.session.as_ref().is_some_and(|s| s["playing"] == true);
        self.player.pause();
        self.player.seek(p.position);
        if playing {
            self.player.play();
        }
        if let Some(path) = path {
            // Compared from now on with what it became here, so shaders that are gone
            // do not count as the user's changes; another video does.
            if let Some(mut saved) = self.capture() {
                if relinked {
                    saved.video = p.video.clone();
                }
                self.ui.settings.add_recent(&path.to_string_lossy());
                self.ui.recent_changed = true;
                log::info!("project {} opened: {} effects, OCIO {}{}", path.display(), saved.effects.len(), if saved.ocio.enabled { "on" } else { "off" }, if relinked { ", video relinked" } else { "" });
                self.ui.project = Some(OpenProject { path, saved, modified: relinked });
            }
            self.ui.toast(l.t(if relinked { "proj_relinked" } else { "proj_opened" }));
        }
        if !problems.is_empty() {
            log::warn!("project: {}", problems.join("; ").replace('\n', " "));
            self.notice(l.t("proj_problems"), problems.join("\n\n"));
        }
    }

    /// Once the configs of a project just opened are loaded: say which of its OCIO
    /// choices they lack, or what failed.
    pub(crate) fn check_ocio(&mut self) {
        if !self.ui.ocio_check {
            return;
        }
        let Some(lib) = self.ui.ocio.loaded() else { return };
        if self.ui.ocio.busy() {
            return;
        }
        self.ui.ocio_check = false;
        let l = self.ui.lang;
        let mut v = Vec::new();
        let missing = self.ui.ocio.missing(&lib);
        if !missing.is_empty() {
            v.push(format!("{}\n{}", l.t("proj_ocio_missing"), missing.join("\n")));
        }
        v.extend(self.ui.ocio.error.clone());
        if !v.is_empty() {
            log::warn!("project OCIO: {}", v.join("; ").replace('\n', " "));
            self.notice(l.t("proj_problems"), v.join("\n\n"));
        }
    }

    /// Save to `path`. True if it was.
    pub(crate) fn save_project_to(&mut self, path: PathBuf) -> bool {
        let l = self.ui.lang;
        let Some(p) = self.capture() else { return false };
        match p.save(&path) {
            Ok(()) => {
                log::info!("project saved: {}", path.display());
                self.ui.settings.add_recent(&path.to_string_lossy());
                self.ui.recent_changed = true;
                self.ui.project = Some(OpenProject { path, saved: p, modified: false });
                self.ui.toast(l.t("proj_saved"));
                true
            }
            Err(e) => {
                log::error!("saving project {}: {e}", path.display());
                self.notice(l.t("proj_save_failed"), format!("{}\n{e}", path.display()));
                false
            }
        }
    }

    fn save_project_as(&mut self) {
        let Some(p) = self.capture() else { return };
        let l = self.ui.lang;
        let video = Path::new(&p.video.path);
        let (dir, name) = match &self.ui.project {
            Some(o) => (project::folder(&o.path), o.name()),
            None => (video.parent().map(Path::to_path_buf).unwrap_or_default(), video.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()),
        };
        let mut d = rfd::FileDialog::new().set_parent(&*self.window).set_title(l.t("proj_save_as_title")).add_filter(l.t("proj_files"), &[project::EXT]).set_file_name(format!("{name}.{}", project::EXT));
        if dir.is_dir() {
            d = d.set_directory(dir);
        }
        if let Some(mut to) = d.save_file() {
            if !project::is_project(&to.to_string_lossy()) {
                let mut n = to.file_name().unwrap_or_default().to_os_string();
                n.push(format!(".{}", project::EXT));
                to.set_file_name(n);
            }
            self.save_project_to(to);
        }
    }

    /// A file dialog for a video, starting near `near` (else in `dir`).
    fn pick_video(&self, title: &str, near: &str, dir: &Path) -> Option<String> {
        let l = self.ui.lang;
        let mut d = rfd::FileDialog::new().set_parent(&*self.window).set_title(title).add_filter(l.t("files_media"), &crate::media_exts()).add_filter("*", &["*"]);
        // The closest folder of the original place that is still there (no drive's root).
        let near = Path::new(near).ancestors().skip(1).find(|a| a.is_dir() && a.parent().is_some_and(|p| !p.as_os_str().is_empty())).unwrap_or(dir);
        if near.is_dir() {
            d = d.set_directory(near);
        }
        d.pick_file().map(|p| p.to_string_lossy().into_owned())
    }

    pub(crate) fn project_action(&mut self, a: Action) {
        let l = self.ui.lang;
        match a {
            Action::OpenPath(path) => self.open_path(&path),
            Action::OpenProject => {
                let was_playing = self.player.playing;
                self.player.pause();
                let mut d = rfd::FileDialog::new().set_parent(&*self.window).set_title(l.t("proj_open_title")).add_filter(l.t("proj_files"), &[project::EXT]);
                let dir = self.ui.project.as_ref().map(|p| p.path.clone()).or_else(|| self.ui.settings.recent_projects.first().map(PathBuf::from)).map(|p| project::folder(&p));
                if let Some(dir) = dir.filter(|d| d.is_dir()) {
                    d = d.set_directory(dir);
                }
                match d.pick_file() {
                    Some(p) => self.open_path(&p.to_string_lossy()),
                    None if was_playing => self.player.play(),
                    None => {}
                }
            }
            Action::SaveProject => match self.ui.project.as_ref().map(|p| p.path.clone()) {
                Some(p) => {
                    self.save_project_to(p);
                }
                None => self.save_project_as(),
            },
            Action::SaveProjectAs => self.save_project_as(),
            // Another video under the project's settings.
            Action::ProjectVideo => {
                let near = self.ui.media_path.clone().unwrap_or_default();
                let Some(v) = self.pick_video(l.t("proj_video_title"), &near, Path::new("")) else { return };
                let t = Instant::now();
                match Source::open(&v) {
                    Ok(s) => {
                        self.player.install(s, t);
                        self.ui.media_path = Some(v);
                    }
                    Err(e) => self.notice(l.t("error_open"), format!("{v}\n{e:#}")),
                }
            }
            Action::Prompt(answer) => {
                let Some(p) = self.ui.prompt.take() else { return };
                match (p.kind, answer) {
                    (PromptKind::Relink(proj, path), Answer::Yes) => {
                        let name = project::file_name(&proj.video.path).unwrap_or_default();
                        let pick = self.pick_video(&format!("{}: {name}", l.t("proj_relink_title")), &proj.video.path, &project::folder(&path));
                        match pick {
                            Some(v) => self.show_project(*proj, Some(path), v, true),
                            None => self.ui.toast(l.t("proj_cancelled")),
                        }
                    }
                    (PromptKind::Relink(..), _) => self.ui.toast(l.t("proj_cancelled")),
                    (PromptKind::Unsaved(then), Answer::Yes | Answer::No) => {
                        let go = answer == Answer::No || self.ui.project.as_ref().map(|p| p.path.clone()).is_some_and(|p| self.save_project_to(p));
                        match then {
                            _ if !go => {}
                            Then::Open(path) => self.open_now(&path),
                            Then::Close => {
                                self.close = true;
                                self.close_confirmed = true;
                            }
                        }
                    }
                    (PromptKind::Unsaved(_) | PromptKind::Notice, _) => {}
                }
            }
            _ => {}
        }
        self.window.request_redraw();
    }

    /// Something to open since before the window was ready.
    pub(crate) fn open_pending(&mut self) {
        match self.pending.take() {
            Some(Pending::Project(p)) => self.open_path(&p),
            Some(Pending::Restore(file)) => {
                let loaded = Project::load(&file);
                let _ = std::fs::remove_file(&file);
                match loaded {
                    Ok(p) => {
                        let session = p.session.clone().unwrap_or_default();
                        let video = p.video.path.clone();
                        self.show_project(p, None, video, false);
                        let path = session["project"].as_str().map(PathBuf::from);
                        if let (Some(path), Ok(saved)) = (path, Project::from_json(&session["saved"])) {
                            self.ui.project = Some(OpenProject { path, saved, modified: false });
                        }
                    }
                    Err(e) => log::error!("restart state {}: {e:?}", file.display()),
                }
            }
            None => {}
        }
    }

    /// Arguments for the player that takes this one's place (after an update): what is
    /// open and how it looks goes with them.
    pub(crate) fn restart_args(&self) -> Vec<String> {
        let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("--restore=")).collect();
        let Some(mut p) = self.capture() else { return args };
        let file = restart_file();
        p.session = Some(serde_json::json!({
            "playing": self.player.playing,
            "project": self.ui.project.as_ref().map(|p| p.path.to_string_lossy()),
            "saved": self.ui.project.as_ref().map(|p| p.saved.to_json(&project::folder(&p.path))),
        }));
        if let Err(e) = p.save(&file) {
            log::error!("restart state: {e}");
            return args;
        }
        // Instead of the file it was started with.
        args.into_iter().filter(|a| a.starts_with("--") && !a.starts_with("--fx=") && !a.starts_with("--frame=")).chain([format!("--restore={}", file.display())]).collect()
    }
}
