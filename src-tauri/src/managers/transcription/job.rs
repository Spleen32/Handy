//! Background transcription, always chunked: chunks are the unit of
//! progress, of yielding to dictation, and of retry.

use anyhow::Result;
use log::{debug, info, warn};
use std::time::Instant;
use transcribe_cpp::Transcript;

use super::{
    agreed_language, engine_error, post_process_transcription_text, real_time_factor, BatchContext,
    TranscriptionManager,
};
use crate::audio_toolkit::chunking::Chunker;
use crate::engine_supervisor::EngineError;
use crate::managers::audio::create_detector;
use crate::speakers::{self, SpeakerLine, SpeakerTurns, TimedText};
use std::collections::BTreeMap;

/// A background transcription's result: its text and language, and, when
/// speaker turns were given, its speaker-labelled lines and the speakers'
/// known names (`text` is then those lines rendered as "Name: ...").
pub struct ChunkedTranscription {
    pub text: String,
    pub language: Option<super::LanguageDecision>,
    pub speaker_lines: Option<Vec<SpeakerLine>>,
    pub speaker_names: Option<BTreeMap<u32, String>>,
}

/// The timed pieces of one chunk's transcript on the file's timeline: its
/// words, else its segments, else the whole chunk.
fn timed_pieces(t: &Transcript, offset_ms: i64, len_ms: i64) -> Vec<TimedText> {
    let shift = |t0: i64, t1: i64, text: &str| TimedText {
        t0_ms: offset_ms + t0,
        t1_ms: offset_ms + t1.max(t0),
        text: text.to_string(),
    };
    if !t.words.is_empty() {
        t.words
            .iter()
            .map(|w| shift(w.t0_ms, w.t1_ms, &w.text))
            .collect()
    } else if !t.segments.is_empty() {
        t.segments
            .iter()
            .map(|s| shift(s.t0_ms, s.t1_ms, &s.text))
            .collect()
    } else {
        vec![shift(0, len_ms, &t.text)]
    }
}

/// Tries per chunk when a dictation's cancel interrupts it.
const MAX_CHUNK_ATTEMPTS: usize = 3;

/// Audio handed to the chunker at a time: the first chunk is transcribed
/// without scoring the whole file first. Cuts match the whole-file plan (a
/// rare short blip at a feed boundary can nudge one within its pause).
const FEED_SAMPLES: usize = 60 * 16_000;

/// What a background transcription asks of whoever runs it.
pub trait ChunkControl {
    /// Called before each feed to the chunker and before each chunk is
    /// decoded. Blocks while dictation is using the engine; `false` stops the
    /// transcription.
    fn proceed(&self) -> bool;
    /// `done` of `total` samples are transcribed.
    fn progress(&self, done: usize, total: usize);
}

impl TranscriptionManager {
    /// Transcribe `audio` chunk by chunk with the selected model, one
    /// paragraph per chunk, or with `who` (who spoke when), one paragraph
    /// per speaker change. `None` if `control` stopped it.
    pub fn transcribe_in_chunks(
        &self,
        audio: Vec<f32>,
        control: &dyn ChunkControl,
        who: Option<&SpeakerTurns>,
    ) -> Result<Option<ChunkedTranscription>> {
        let started = Instant::now();
        let total = audio.len();
        if total == 0 {
            return Ok(Some(ChunkedTranscription {
                text: String::new(),
                language: None,
                speaker_lines: None,
                speaker_names: None,
            }));
        }
        let who = who.filter(|who| !who.turns.is_empty());

        self.touch_activity();
        self.initiate_model_load(false);
        // Read once: the model can't change until the job ends.
        let BatchContext {
            settings,
            active_model,
            setup,
            ..
        } = self.batch_context(&audio)?;

        let backend = settings.vad_backend;
        let app_handle = self.app_handle.clone();
        let mut chunker = Chunker::new(Box::new(move || create_detector(backend, &app_handle)));
        let mut pieces = audio.chunks(FEED_SAMPLES);

        let mut transcripts: Vec<Transcript> = Vec::new();
        let mut pieces_timed: Vec<TimedText> = Vec::new();
        let mut done = 0;
        control.progress(done, total);
        loop {
            // Scoring waits out dictation too, and stops on cancel.
            if !control.proceed() {
                return Ok(None);
            }
            let (chunks, last) = match pieces.next() {
                Some(piece) => (chunker.push(piece), false),
                None => (chunker.finish(), true),
            };
            for chunk in chunks {
                let len = chunk.len();
                let mut attempts = 0;
                let transcript = loop {
                    if !control.proceed() {
                        return Ok(None);
                    }
                    attempts += 1;
                    // A fresh mark per chunk: a dictation's cancel stops only
                    // the chunk it caught, which is then tried again.
                    let mark = self.engine.cancel_mark();
                    match self.run_batch(mark, chunk.clone(), &setup.run_options, &active_model) {
                        Ok(transcript) => break transcript,
                        Err(EngineError::Cancelled) if attempts < MAX_CHUNK_ATTEMPTS => {
                            warn!("A background chunk was cancelled; trying it again");
                        }
                        Err(e) => return Err(engine_error(e)),
                    }
                };
                if who.is_some() {
                    let ms = |samples: usize| (samples as i64) * 1000 / 16_000;
                    pieces_timed.extend(timed_pieces(&transcript, ms(done), ms(len)));
                }
                transcripts.push(transcript);
                done += len;
                control.progress(done, total);
            }
            if last {
                break;
            }
        }

        debug!("Transcribed {} chunks in the background", transcripts.len());
        let agreed = agreed_language(&transcripts);
        let language = setup.spoken_language(agreed.as_deref());

        if let Some(who) = who {
            let output_language = setup.output_language(&settings, agreed);
            let (mut lines, names) = speakers::assign(&pieces_timed, who);
            for line in &mut lines {
                line.text = post_process_transcription_text(
                    std::mem::take(&mut line.text),
                    &settings,
                    setup.custom_words_prompted(),
                    &output_language,
                    &setup.languages,
                );
            }
            lines.retain(|line| !line.text.trim().is_empty());
            info!(
                "Labelled {:.1}s of audio as {} speaker lines in {:.1}s",
                total as f64 / 16_000.0,
                lines.len(),
                started.elapsed().as_secs_f64()
            );
            return Ok(Some(ChunkedTranscription {
                text: speakers::render(&lines, &names),
                language: Some(language),
                speaker_lines: Some(lines),
                speaker_names: Some(names),
            }));
        }

        let paragraphs: Vec<String> = transcripts
            .into_iter()
            .map(|t| {
                let output_language = setup.output_language(&settings, t.language);
                post_process_transcription_text(
                    t.text,
                    &settings,
                    setup.custom_words_prompted(),
                    &output_language,
                    &setup.languages,
                )
            })
            .filter(|p| !p.trim().is_empty())
            .collect();

        let elapsed_secs = started.elapsed().as_secs_f64();
        let audio_secs = total as f64 / 16_000.0;
        info!(
            "Background transcription of {:.1}s of audio in {} paragraphs took {:.1}s ({:.1}x real time)",
            audio_secs,
            paragraphs.len(),
            elapsed_secs,
            real_time_factor(audio_secs, elapsed_secs)
        );
        Ok(Some(ChunkedTranscription {
            text: paragraphs.join("\n\n"),
            language: Some(language),
            speaker_lines: None,
            speaker_names: None,
        }))
    }
}
