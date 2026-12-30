package org.stemflow.app

/** The Rust core (android/core): separator + streaming ("engine") and mixer + limiter. */
object Native {
    init {
        // Order matters: the core links against LiteRT (2.x, core built with the
        // `litert2` feature). The accelerator is opened by LiteRT itself when a model
        // is compiled for the GPU; loading it here first makes a missing file fail early.
        System.loadLibrary("LiteRt")
        System.loadLibrary("LiteRtClGlAccelerator")
        System.loadLibrary("stemflow_core")
    }

    const val GPU_FP16 = 2

    /** Our stderr, which Android throws away, as a pipe: its read end, or -1. */
    @JvmStatic external fun stderrPipe(): Int

    @JvmStatic external fun engineNew(path: String, gpu: Int, hop: Float, lookahead: Float, xfade: Float): Long
    @JvmStatic external fun engineFree(h: Long)
    @JvmStatic external fun engineHop(h: Long): Int
    @JvmStatic external fun engineDelay(h: Long): Int
    /** Stems a model can play besides its target (src/stream.rs MAX_EXTRAS). */
    const val MAX_EXTRAS = 7
    /** One hop in; that hop's target, band and a multi-stem model's other stems out
     *  (`extras`: MAX_EXTRAS hops back to back). The model's seconds, 0 if it wasn't
     *  needed. Feed silence too: it brings out the end of what played before it. */
    @JvmStatic external fun engineProcess(h: Long, input: FloatArray, bass: FloatArray, band: FloatArray, extras: FloatArray): Float
    /** A model file's Stem picker entry from the core (src/models.rs): `name` without
     *  `_<samples>.tflite`. [stem key, label, menu rank, the stems in order...]; throws
     *  for a name that isn't a model's. */
    @JvmStatic external fun modelStem(name: String): Array<String>
    /** Stems per run: 1, or more for bass + vocals, ... */
    @JvmStatic external fun engineStems(h: Long): Int
    @JvmStatic external fun mixerNew(): Long
    @JvmStatic external fun mixerMix(
        h: Long, bass: FloatArray, band: FloatArray, extras: FloatArray, extraCount: Int, pos: Int, block: Int, ahead: Int,
        plain: Boolean, out: FloatArray,
    )

    // The mix (src/mixer.rs), shared with the desktop: a strip per instrument that's
    // split out, and the model that splits them (android/core/src/mix.rs).
    /** The models there are (`files`, without .tflite), and the first time the mix as it
     *  was left in `dir`; without one, model `first` and the settings in `lines`. */
    @JvmStatic external fun mixInit(dir: String, files: Array<String>, first: String, lines: Array<String>)
    /** A panel line ("mix mute bass on"): null, or why it can't be done. */
    @JvmStatic external fun mixLine(line: String): String?
    @JvmStatic external fun mixSnap(name: String)
    /** The panel as JSON; `info`: its small print. */
    @JvmStatic external fun mixPanel(info: String): String
    @JvmStatic external fun mixDescribe(): String
    /** The id of the model playing, or to start with ("" for none). */
    @JvmStatic external fun mixModel(): String
    /** Off: the model asked for is the one to start with. */
    @JvmStatic external fun mixSettle()
    /** On: the model to load now, or null; then how that went. */
    @JvmStatic external fun mixTake(): String?
    @JvmStatic external fun mixSwitched(id: String)
    @JvmStatic external fun mixFailed(id: String, why: String)

    // How far behind the speaker is and the dropouts heard (src/pace.rs), as on the
    // desktop. The player thread's; times are System.nanoTime().
    /** For a speaker buffer of `device` frames; the counts start afresh. */
    @JvmStatic external fun paceNew(device: Int): Long
    @JvmStatic external fun paceFree(h: Long)
    /** Stems for the player, `trail` frames behind an input whose newest was captured `at`.
     *  `fresh`: the first since a model switch or the like, so waiting was no dropout. */
    @JvmStatic external fun paceArrived(h: Long, frames: Int, at: Long, trail: Int, fresh: Boolean)
    /** Right before writing `out`: its first stem frame (-1: a loop) and the frames still to
     *  be heard before it (-1: not looked up). Seconds of dropout just before it, or 0. */
    @JvmStatic external fun paceWrite(h: Long, now: Long, out: FloatArray, live: Long, queued: Long): Float
    @JvmStatic external fun paceWritten(h: Long, now: Long)
    /** Seconds behind, as last measured (0: not yet), and the dropouts since the start. */
    @JvmStatic external fun paceLag(): Float
    @JvmStatic external fun paceDropouts(): Int

    // Looping (src/looper.rs): the last minutes of stems, bars found by Beat This!.
    @JvmStatic external fun looperNew(model: String, threads: Int): Long
    @JvmStatic external fun looperFree(h: Long)
    /** `extras`: `extraCount` stems back to back, each as long as `bass`. */
    @JvmStatic external fun looperPush(h: Long, bass: FloatArray, band: FloatArray, extras: FloatArray, extraCount: Int)
    /** Blocks for the analysis; throws if no beat was found. */
    @JvmStatic external fun looperFind(h: Long, press: Long, bars: Int, meter: Int, feel: Float, bpm: Float = 0f)
    @JvmStatic external fun looperRead(
        h: Long, bass: FloatArray, band: FloatArray, extras: FloatArray, click: FloatArray, n: Int, advance: Int,
    ): Long
    /** Before each block's looperRead: the live stream is at frame `live` with `avail` waiting.
     *  How many of those to drop: they pass unheard while a loop plays or after a pause. */
    @JvmStatic external fun looperFollow(h: Long, live: Long, avail: Int, block: Int): Int
    /** op: 0 back to live (on from the loop), 8 straight to live, 1 play, 2 shift a beats, 3 ends = beats a..b, 4 a bars, 5 beat a is bar 1,
     *  6 click a != 0, 7 re-decode with meter a and feel f */
    @JvmStatic external fun looperEdit(h: Long, op: Int, a: Int, b: Int, f: Float)
    @JvmStatic external fun looperView(h: Long, bins: Int): FloatArray
    /** Re-separate the loop with `engine`'s model (after a switch); blocks for seconds. */
    @JvmStatic external fun looperRestem(h: Long, engine: Long, full: Boolean = true): Boolean
    @JvmStatic external fun looperTotal(h: Long): Long
    /** [start, end, bar 1, beats per bar, bars, feel] in buffer frames; empty without a loop */
    @JvmStatic external fun looperTimes(h: Long): DoubleArray
    @JvmStatic external fun looperSetTimes(h: Long, start: Double, end: Double, bar1: Double)
    @JvmStatic external fun looperGrid(h: Long): DoubleArray
    @JvmStatic external fun looperRecent(h: Long): FloatArray
    @JvmStatic external fun looperNudge(h: Long, da: Int, db: Int): Boolean
    @JvmStatic external fun looperMarkPlain(h: Long, n: Int)
    @JvmStatic external fun looperMarkGap(h: Long, from: Long, to: Long)
    @JvmStatic external fun looperContinuous(h: Long, from: Long, to: Long): Boolean
    @JvmStatic external fun looperPlainNow(h: Long): Boolean
    @JvmStatic external fun looperNeedsStems(h: Long): Boolean
    @JvmStatic external fun engineReset(h: Long)
    @JvmStatic external fun looperRefresh(h: Long): Boolean
    @JvmStatic external fun looperLay(h: Long, beats: DoubleArray, a: Int, b: Int, one: Int, meter: Int, bpm: Float, feel: Float)
    @JvmStatic fun looperIsPlaying(h: Long) = looperView(h, 1).let { it.isNotEmpty() && it[0] > 0f }

    // The loop deck (src/loopdeck), shared with the desktop: what a loop does, and the
    // panel the Loops screen draws. It takes over a looper from looperNew.
    @JvmStatic external fun deckNew(looper: Long, source: DeckSource, dir: String, meter: Int, feel: Float): Long
    @JvmStatic external fun deckFree(h: Long)
    /** The input as it comes in (`len` interleaved stereo samples): that the player was
     *  paused or played is noticed by its sound, at once. */
    @JvmStatic external fun deckHear(h: Long, x: FloatArray, len: Int)
    /** The looper's handle, for the looper* calls (valid until deckFree). */
    @JvmStatic external fun deckLooper(h: Long): Long
    /** A panel line ("loop 4", "loop move 0 4", ...): null, or why it isn't a command. */
    @JvmStatic external fun deckCommand(h: Long, line: String): String?
    /** The loop's state as JSON (src/loopdeck/mod.rs `State`, plus beat_meter, beat_feel). */
    @JvmStatic external fun deckState(h: Long): String
    /** The loop panel as JSON (src/loopdeck/panel.rs). */
    @JvmStatic external fun deckPanel(h: Long): String
    /** The panel while looping is off: the saved loops and the options. */
    @JvmStatic external fun panelIdle(
        dir: String, meter: Int, feel: Float, speed: Float, semis: Float, keepPitch: Boolean, click: Boolean, stemsOnly: Boolean,
    ): String
    /** The message for a panel's "loop share ..." line (src/share.rs), or null. */
    @JvmStatic external fun shareText(dir: String, line: String): String?
    /** Sync the saved loops with the devices paired with while `active`, as `name` to them. */
    @JvmStatic external fun syncActive(dir: String, name: String, active: Boolean)
    /** A panel line that needs no deck (rename, delete a bookmark, pair): null, or why not. */
    @JvmStatic external fun idleCommand(dir: String, line: String): String?
    /** Buffer frame `frame` is what the player is at now. */
    @JvmStatic external fun deckInput(h: Long, frame: Long)
    /** Buffer frame `frame` is what is heard now; the ears trail the reads by `lag`. */
    @JvmStatic external fun deckHeard(h: Long, frame: Long, lag: Long)
    /** The buffer broke here (skipped input, a model switch, capture silenced). */
    @JvmStatic external fun deckCut(h: Long, why: String)
}
