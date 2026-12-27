package org.stemflow.app

import android.content.Context

/**
 * The mix, as the screens, the notification and the tile reach it: lines from the mixer
 * panel ("mix mute bass on", ...; src/mixer.rs) go to the core, which keeps it and picks
 * the model by the instruments split out.
 */
object Mix {
    private var ready = false

    /** Take up the mix as it was left, and the models there are now. */
    fun load(c: Context) {
        val all = Models.all(c)
        val (first, lines) = if (ready) "" to emptyList() else before(c, all)
        Native.mixInit(c.filesDir.path, all.map { it.id }.toTypedArray(), first, lines.toTypedArray())
        ready = true
        settle()
    }

    /** Off, a model picked needs no loading; on, the worker loads it. */
    private fun settle() {
        if (!CaptureService.running) Native.mixSettle()
    }

    /** Send one panel line; null, or why it couldn't be done. */
    fun send(line: String): String? {
        val err = Native.mixLine(line)
        if (err != null) Log.w(CaptureService.TAG, "$line: $err")
        settle()
        return err
    }

    fun snap(name: String) = Native.mixSnap(name)

    fun describe() = Native.mixDescribe()

    /**
     * Where the mixer starts the first time: the app's settings from before it, which
     * kept a stem entry ("bass+vocals"), a model for it and its levels. Without any,
     * it's what is most useful: bass solo, or without the vocals, horns, ...
     */
    private fun before(c: Context, all: List<Models.Model>): Pair<String, List<String>> {
        val p = c.getSharedPreferences("models", Context.MODE_PRIVATE)
        val had = p.getString("stem", null) ?: if (p.getBoolean("karaoke", false)) "vocals" else "bass"
        val stem = if (all.any { it.stem == had }) had else all.firstOrNull()?.stem ?: return "" to emptyList()
        val these = all.filter { it.stem == stem }
        val saved = p.getString("model_$stem", null)
        val m = these.firstOrNull { it.id == saved } ?: these.maxByOrNull { it.file.lastModified() }!!
        val mix = c.getSharedPreferences("mix", Context.MODE_PRIVATE)
        val solo = stem == "bass"
        val levels = m.stems.mapIndexed { i, s ->
            s to if (i == 0) mix.getFloat("target_$stem", if (solo) 1f else 0f)
            else mix.getFloat("extra${i - 1}_$stem", if (i == 1) mix.getFloat("second_$stem", 1f) else 1f)
        } + ("band" to mix.getFloat("band_$stem", if (solo) 0f else 1f))
        return m.id to levels.map { (s, v) -> "level $s $v" }
    }
}
