package org.stemflow.app

import android.content.Context
import java.io.File

/**
 * The models on the phone: every `<name>_<stem>_<samples>.tflite` in the app's files
 * (android/tools/export_litert.py names them so), e.g. `ft2_bass_344064.tflite`.
 * Nobody has to pick one: the mixer runs the one that splits out the instruments asked
 * for (src/mixer.rs, through Mix.kt).
 */
object Models {
    /** `stem`: its stems joined ("bass+vocals"), `stems` those in order: from the core. */
    class Model(
        val file: File, val name: String, val stem: String, val samples: Int, val stems: List<String>,
    ) {
        val id get() = file.name.removeSuffix(".tflite")
        val seconds get() = samples / 44100f
        val label get() = "%s · %.1f s window".format(name, seconds)
        /**
         * Seconds of new audio per run. Measured on a Pixel 10a (GPU fp16): the 7.8 s
         * Demucs window takes 0.96 s per run and the 4 s one 0.54 s, so those leave
         * about a third of each hop as headroom for a warm phone or a busy screen.
         * BS-RoFormer takes 1.89 s for its 3 s window: 2 s hops, with almost none.
         */
        val hop get() = if (roformer) 2.0f else if (seconds > 6f) 1.5f else 1.0f
        /** Seconds of future context; hop + lookahead must fit inside the window. */
        val lookahead get() = if (roformer) 0.9f else 1.0f
        val roformer get() = name.startsWith("bsrofo")
    }

    // `<model>_<samples>.tflite`; which stems `<model>` names is the core's call
    private val pattern = Regex("""(.+)_(\d+)\.tflite""")

    /** A file's model, if the core says its name is one ("beat_this_..." isn't). */
    private fun model(f: File): Model? {
        val m = pattern.matchEntire(f.name) ?: return null
        val base = m.groupValues[1]
        val info = try { Native.modelStem(base) } catch (e: RuntimeException) { return null }
        val key = info[0]
        return Model(f, base.removeSuffix("_$key"), key, m.groupValues[2].toInt(), info.drop(3))
    }

    fun all(c: Context): List<Model> =
        listOfNotNull(c.filesDir, c.getExternalFilesDir(null))
            .flatMap { it.listFiles()?.toList() ?: emptyList() }
            .mapNotNull { model(it) }
            .sortedWith(compareBy({ it.name }, { -it.samples }))

    private fun prefs(c: Context) = c.getSharedPreferences("models", Context.MODE_PRIVATE)

    /** The model playing, or the one to start with. */
    fun current(c: Context): Model? = Native.mixModel().let { id -> all(c).firstOrNull { it.id == id } }

    /**
     * The beat tracker: a Beat This! LiteRT export (tools/export_beat_this_litert.py),
     * e.g. `beat_this_small0_1500.tflite`, pushed next to the separators. The small one
     * unless another is picked (`--es beatmodel final0`).
     */
    fun beatModel(c: Context): File? {
        val all = listOfNotNull(c.filesDir, c.getExternalFilesDir(null))
            .flatMap { it.listFiles()?.toList() ?: emptyList() }
            .filter { it.name.startsWith("beat_this_") && it.name.endsWith(".tflite") }
        val want = prefs(c).getString("beat_model", "small0")!!
        return all.firstOrNull { it.name.startsWith("beat_this_${want}_") } ?: all.firstOrNull()
    }

    fun selectBeatModel(c: Context, name: String) = prefs(c).edit().putString("beat_model", name).apply()

    /**
     * Mono input and output are the core's (src/mono.rs), remembered for each model and
     * set from the loop panel's "mono" row. These are the app's own settings from before
     * that, where a model starts the first time: plain bass models on mono input (bass
     * tends to come through clearer, and htdemucs can miss it altogether when it's
     * panned), the rest on stereo.
     */
    private fun monoIn(c: Context, m: Model) = prefs(c).getBoolean("mono_in_" + m.id, m.stem == "bass")
    private fun monoOut(c: Context, m: Model) = prefs(c).getBoolean("mono_out_" + m.id, false)

    fun applyMono(c: Context, m: Model) {
        Native.monoSelect(c.filesDir.path, m.id, monoIn(c, m), monoOut(c, m))
    }
}
