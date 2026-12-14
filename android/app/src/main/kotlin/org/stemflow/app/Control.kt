package org.stemflow.app

import android.content.Context
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * The mix, as on the desktop (src/control.rs): two perceived loudnesses, `bass`
 * (0..2, the target stem) and `band` (0..1, everything else). The one-line balance
 * (-1 = bass solo, 0 = full mix, +1 = no bass) is a view onto them.
 *
 * A multi-stem model ("bass+vocals", "bass+vocals+lead_guitar+rhythm_guitar") adds a
 * level (0..1) for each of its other stems (`extraStems`, named by the core), and
 * "band" no longer includes them: plain levels, as on the desktop.
 */
object Control {
    const val MAX_BASS = 2f
    @Volatile var bass = 1f; private set
    @Volatile var band = 0f; private set
    /** The model's stems besides the target, as the core names them, and their levels. */
    @Volatile var extraStems: List<String> = emptyList(); private set
    val extras = FloatArray(Native.MAX_EXTRAS) { 1f }
    /** The Stem picker entry the controls act on ("bass", "bass+vocals"): Models.stems(). */
    @Volatile var target = "bass"; private set
    /** The stem `bass` is: the entry's first. */
    val first get() = target.substringBefore('+')
    /** Plain levels (target, each other stem, band) rather than one line from solo to none. */
    val three get() = extraStems.isNotEmpty()

    fun setExtra(i: Int, v: Float) {
        if (i in extras.indices) extras[i] = v.coerceIn(0f, 1f)
    }

    fun setLevels(bass: Float, band: Float) {
        this.bass = bass.coerceIn(0f, MAX_BASS)
        this.band = band.coerceIn(0f, 1f)
    }

    fun setBalance(balance: Float) {
        val b = if (balance.isFinite()) balance.coerceIn(-1f, 1f) else 0f
        if (b <= 0f) setLevels(maxOf(bass, 1f), 1f + b) // keep any boost while the band fades
        else setLevels(1f - b, 1f)
    }

    fun balance(): Float = if (band <= bass) band - 1f else 1f - bass

    /** The extra a "No vocals" snap takes out: the vocals wherever they are, else the first. */
    val removed get() = extraStems.indexOf("vocals").let { if (it < 0) 0 else it }

    fun snap(name: String) {
        val n = extraStems.size
        when (name) {
            "solo" -> { setLevels(1f, 0f); for (i in 0 until n) extras[i] = 0f }
            "full" -> { setLevels(1f, 1f); for (i in 0 until n) extras[i] = 1f }
            "nobass" -> { setLevels(0f, 1f); for (i in 0 until n) extras[i] = 1f }
            "novocals" -> { setLevels(1f, 1f); for (i in 0 until n) extras[i] = if (i == removed) 0f else 1f }
        }
    }

    private fun label(s: String) = s.replace('_', ' ')

    fun describe(): String {
        val a = (bass * 100).roundToInt()
        val b = (band * 100).roundToInt()
        val t = label(first)
        if (three) {
            // as the desktop's: name the solo, else whatever isn't at 100%
            val parts = listOf(t to a) + extraStems.mapIndexed { i, e -> label(e) to (extras[i] * 100).roundToInt() } + listOf("band" to b)
            val playing = parts.filter { it.second > 0 }
            if (playing.size == 1) {
                val (n, p) = playing[0]
                return n.replaceFirstChar { it.uppercase() } + " solo" + if (p != 100) " · $p%" else ""
            }
            val rest = parts.filter { it.second != 100 }.map { (n, p) -> if (p == 0) "no $n" else "$n $p%" }
            return if (rest.isEmpty()) "Full mix" else rest.joinToString(" · ").replaceFirstChar { it.uppercase() }
        }
        val tc = t.replaceFirstChar { it.uppercase() }
        return when {
            a == 100 && b == 0 -> "$tc solo"
            a > 100 && b == 0 -> "$tc solo · $a%"
            a == 100 && b == 100 -> "Full mix"
            a == 0 && b == 100 -> "No $t"
            a > 100 && b == 100 -> "Full mix · $t $a%"
            else -> "$tc $a% · band $b%"
        }
    }

    /**
     * Each target remembers its own levels, as on the desktop. A target used for the
     * first time starts where it is most useful: bass solo, or without the vocals,
     * horns, ... (play-along).
     */
    fun load(c: Context) {
        target = Models.target(c)
        extraStems = Models.stemsOf(c, target).drop(1).take(Native.MAX_EXTRAS)
        val p = c.getSharedPreferences("mix", Context.MODE_PRIVATE)
        val solo = target == "bass"
        setLevels(p.getFloat("target_$target", if (solo) 1f else 0f), p.getFloat("band_$target", if (solo) 0f else 1f))
        // "second_" is where the first extra was kept before there could be more
        for (i in extras.indices) extras[i] = p.getFloat("extra${i}_$target", if (i == 0) p.getFloat("second_$target", 1f) else 1f)
    }

    fun save(c: Context) {
        val e = c.getSharedPreferences("mix", Context.MODE_PRIVATE).edit()
            .putFloat("target_$target", bass).putFloat("band_$target", band)
        for (i in extras.indices) e.putFloat("extra${i}_$target", extras[i])
        e.apply()
    }

    /** Another stem: keep the old target's levels, bring back the new one's. */
    fun setTarget(c: Context, stem: String) {
        save(c)
        Models.setTarget(c, stem)
        load(c)
    }

    // Looping: a click over the loop (higher on bar 1), and the bar finder's hints.
    @Volatile var click = false
    /** Beats per bar, 0 = auto (3-7). */
    @Volatile var meter = 0
    /** 1 = as decoded, 0.5 = half time, 2 = double time. */
    @Volatile var feel = 1f
    /** Loop practice speed (1 = as recorded), transposition (semitones), and whether
     *  slowing down keeps the pitch. */
    @Volatile var speed = 1f
    @Volatile var semis = 0f
    @Volatile var keepPitch = true
    /** Capture only, and separate just the loops: the buffer fills with the plain
     *  mix at once (no separator lag, little battery); a loop is stemmed when made. */
    @Volatile var stemsOnLoop = false

    fun loadBeats(c: Context) {
        val p = c.getSharedPreferences("beats", Context.MODE_PRIVATE)
        click = p.getBoolean("click", false)
        meter = p.getInt("meter", 0)
        feel = p.getFloat("feel", 1f)
        speed = p.getFloat("speed", 1f)
        semis = p.getFloat("semis", 0f)
        keepPitch = p.getBoolean("keep_pitch", true)
        stemsOnLoop = p.getBoolean("stems_on_loop", false)
    }

    fun saveBeats(c: Context) {
        c.getSharedPreferences("beats", Context.MODE_PRIVATE).edit()
            .putBoolean("click", click).putInt("meter", meter).putFloat("feel", feel)
            .putFloat("speed", speed).putFloat("semis", semis).putBoolean("keep_pitch", keepPitch)
            .putBoolean("stems_on_loop", stemsOnLoop).apply()
    }

    fun describeBeats() = "click " + (if (click) "on" else "off") +
        " · " + (if (meter == 0) "auto meter" else "$meter/bar") +
        when (feel) { 0.5f -> " · half time"; 2f -> " · double time"; else -> "" }

    private fun extrasAre(f: (Int, Float) -> Boolean) = extraStems.indices.all { f(it, extras[it]) }

    fun isSnap(name: String) = when (name) {
        "solo" -> abs(bass - 1f) < 0.005f && band < 0.005f && extrasAre { _, v -> v < 0.005f }
        "full" -> abs(bass - 1f) < 0.005f && band > 0.995f && extrasAre { _, v -> v > 0.995f }
        "novocals" -> three && abs(bass - 1f) < 0.005f && band > 0.995f &&
            extrasAre { i, v -> if (i == removed) v < 0.005f else v > 0.995f }
        "nobass" -> bass < 0.005f && band > 0.995f && extrasAre { _, v -> v > 0.995f }
        else -> false
    }
}
